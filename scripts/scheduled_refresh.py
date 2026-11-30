"""One-command scheduled refresh with a change report.

    python3 scripts/scheduled_refresh.py            # in-week refresh (no backtest)
    python3 scripts/scheduled_refresh.py --full     # after a week ends: also rerun backtest + trends

Steps: run the pipeline, run the tests, check reproducibility, then compare the newest
prediction of every upcoming game with the one before it and list what changed. The
report is printed and saved to reports/refresh_<timestamp>.md (and reports/refresh_latest.md).
Exit code is non-zero if any step fails, so a failed refresh is never reported as a success.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(cmd: list[str], timeout: int) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)


def main() -> int:
    import pandas as pd

    full = "--full" in sys.argv
    started = datetime.now(timezone.utc)
    arch_path = ROOT / "data" / "archive" / "predictions.parquet"
    gpath = ROOT / "data" / "clean" / "games.parquet"
    done_before = set(pd.read_parquet(gpath, columns=["game_id", "completed"]).query("completed").game_id) if gpath.exists() else set()
    lines = [f"# Scheduled refresh — {started:%Y-%m-%d %H:%M} UTC ({'full, with backtest' if full else 'in-week'})", ""]
    ok = True
    newly, changed = [], 0

    code, out = run([sys.executable, "scripts/run_pipeline.py"] + ([] if full else ["--skip-backtest"]), 1500)
    steps = [l.split("run: ")[-1][:220] for l in out.splitlines() if " step " in l]
    lines += ["## Pipeline", f"- exit code {code}"] + [f"- {s}" for s in steps]
    if code != 0:
        ok = False
        lines += ["- FAILED. Last output:", "```", out[-2500:], "```"]

    tcode, tout = run([sys.executable, "-m", "pytest", "-q"], 900)
    lines += ["", "## Tests", f"- {tout.strip().splitlines()[-1] if tout.strip() else 'no output'}"]
    ok &= tcode == 0

    if code == 0:
        from backend.reproduce import reproduce
        rep = reproduce().status.value_counts().to_dict()
        lines += ["", "## Reproducibility", f"- {rep}"]
        ok &= not any(k.startswith("MISMATCH") for k in rep)

        after = pd.read_parquet(arch_path)
        games = pd.read_parquet(gpath).set_index("game_id")
        q = json.loads((ROOT / "reports" / "data_quality.json").read_text())
        lines += ["", "## Data checks"] + [f"- {'OK' if c['ok'] else 'CHECK'} {c['feed']}: {c['detail']}" for c in q["content_freshness"]]

        # games that became final during this refresh, scored with the last pre-kickoff prediction
        d = json.loads((ROOT / "app" / "dist" / "dashboard_data.json").read_text())
        newly = [f for f in d["archive"]["finals"] if f["game_id"] not in done_before]
        lines += ["", "## Newly finished games"]
        for f in sorted(newly, key=lambda f: f["kickoff_utc"]):
            res = "tie" if f["tie"] else ("model right" if f["correct"] else "model wrong")
            mk = "—" if f["p_market"] is None else format(f["p_market"], ".0%")
            lines.append(f"- {f['away_team']} {f['away_score']}, {f['home_team']} {f['home_score']}: "
                         f"model had {f['home_team']} {f['p_home']:.0%} (market {mk}) → {res}")
        if not newly:
            lines.append("- none")
        live = [f for f in d["archive"]["finals"] if not f["tie"]]
        if live:
            n = len(live)
            lines.append(f"- live record to date: model {sum(f['correct'] for f in live)}/{n}, market {sum(bool(f['market_correct']) for f in live)}/{n}; "
                         f"log loss {sum(f['log_loss'] for f in live)/n:.3f} vs {sum(f['market_log_loss'] for f in live if f['market_log_loss'] is not None)/n:.3f}")

        # prediction changes for upcoming games
        lines += ["", "## Prediction changes (upcoming games, newest vs previous revision)"]
        changed = 0
        for gid, rows in after.sort_values("revision").groupby("game_id"):
            if gid in games.index and games.loc[gid, "completed"]:
                continue
            if len(rows) < 2 or rows.iloc[-1].prediction_ts < started.isoformat(timespec="seconds"):
                continue
            new, old = rows.iloc[-1], rows.iloc[-2]
            dp = (new.p_home - old.p_home) * 100
            qn, qo = json.loads(new.inputs_json), json.loads(old.inputs_json)
            notes = []
            nm = lambda v: v if isinstance(v, str) and v else "not listed"
            if (nm(qn["home_qb"]), nm(qn["away_qb"])) != (nm(qo["home_qb"]), nm(qo["away_qb"])):
                if nm(qo["home_qb"]) == "not listed" and nm(qo["away_qb"]) == "not listed":
                    notes.append(f"starters now listed: {nm(qn['away_qb'])} / {nm(qn['home_qb'])}")
                else:
                    notes.append(f"QB change: {nm(qo['away_qb'])}/{nm(qo['home_qb'])} → {nm(qn['away_qb'])}/{nm(qn['home_qb'])}")
            if new.confidence != old.confidence:
                notes.append(f"confidence {old.confidence} → {new.confidence}")
            if abs(dp) >= 1 or notes:
                changed += 1
                lines.append(f"- {new.away_team} at {new.home_team} (wk {new.week}): {new.home_team} {old.p_home:.0%} → {new.p_home:.0%} ({dp:+.1f} pts)"
                             + (f"; {'; '.join(notes)}" if notes else ""))
        if not changed:
            lines.append("- no upcoming prediction moved by 1 point or more")
        flags = [(p["game_id"], f) for p in d["predictions"] for f in p["flags"] if f.startswith("QB conflict")]
        lines += ["", "## Open QB conflicts"] + ([f"- {g}: {f.split(': ', 1)[1]}" for g, f in flags] or ["- none"])

    stamp = started.strftime("%Y%m%dT%H%M")
    report = ROOT / "reports" / f"refresh_{stamp}.md"
    result = f"**Result: {'OK' if ok else 'PROBLEM — see above'}**"
    if "--no-push" in sys.argv:
        gh = ["- skipped (--no-push)"]
    elif not ok:
        gh = ["- not saved: the refresh had a problem, so nothing was committed"]
    else:
        summary = f"{'full' if full else 'in-week'}; {len(newly)} newly finished, {changed} predictions moved"
        (ROOT / "reports" / "refresh_latest.md").write_text("\n".join(lines + ["", result]))
        report.write_text("\n".join(lines + ["", result]))
        gh = git_save(f"Scheduled refresh {started:%Y-%m-%d %H:%M} UTC ({summary})")
    lines += ["", "## GitHub"] + gh + ["", result]
    text = "\n".join(lines)
    report.write_text(text)
    (ROOT / "reports" / "refresh_latest.md").write_text(text)
    print(text)
    return 0 if ok else 1


TRAILER = ""  # no co-author lines: commits are credited to the repo owner only


def git_save(subject: str) -> list[str]:
    """Commit everything the refresh produced and push it to origin/main.

    Only called after a successful refresh. A push failure is reported, not fatal: the commit stays
    local and the next successful refresh pushes it along with its own."""
    if run(["git", "rev-parse", "--is-inside-work-tree"], 30)[0] != 0:
        return ["- not saved: this folder is not a git repository"]
    run(["git", "add", "-A"], 120)
    if run(["git", "diff", "--cached", "--quiet"], 60)[0] == 0:
        msg = ["- nothing new to commit"]
    else:
        code, out = run(["git", "commit", "-q", "-m", subject + TRAILER], 120)
        if code != 0:
            return [f"- commit FAILED: {out.strip()[-300:]}"]
        msg = [f"- committed {run(['git', 'rev-parse', '--short', 'HEAD'], 30)[1].strip()}: {subject}"]
    ahead = run(["git", "rev-list", "--count", "origin/main..HEAD"], 30)[1].strip()
    if ahead in ("", "0"):
        return msg + ["- GitHub already up to date"]
    code, out = run(["git", "push", "origin", "main"], 600)
    if code != 0:
        return msg + [f"- push FAILED (commit kept locally, will be pushed next time): {out.strip()[-300:]}"]
    return msg + [f"- pushed {ahead} commit(s) to GitHub (main)"]


if __name__ == "__main__":
    sys.exit(main())
