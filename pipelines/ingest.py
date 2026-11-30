"""Raw data ingestion.

Downloads every enabled source in configs/sources.toml into data/raw/<source>/,
keeping every distinct version (content-addressed by sha256) and logging each
attempt to data/raw/manifest.jsonl. Raw files are never overwritten: a changed
file is saved under a new name and the "latest" pointer moves.

Usage:  python -m pipelines.ingest [--force] [--only nflverse_pbp]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
import tomllib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.jsonl"
LATEST = RAW / "latest.json"
log = logging.getLogger("ingest")


def load_config() -> dict:
    with open(ROOT / "configs" / "sources.toml", "rb") as f:
        return tomllib.load(f)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_latest() -> dict:
    return json.loads(LATEST.read_text()) if LATEST.exists() else {}


def _write_latest(d: dict) -> None:
    tmp = LATEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, sort_keys=True))
    tmp.replace(LATEST)


def _log_manifest(rec: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "a") as f:
        f.write(json.dumps(rec) + "\n")


def fetch(url: str, settings: dict) -> bytes:
    """GET with retries and exponential backoff. Raises on final failure."""
    last: Exception | None = None
    for attempt in range(settings["max_retries"]):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": settings["user_agent"]})
            with urllib.request.urlopen(req, timeout=settings["request_timeout_s"]) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:  # not published (yet) — no point retrying
                raise
            last = e
        except Exception as e:  # network/timeouts
            last = e
        wait = settings["backoff_base_s"] * (2 ** attempt)
        log.warning("fetch failed (%s) attempt %d, retrying in %.0fs: %s", type(last).__name__, attempt + 1, wait, url)
        time.sleep(wait)
    raise RuntimeError(f"failed after retries: {url}: {last}")


def store(source: str, logical_name: str, payload: bytes, url: str, latest: dict) -> dict:
    sha = hashlib.sha256(payload).hexdigest()
    stem, ext = os.path.splitext(logical_name)
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{stem}__{sha[:12]}{ext}"
    changed = latest.get(f"{source}/{logical_name}", {}).get("sha256") != sha
    if not path.exists():
        path.write_bytes(payload)
    rec = {
        "source": source, "logical_name": logical_name, "url": url, "path": str(path.relative_to(ROOT)),
        "sha256": sha, "bytes": len(payload), "retrieved_at": _now(), "status": "ok", "changed": changed,
    }
    latest[f"{source}/{logical_name}"] = rec
    _log_manifest(rec)
    return rec


def targets(name: str, src: dict, settings: dict) -> list[tuple[str, str, bool]]:
    """(logical_name, url, is_current) triples for a source."""
    cur = settings["current_season"]
    if src["kind"] == "single":
        fname = src["url"].rsplit("/", 1)[-1]
        return [(fname, src["url"], True)]
    first = src.get("first_season", settings["first_pbp_season"])
    out = []
    for s in range(first, cur + 1):
        url = src["url"].format(season=s)
        out.append((url.rsplit("/", 1)[-1], url, s == cur))
    return out


def run(force: bool = False, only: list[str] | None = None) -> dict:
    cfg = load_config()
    settings = cfg["settings"]
    latest = _read_latest()
    summary = {"ok": 0, "skipped": 0, "failed": 0, "changed": 0, "failures": []}
    for name, src in cfg["sources"].items():
        if only and name not in only:
            continue
        if not src.get("enabled", False):
            log.info("source %s disabled: %s", name, src.get("reason_disabled", ""))
            continue
        for logical, url, is_current in targets(name, src, settings):
            key = f"{name}/{logical}"
            prev = latest.get(key)
            if prev and not force:
                age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(prev["retrieved_at"])).total_seconds() / 3600
                # completed seasons are immutable for our purposes; current files refresh on a cadence
                if not is_current or age_h < src.get("refresh_hours", 24):
                    summary["skipped"] += 1
                    continue
            try:
                rec = store(name, logical, fetch(url, settings), url, latest)
                summary["ok"] += 1
                summary["changed"] += int(rec["changed"])
                log.info("ok %s (%d bytes%s)", key, rec["bytes"], ", changed" if rec["changed"] else "")
            except Exception as e:  # never fabricate: record the failure, keep the previous version
                summary["failed"] += 1
                summary["failures"].append({"key": key, "error": str(e)[:300]})
                _log_manifest({"source": name, "logical_name": logical, "url": url, "retrieved_at": _now(),
                               "status": "failed", "error": str(e)[:300]})
                log.error("FAILED %s: %s", key, e)
            _write_latest(latest)
    return summary


def latest_path(source: str, logical_name: str) -> Path | None:
    rec = _read_latest().get(f"{source}/{logical_name}")
    return ROOT / rec["path"] if rec else None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    print(json.dumps(run(a.force, a.only), indent=1))
