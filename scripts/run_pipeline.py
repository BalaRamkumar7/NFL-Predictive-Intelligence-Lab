"""End-to-end run: ingest → clean → features → backtest → trends → predict → quality → dashboard.

    python scripts/run_pipeline.py            # full run (completed seasons are cached)
    python scripts/run_pipeline.py --skip-backtest   # in-week refresh: reuse the promoted model's backtest
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import trends  # noqa: E402
from app import export  # noqa: E402
from backend import db, predict  # noqa: E402
from backend.reproduce import reproduce  # noqa: E402
from evaluation import backtest  # noqa: E402
from features import build  # noqa: E402
from pipelines import clean, ingest, quality  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-backtest", action="store_true")
    ap.add_argument("--force-download", action="store_true")
    a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs" / f"run_{stamp}.log"), logging.StreamHandler()])
    log = logging.getLogger("run")
    steps = [("ingest", lambda: ingest.run(force=a.force_download)), ("clean", clean.run), ("features", build.build)]
    if not a.skip_backtest:
        steps += [("backtest", lambda: backtest.main()["selection"]), ("trends", lambda: {"n_tests": trends.run()["n_tests"]})]
    steps += [("predict", predict.run), ("quality", lambda: quality.run()["totals"]), ("duckdb", db.build),
              ("reproduce", lambda: reproduce().status.value_counts().to_dict()), ("dashboard", export.main)]
    summary = {}
    for name, fn in steps:
        t = time.time()
        res = fn()
        summary[name] = {"seconds": round(time.time() - t, 1), "result": res}
        log.info("step %s done in %.1fs: %s", name, time.time() - t, json.dumps(res, default=str)[:300])
        if name == "ingest" and res.get("failed"):
            log.warning("ingest had %d failures; continuing with last good versions (see manifest)", res["failed"])
    (ROOT / "logs" / f"run_{stamp}.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
