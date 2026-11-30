"""Re-derive archived predictions from the stored feature snapshot + registered model.

    python -m backend.reproduce        -> report of every archived prediction: reproduced / mismatch / not reproducible
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from pipelines.ingest import ROOT

ARCHIVE = ROOT / "data" / "archive" / "predictions.parquet"
SNAPSHOTS = ROOT / "data" / "archive" / "feature_snapshots.parquet"
REGISTRY = ROOT / "models" / "registry"


def reproduce(tol: float = 1e-9) -> pd.DataFrame:
    a = pd.read_parquet(ARCHIVE)
    snaps = pd.read_parquet(SNAPSHOTS).drop_duplicates("feature_snapshot_id").set_index("feature_snapshot_id") \
        if SNAPSHOTS.exists() else pd.DataFrame()
    cache, rows = {}, []
    for r in a.itertuples(index=False):
        status, p = "reproduced", np.nan
        vdir = REGISTRY / r.model_version
        if r.feature_snapshot_id not in snaps.index:
            status = "not reproducible: feature snapshot not stored (pre-audit record)"
        elif not (vdir / "models.pkl").exists():
            status = "not reproducible: model version not in registry"
        else:
            if r.model_version not in cache:
                with open(vdir / "models.pkl", "rb") as f:
                    cache[r.model_version] = (pickle.load(f), json.loads((vdir / "meta.json").read_text()))
            models, meta = cache[r.model_version]
            x = snaps.loc[[r.feature_snapshot_id]].reset_index()
            p = float(models[meta["production_model"]].predict(x)[0]) if meta["production_model"] == "lr" else np.nan
            if not abs(p - r.p_home) <= tol:
                status = "MISMATCH"
        rows.append({"game_id": r.game_id, "revision": r.revision, "model_version": r.model_version,
                     "archived_p_home": r.p_home, "reproduced_p_home": p, "status": status})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = reproduce()
    print(d.status.value_counts().to_string())
    out = ROOT / "reports" / "reproducibility.json"
    out.write_text(json.dumps({"summary": d.status.value_counts().to_dict(),
                               "max_abs_diff": float((d.reproduced_p_home - d.archived_p_home).abs().max())}, indent=1))
