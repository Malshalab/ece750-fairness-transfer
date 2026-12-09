"""Phase 3a: the transfer matrix.

For every source state: train the 4 models (or load them from models/), then
evaluate each one on the source's own test split and on every other state's
test split.

Outputs (in config.results_dir()):
  transfer.csv  one row per (source, target, model). Rows are appended after
                each source, so a crash loses at most one source. Sources
                already in the file are skipped when the script is rerun.
  deltas.csv    one row per (source, target, model) with source != target:
                delta_dp = dp_gap(target) - dp_gap(source's own test split),
                and the same for delta_eo.

Usage:  python -m src.run_transfer
        PROTECTED=RAC1P python -m src.run_transfer      (race robustness run)
"""

import os
import time

import pandas as pd
from tqdm import tqdm

import config
from src.data import get_split
from src.models import MODEL_NAMES, evaluate, get_model

COLUMNS = ["source", "target", "model", "accuracy", "dp_gap", "eo_gap", "n_target"]


def transfer_path():
    return os.path.join(config.results_dir(), "transfer.csv")


def deltas_path():
    return os.path.join(config.results_dir(), "deltas.csv")


def run_transfer():
    path = transfer_path()
    os.makedirs(config.results_dir(), exist_ok=True)

    done = set(pd.read_csv(path)["source"]) if os.path.exists(path) else set()
    todo = [s for s in config.STATES if s not in done]
    if done:
        print(f"Skipping {len(done)} source(s) already in {path}: {sorted(done)}")

    splits = {s: get_split(s) for s in tqdm(config.STATES, desc="loading states")}

    for source in tqdm(todo, desc="sources"):
        start = time.time()
        rows = []
        for name in MODEL_NAMES:
            model = get_model(source, name, splits[source])
            for target in config.STATES:
                t = splits[target]
                row = {"source": source, "target": target, "model": name}
                row.update(evaluate(model, t.X_test, t.y_test, t.a_test))
                rows.append(row)
        # Write this source's rows in one go (header only if the file is new).
        pd.DataFrame(rows, columns=COLUMNS).to_csv(
            path, mode="a", header=not os.path.exists(path), index=False)
        tqdm.write(f"{source}: {time.time() - start:.1f}s")


def write_deltas():
    """Change in each gap when a model moves from its source to a target."""
    df = pd.read_csv(transfer_path())
    own = (df[df.source == df.target][["source", "model", "dp_gap", "eo_gap"]]
           .rename(columns={"dp_gap": "dp_source", "eo_gap": "eo_source"}))
    pairs = df[df.source != df.target].merge(own, on=["source", "model"])
    pairs["delta_dp"] = pairs["dp_gap"] - pairs["dp_source"]
    pairs["delta_eo"] = pairs["eo_gap"] - pairs["eo_source"]
    cols = ["source", "target", "model",
            "dp_source", "dp_gap", "delta_dp",
            "eo_source", "eo_gap", "delta_eo"]
    pairs[cols].to_csv(deltas_path(), index=False)
    print(f"Wrote {len(pairs)} rows to {deltas_path()}")


if __name__ == "__main__":
    run_transfer()
    write_deltas()
