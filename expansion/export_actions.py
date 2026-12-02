# -*- coding: utf-8 -*-
"""Export the greedy test-year actions of every trained agent to compact files that can be published.

The batch pickles (results/batch_*.pkl, results_robustness/*.pkl) hold full portfolio histories and are
not distributed. Portfolio histories are a deterministic function of the actions and the price path, so
the actions alone, with the public price download, are enough to rebuild every agent-level metric. This
is what the teaching notebook (teaching/) does.

Outputs
  results/agent_actions.npz                 main experiment, 6,090 agents
  results_robustness/robustness_actions.npz robustness variants, 4,176 agents
  results/validation_runs.csv               single-window replication: 10 original runs + 60 new-engine runs

Each .npz holds `meta` (structured array: one row per agent) and `actions` (int8, padded with -1).
Running this script needs the pickles; using its outputs does not.
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def pack(rows, fields):
    n = len(rows)
    width = max(len(r["actions"]) for r in rows)
    acts = np.full((n, width), -1, np.int8)
    for i, r in enumerate(rows):
        acts[i, :len(r["actions"])] = r["actions"]
    meta = pd.DataFrame([{k: r[k] for k in fields} for r in rows])
    meta["n_actions"] = [len(r["actions"]) for r in rows]
    meta["hist_len"] = [len(r["history"]) for r in rows]
    # fixed-width strings, so that np.load works without allow_pickle
    strs = {c: f"U{int(meta[c].astype(str).str.len().max())}" for c in meta.columns if meta[c].dtype == object}
    return meta.to_records(index=False, column_dtypes=strs), acts


def main():
    rows = []
    for fn in sorted(glob.glob(os.path.join(HERE, "results", "batch_*.pkl"))):
        rows += pickle.load(open(fn, "rb"))["rows"]
    assert len(rows) == 6090, len(rows)
    meta, acts = pack(rows, ["batch", "agent", "fold", "ticker", "year", "mode", "seed_in_batch", "trades"])
    np.savez_compressed(os.path.join(HERE, "results", "agent_actions.npz"),
                        meta=meta, actions=acts)
    print("main:", acts.shape, dict(zip(*np.unique(meta["mode"], return_counts=True))))

    rows = []
    for v in ["cost0", "long", "lr1e4", "gamma99"]:
        rows += pickle.load(open(os.path.join(HERE, "results_robustness", f"{v}.pkl"), "rb"))["rows"]
    assert len(rows) == 4176, len(rows)
    meta, acts = pack(rows, ["variant", "agent", "fold", "ticker", "year", "mode", "seed", "trades"])
    np.savez_compressed(os.path.join(HERE, "results_robustness", "robustness_actions.npz"),
                        meta=meta, actions=acts)
    print("robustness:", acts.shape)

    # single-window replication (Section 4.4): metrics only, no prices.
    # Needs the two checkpoint files of the original run; without them the existing validation_runs.csv is kept.
    if not (os.path.exists(os.path.join(HERE, "results_validate_replication.pkl"))
            and os.path.exists(os.path.join(HERE, "..", "reward_comparison_checkpoint_pinned.pkl"))):
        print("validation: checkpoint files not found, results/validation_runs.csv left unchanged")
        return
    # results_validate_replication.pkl was written by a pandas build whose StringDtype takes a third
    # argument (na_value); pandas 2.2 cannot unpickle it as is, so accept and drop that argument.
    from pandas.core.arrays import string_ as _S
    _init = _S.StringDtype.__init__
    _S.StringDtype.__init__ = lambda self, storage=None, na_value=None: _init(
        self, storage if storage in ("python", "pyarrow") else "python")
    new = pickle.load(open(os.path.join(HERE, "results_validate_replication.pkl"), "rb"))["df"]
    new = new.drop(columns=[c for c in new.columns if c == "portfolio_history"]).assign(source="batched_engine")
    orig = pickle.load(open(os.path.join(HERE, "..", "reward_comparison_checkpoint_pinned.pkl"), "rb"))
    orig = pd.DataFrame([{k: v for k, v in m.items() if k != "portfolio_history"} for m in orig])
    orig = orig.rename(columns={"reward_mode": "mode"}).assign(source="original_notebook")
    out = pd.concat([orig, new], ignore_index=True)
    out.to_csv(os.path.join(HERE, "results", "validation_runs.csv"), index=False)
    print("validation:", out.groupby(["source", "mode"]).size().to_dict())


if __name__ == "__main__":
    main()
