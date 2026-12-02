#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the skill-tree teaching notebook from parts/, with guards.

    python build_notebook.py              # assemble and write
    python build_notebook.py --check      # validate only
    python build_notebook.py --execute    # assemble, write, run every cell (kernel: colab2025)
    python build_notebook.py --debug      # run the code cells in this process, stop at the first error

Guards: figure text must be Latin (CJK renders as empty boxes in matplotlib); every prose cell must carry
both languages with identical formulas; executed outputs must not contain absolute paths or private names.
"""
import argparse
import linecache
import os
import re
import sys
import time
import traceback
from pathlib import Path

import nbformat as nbf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from parts import (part00_bootstrap, part01_intro, part02_data, part03_state_env, part04_reward_dqn,  # noqa: E402
                   part05_metrics_inference, part06_collapse, part07_performance, part08_subsamples_robustness,
                   part09_report)
from parts._bilingual import check_bilingual  # noqa: E402

PARTS = [part00_bootstrap, part01_intro, part02_data, part03_state_env, part04_reward_dqn, part05_metrics_inference,
         part06_collapse, part07_performance, part08_subsamples_robustness, part09_report]
OUT = HERE / "DQN_reward_shaping_skilltree.ipynb"
TITLE = "Reward shaping for DQN trading agents: skill-tree tutorial and reproduction"
KERNEL = os.environ.get("NB_KERNEL", "colab2025")

NON_LATIN = re.compile("[一-鿿぀-ヿ가-힯֐-׿؀-ۿ฀-๿]")
PLOT_TEXT = re.compile(r"(set_title|set_xlabel|set_ylabel|set_xticklabels|set_yticklabels|suptitle"
                       r"|\.text\(|annotate|\blabel\s*=|legend\s*\(\s*title\s*=|set_label)")
ABS_PATH = re.compile(r"([A-Za-z]:[\\/])|(/(?:home|Users)/)")
PRIVATE = ["我的雲端硬碟", "2026工作區", "點子庫", "jerome.chou"]


def check_figure_text(nb):
    bad = [(i, line.strip()) for i, cell in enumerate(nb.cells) if cell.cell_type == "code"
           for line in cell.source.splitlines() if PLOT_TEXT.search(line) and NON_LATIN.search(line)]
    if bad:
        for i, line in bad:
            print(f"  cell {i}: {line[:100]}")
        raise SystemExit(f"{len(bad)} line(s) with non-Latin figure text")


def check_output_paths(nb):
    home = str(Path.home())
    bad = []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        text = ""
        for o in c.get("outputs", []):
            text += "".join(o.get("text", ""))
            text += str(o.get("data", {}).get("text/plain", "")) + str(o.get("data", {}).get("text/html", ""))
            text += str(o.get("evalue", "")) + "".join(o.get("traceback", []))
        for hit in [home, *PRIVATE]:
            if hit and hit in text:
                bad.append((i, f"output contains {hit!r}"))
        m = ABS_PATH.search(text)
        if m:
            bad.append((i, f"output contains an absolute path: {m.group(0)!r}"))
    if bad:
        for i, why in bad:
            print(f"  cell {i}: {why}")
        raise SystemExit(f"{len(bad)} output(s) would publish local paths or names")
    print("outputs : no absolute paths or private names")


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [c for mod in PARTS for c in mod.CELLS]
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}, "title": TITLE}
    nbf.validate(nb)
    check_figure_text(nb)
    check_bilingual(nb)
    return nb


def execute(path):
    from nbclient import NotebookClient
    nb = nbf.read(path, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=3600, kernel_name=KERNEL, resources={"metadata": {"path": str(path.parent)}},
                   allow_errors=True).execute()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, path)
    n = fails = figs = 0
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        n += 1
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                fails += 1
                print(f"  ERROR: {o['ename']}: {o['evalue'][:200]}")
            if "image/png" in o.get("data", {}):
                figs += 1
    print(f"executed: {n} cells in {(time.time() - t0) / 60:.1f} min | failures: {fails} | figures: {figs}")
    check_output_paths(nb)
    return fails


def debug(nb, start=0):
    """Run code cells in this process (cwd = teaching/), registering each cell's source so inspect works."""
    import matplotlib
    matplotlib.use("Agg")
    os.chdir(HERE)
    ns = {"__name__": "__main__", "display": print}
    k = 0
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        k += 1
        if k - 1 < start:
            continue
        fn = f"<cell-{k}>"
        linecache.cache[fn] = (len(c.source), None, c.source.splitlines(True), fn)
        t0 = time.time()
        try:
            exec(compile(c.source, fn, "exec"), ns)
        except Exception:
            traceback.print_exc()
            print(f"\nFAILED in code cell {k} (notebook cell {i})")
            return 1
        print(f"--- code cell {k} done in {time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    nb = build()
    print(f"cells   : {len(nb.cells)} ({sum(c.cell_type == 'markdown' for c in nb.cells)} markdown, "
          f"{sum(c.cell_type == 'code' for c in nb.cells)} code); figure text and bilingual guards passed")
    if args.check:
        sys.exit(0)
    if args.debug:
        sys.exit(debug(nb))
    nbf.write(nb, OUT)
    print(f"written : {OUT.name}")
    if args.execute:
        sys.exit(1 if execute(OUT) else 0)
    print("reminder: outputs are empty -- rerun with --execute before committing")
