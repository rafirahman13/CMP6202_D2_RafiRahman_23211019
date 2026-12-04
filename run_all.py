"""End-to-end, restartable pipeline for the CMP6202 bankruptcy-prediction project.

Usage
-----
    python run_all.py              # full run (writes to outputs/)
    python run_all.py --fast       # quick smoke run (writes to outputs_fast/)
    python run_all.py --recompute  # ignore cached stage results
    python run_all.py --stage eda  # run up to and including one stage

Stages (in order): audit -> split -> eda -> baselines -> selection -> ablation
-> tuning -> nested -> finalise (freeze) -> test -> explain -> diagnostics -> extras -> card.
Heavy results are cached in <out>/cache so an interrupted run resumes quickly. A cache is reused
only while the raw data and the settings are unchanged (see ``config_fingerprint``); after editing
code in ``src/`` use ``--recompute``.

Test-set access: the stages after ``finalise`` read the test file through ``load_test``, which
appends one line to <out>/logs/test_access.log each time. Re-running them (for example
``--recompute``) therefore adds access records; the log is evidence and is never edited.
Every number later quoted in the report is written to <out>/report_numbers.json.
"""

from __future__ import annotations

import argparse

from config import get_config
from src import plots, stages_data, stages_evaluation, stages_extras, stages_modelling
from src.context import Context
from src.utils import set_global_seed, timer

STAGES = (
    "audit",
    "split",
    "eda",
    "baselines",
    "selection",
    "ablation",
    "tuning",
    "nested",
    "finalise",
    "test",
    "explain",
    "diagnostics",
    "extras",
    "card",
)
_MODULES = (stages_data, stages_modelling, stages_evaluation, stages_extras)


def stage_function(name: str):
    """Find ``stage_<name>`` in the stage modules."""
    for mod in _MODULES:
        if hasattr(mod, f"stage_{name}"):
            return getattr(mod, f"stage_{name}")
    raise KeyError(name)


# =========================================================================== stage runner and CLI
def run_stages(ctx: Context, upto: str) -> Context:
    """Run (mostly from cache) every stage up to and including ``upto``.
    Notebooks use this to rebuild the shared state they need."""
    plots.set_style()
    for name in STAGES[: STAGES.index(upto) + 1]:
        stage_function(name)(ctx)
    ctx.store.save()
    return ctx


def main(argv: list[str] | None = None) -> None:
    """Parse command-line options and run the pipeline stages in order."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fast", action="store_true", help="quick smoke run (outputs_fast/)")
    parser.add_argument("--recompute", action="store_true", help="ignore cached stage results")
    parser.add_argument("--stage", choices=STAGES, help="run up to and including this stage")
    args = parser.parse_args(argv)
    cfg = get_config(fast=args.fast)
    set_global_seed(cfg.seed)
    ctx = Context(cfg, recompute=args.recompute)
    plots.set_style()
    last = STAGES.index(args.stage) if args.stage else len(STAGES) - 1
    ctx.log.info("run_all start (fast=%s, recompute=%s, up to '%s')", cfg.fast, args.recompute, STAGES[last])
    for name in STAGES[: last + 1]:
        with timer(ctx.log, f"stage '{name}'"):
            stage_function(name)(ctx)
        ctx.store.save()
    ctx.log.info("done: %d numbers in %s", len(ctx.store.values), cfg.numbers_path)


if __name__ == "__main__":  # guard required for joblib multiprocessing on Windows
    main()
