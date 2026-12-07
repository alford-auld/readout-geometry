"""Entry point of milestone M1 (spec v0.2 section 9): E1, E2 and WiC on bert-base-uncased and its
random-init control.

    uv run python -m readout_geometry.run_m1 --stage extract|e1|e2|wic|report|all [--smoke] [--out runs/rg/m1]

Every stage is resumable (finished outputs are skipped) and writes under ``--out`` (``--smoke``:
``<out>_smoke`` and ``report/rg/smoke/``). See ``readout_geometry/experiments``.
"""
from __future__ import annotations

import argparse

from .experiments import common as C

STAGES = ("extract", "e1", "e2", "wic", "report")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--smoke", action="store_true", help="small subset, separate output directory")
    ap.add_argument("--out", default="runs/rg/m1")
    ap.add_argument("--device", default=None, help="torch device (default: mps if available)")
    a = ap.parse_args(argv)
    cfg = C.get_config(a.smoke, a.out)
    cfg.device = a.device
    cfg.out.mkdir(parents=True, exist_ok=True)
    C.write_json(cfg.out / "config.json", cfg.to_json())
    stages = STAGES if a.stage == "all" else (a.stage,)
    for s in stages:
        if s == "extract":
            from .experiments import extract as m
        elif s == "e1":
            from .experiments import e1_spectrum as m
        elif s == "e2":
            from .experiments import e2_context as m
        elif s == "wic":
            from .experiments import e2_wic as m
        else:
            from .experiments import report as m
        m.run(cfg)


if __name__ == "__main__":
    main()
