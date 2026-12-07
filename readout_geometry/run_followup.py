"""Follow-up analyses of the Ettin 17M readout-geometry run (and a BERT M1 recheck).

    uv run python -m readout_geometry.run_followup --stage STAGE [--models ...] [--smoke]

Stages (all read the existing caches read-only and write to new files/directories):

* ``m1_recheck``  E2 for bert-base-uncased (trained; masked/visible/shuffled; top-K, K = 256, M1
  settings) with the current code, from an APFS clone of the M1 cache in ``runs/rg/m1_recheck``;
  compared against ``runs/rg/m1/e2/summary.json``.
* ``shuffle_diag``  output distribution on the shuffled-context rows versus the visible rows
  (BERT M1 and the Ettin encoder): ``<root>/followup/shuffle_diag.json``.
* ``e2_pairs``  local paired H3 (``experiments.e2_pairs``): ``<model>/e2_pairs/``.
* ``e2_topk``   E2 with the top-K Fisher (K = 256) for the trained primary condition (+ encoder
  visible): ``<model>/e2_topk/``.
* ``tables``    entropy-binned tables (C) and trace-H2 (D): ``<root>/followup/*.json``.
* ``report``    regenerate ``report/rg/ettin-<size>-results.md``.
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from .experiments import common as C

STAGES = ("m1_recheck", "shuffle_diag", "e2_pairs", "e2_topk", "tables", "report")


def m1_recheck_config(out: str | Path = "runs/rg/m1_recheck") -> C.Config:
    """M1 settings (top-K, K = 256), trained variant only, the cache cloned into ``out``."""
    cfg = C.get_config(False, out)
    return dataclasses.replace(cfg, variants=("trained",), with_wic=False)


def m1_recheck(out: str | Path = "runs/rg/m1_recheck", ref: str | Path = "runs/rg/m1") -> dict:
    from .experiments import e2_context
    cfg = m1_recheck_config(out)
    for s in ("uniform_masked", "uniform_visible", "types_masked", "types_visible", "shuffled_visible"):
        if not C.store_path(cfg, "trained", s.split("_")[0], s.split("_")[1]).exists():
            raise SystemExit(f"{out}/cache/trained/{s} missing: clone it from {ref} with `cp -c -R` first")
    C.write_json(cfg.out / "config.json", cfg.to_json())
    e2_context.run(cfg)
    res = compare_e2_summaries(C.read_json(Path(ref) / "e2" / "summary.json"),
                               C.read_json(cfg.out / "e2" / "summary.json"), prefix="trained/")
    C.write_json(cfg.out / "e2" / "compare_to_m1.json", res)
    C.log(f"m1_recheck: {res['n_compared']} numbers compared, max abs deviation {res['max_abs_dev']:.3g} "
          f"at {res['argmax']}")
    return res


def _flatten(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flatten(v, f"{prefix}{k}.")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _flatten(v, f"{prefix}{i}.")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield prefix[:-1], float(o)


def compare_e2_summaries(ref: dict, new: dict, prefix: str = "trained/") -> dict:
    """Max absolute deviation over every numeric leaf of ``per[<prefix>*]`` present in both."""
    a = {k: v for k, v in _flatten(ref.get("per", {})) if k.startswith(prefix)}
    b = {k: v for k, v in _flatten(new.get("per", {})) if k.startswith(prefix)}
    common = sorted(set(a) & set(b))
    dev = {k: abs(a[k] - b[k]) for k in common}
    worst = max(dev, key=dev.get) if dev else None
    key = {}
    for c in ("masked", "visible", "shuffled"):
        for s in ("90", "95", "99"):
            for q in ("phi", "phi_mismatched", "phi_perm", "phi_random"):
                k = f"{prefix}{c}.thresholds.{s}.{q}.estimate"
                if k in a and k in b:
                    key[f"{c}/{s}/{q}"] = {"m1": a[k], "recheck": b[k]}
    return {"n_compared": len(common), "n_only_ref": len(set(a) - set(b)), "n_only_new": len(set(b) - set(a)),
            "max_abs_dev": max(dev.values()) if dev else float("nan"), "argmax": worst, "key": key}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--size", default="17m")
    ap.add_argument("--models", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.stage == "m1_recheck":
        m1_recheck(a.out or "runs/rg/m1_recheck")
        return
    from .experiments import followup
    followup.main_stage(a)


if __name__ == "__main__":
    main()
