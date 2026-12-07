"""Entry point of the Ettin extension of milestone M1: E1 (Fisher spectrum, H2) and E2 (contextual
visibility, H3) on the four Ettin models of one size (``jhu-clsp/ettin-{encoder,enc-from-dec,decoder,
dec-from-enc}-<size>``), with random-init controls for the encoder and the decoder.

    uv run python -m readout_geometry.run_ettin --size 17m --stage extract|e1|e2|report|all \\
        [--smoke] [--models encoder,decoder,...] [--out runs/rg/ettin17m]

Layout: ``<out>/positions/`` (position sets shared by all models), ``<out>/<model>/`` (per model:
``cache/{trained,init}/``, ``extract/``, ``e1/``, ``e2/``, ``config.json``, ``timings.json``);
``--smoke`` writes to ``<out>_smoke`` and ``report/rg/smoke/``. Every stage is resumable. The report
(``report/rg/ettin-<size>-results.md``) covers every model whose E1 and E2 summaries exist.
WiC (H4) is not part of this run.
"""
from __future__ import annotations

import argparse

from .experiments import common as C

STAGES = ("extract", "e1", "e2", "report")


def _models(arg: str | None) -> list[str]:
    if not arg:
        return list(C.ETTIN_ORDER)
    out = []
    for m in arg.split(","):
        m = m.strip()
        m = m if m.startswith("ettin-") else f"ettin-{m}"
        if m not in C.ETTIN_MODELS:
            raise SystemExit(f"unknown model {m!r}; choose from {', '.join(C.ETTIN_ORDER)}")
        out.append(m)
    return [m for m in C.ETTIN_ORDER if m in out]


def check_same_tokenizer(cfgs) -> None:
    """The shared position sets require one tokenizer for all models."""
    from transformers import AutoTokenizer
    ref = None
    for cfg in cfgs:
        t = AutoTokenizer.from_pretrained(cfg.model_name, local_files_only=True)
        sig = (t.get_vocab(), t.mask_token_id, t.pad_token_id, tuple(sorted(t.all_special_ids)))
        if ref is None:
            ref = (cfg.model_name, sig)
        elif sig != ref[1]:
            raise SystemExit(f"tokenizer of {cfg.model_name} differs from {ref[0]}; positions cannot be shared")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="17m")
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--smoke", action="store_true", help="small subset, separate output directory")
    ap.add_argument("--models", default=None,
                    help="comma-separated subset of encoder, enc-from-dec, dec-from-enc, decoder (default all)")
    ap.add_argument("--out", default=None, help="run root (default runs/rg/ettin<size>)")
    ap.add_argument("--device", default=None, help="torch device (default: mps if available)")
    ap.add_argument("--exact-batch", type=int, default=None,
                    help="rows per exact-Fisher call (default 384; larger is faster but needs more memory)")
    a = ap.parse_args(argv)
    models = _models(a.models)
    cfgs = []
    for m in models:
        cfg = C.get_ettin_config(m, a.size, a.smoke, a.out)
        cfg.device = a.device
        if a.exact_batch:
            cfg.exact_batch = a.exact_batch
        cfg.out.mkdir(parents=True, exist_ok=True)
        C.write_json(cfg.out / "config.json", cfg.to_json())
        cfgs.append(cfg)
    stages = STAGES if a.stage == "all" else (a.stage,)
    if "extract" in stages:
        check_same_tokenizer(cfgs)
    for s in stages:
        if s == "report":
            from .experiments import report_ettin
            report_ettin.run(a.size, a.smoke, a.out)
            continue
        if s == "extract":
            from .experiments import extract as mod
        elif s == "e1":
            from .experiments import e1_spectrum as mod
        else:
            from .experiments import e2_context as mod
        for cfg in cfgs:
            C.log(f"##### {cfg.model_name}: stage {s}")
            mod.run(cfg)


if __name__ == "__main__":
    main()
