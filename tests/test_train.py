"""Training loop: LR schedule, decay split, config loading, a 30-step tiny run per model type on
synthetic data (loss falls), and checkpoint/resume equivalence."""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from phase_encoder.config import N_SPECIAL, ModelConfig, TrainConfig
from phase_encoder.data import write_spans
from phase_encoder.train import (config_from_dict, decay_split, late_start, load_config, lr_at,
                                 run, total_steps, warmup_steps)

V = 64
TINY_MODEL = dict(vocab_size=V, n_modes=16, n_blocks=2, n_heads=4, head_dim=8, hidden_mult=4,
                  film_rank=4, max_len=32, n_ancilla=8, n_probes=2)
TINY_BASE = dict(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0)


def _spans(n, rng, min_len=10, max_len=32):
    """Deterministic-ish Markov chain over the regular vocabulary: learnable structure."""
    out = []
    R = V - N_SPECIAL
    for _ in range(n):
        L = int(rng.integers(min_len, max_len + 1))
        x = [int(rng.integers(R))]
        for _ in range(L - 1):
            x.append((3 * x[-1] + 1) % R if rng.random() < 0.9 else int(rng.integers(R)))
        out.append([t + N_SPECIAL for t in x])
    return out


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    rng = np.random.default_rng(0)
    write_spans(d / "train", _spans(600, rng))
    write_spans(d / "heldout", _spans(64, rng))
    np.save(d / "typo_table.npy", rng.integers(N_SPECIAL, V, size=(V, 8)).astype(np.int32))
    np.save(d / "synonym_table.npy", rng.integers(N_SPECIAL, V, size=(V, 8)).astype(np.int32))
    return d


def tiny_cfg(synth, model_type="pse", steps=30, **kw):
    d = dict(model_type=model_type, data=str(synth / "train"), eval_data=str(synth / "heldout"),
             data_dir=str(synth), batch_size=8, seq_len=32, total_tokens=steps * 8 * 32,
             lr=3e-3, warmup_steps=3, log_every=5, eval_every=1000, eval_batches=2, eval_chunk=4,
             ckpt_every=1000, idx_bucket=32, model=dict(TINY_MODEL))
    if model_type != "pse":
        d["baseline"] = dict(TINY_BASE)
        if model_type == "simcse":
            d["baseline"]["views"] = "noise"
    d.update(kw)
    return config_from_dict(d)


def read_log(run_dir):
    return [json.loads(l) for l in (Path(run_dir) / "log.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------------------------------------

def test_steps_and_schedule():
    cfg = TrainConfig(total_tokens=100_000_000, batch_size=64)
    T = total_steps(cfg)
    assert T == 12207
    assert warmup_steps(cfg, T) == 1000
    assert total_steps(TrainConfig()) == 1221 and warmup_steps(TrainConfig(), 1221) == 122
    assert late_start(cfg, T) == T - 1221
    lr = np.array([lr_at(cfg, T, s) for s in range(T)])
    W = 1000
    assert lr[0] == pytest.approx(1e-3 / W)
    assert np.all(np.diff(lr[:W]) > 0) and lr[W - 1] == pytest.approx(1e-3)
    assert np.all(np.diff(lr[W:]) <= 1e-12)
    assert lr[-1] == pytest.approx(0.0, abs=1e-12)
    mid = W + (T - W) // 2
    assert lr[mid] == pytest.approx(5e-4, rel=1e-3)
    # mx version (used inside the optimizer) agrees with the python version
    for s in (0, 5, W - 1, W, mid, T - 1):
        assert float(lr_at(cfg, T, mx.array(s, mx.uint64))) == pytest.approx(lr[s], rel=1e-5, abs=1e-12)


def test_decay_split():
    from phase_encoder.model import PhaseSpaceEncoder
    from baselines.bert import BertConfig, BertSmall
    m = PhaseSpaceEncoder(ModelConfig(**TINY_MODEL))
    decay, nodecay = decay_split(m)
    for k in ("encoder.embedding.E_U", "encoder.embedding.P", "encoder.embedding.log_hbar",
              "decoder.log_sigma_m", "sentence_head.log_tau", "sentence_head.g_s",
              "rec_decoder.pos", "rec_decoder.log_var", "rec_decoder.l1.bias",
              "encoder.blocks_a.0.g", "encoder.blocks_b.0.W_r.bias",
              "encoder.blocks_b.0.film_kick.gamma0"):
        assert k in nodecay, k
    for k in ("encoder.blocks_b.0.K_kick", "encoder.blocks_b.0.A1", "encoder.blocks_b.0.W_r.weight",
              "encoder.blocks_a.0.W_q.weight", "rec_decoder.l1.weight"):
        assert k in decay, k
    b = BertSmall(BertConfig(vocab_size=V, **TINY_BASE))
    decay, nodecay = decay_split(b)
    assert "encoder.embedding.weight" in nodecay and "head.bias" in nodecay
    assert "encoder.layers.0.ln1.weight" in nodecay
    assert "encoder.layers.0.ffn.fc1.weight" in decay


def test_load_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model_type: simcse\ntotal_tokens: 1000\nbaseline:\n  views: noise\nmodel:\n  n_blocks: 3\n")
    cfg = load_config(p, ["model.hidden_mult=8", "baseline.temperature=0.1", "lr=2e-3"])
    assert cfg.model.n_blocks == 3 and cfg.model.hidden_mult == 8
    assert cfg.baseline == {"views": "noise", "temperature": 0.1} and cfg.lr == 2e-3
    with pytest.raises(ValueError):
        config_from_dict({"nope": 1})
    with pytest.raises(TypeError):
        config_from_dict({"model_type": "bert", "baseline": {"nope": 1}})


def test_repo_configs_parse():
    root = Path(__file__).resolve().parent.parent / "configs"
    files = sorted(root.glob("*.yaml"))
    assert len(files) >= 14
    for f in files:
        load_config(f)


@pytest.mark.parametrize("model_type", ["pse", "bert", "simcse", "tsdae"])
def test_tiny_run_loss_falls(synth, tmp_path, model_type):
    cfg = tiny_cfg(synth, model_type, steps=30, eval_every=30)
    out = run(cfg, tmp_path / model_type, quiet=True)
    assert out["step"] == 30
    recs = [r for r in read_log(tmp_path / model_type) if "loss" in r and not r.get("eval")]
    assert recs[-1]["loss"] < recs[0]["loss"] - 0.05, [r["loss"] for r in recs]
    ev = [r for r in read_log(tmp_path / model_type) if r.get("eval")]
    assert len(ev) == 1 and np.isfinite(ev[0]["loss" if model_type != "tsdae" else "rec_nll"])
    if model_type == "pse":
        assert out["violations_total"] == 0
        r = recs[-1]
        for k in ("hbar", "sigma_m", "tau", "hbar_over_sigma_m2", "grad_norm", "lr", "tokens",
                  "violations_total", "ms_per_step"):
            assert k in r, k
        for k in ("blk_lam", "blk_abs_r", "blk_sa", "blk_sb", "blk_abs_c", "blk_violations"):
            assert len(r[k]) == TINY_MODEL["n_blocks"], k
        for k in ("tok_loss", "tok_nll", "sent_acc", "rec_loss", "hbar_over_nn2", "acc_mask",
                  "nll_typo", "acc_clean"):
            assert k in ev[0], k
    if model_type in ("bert", "simcse"):
        assert "acc_mask" in ev[0] and "tok_nll" in ev[0]
    assert (tmp_path / model_type / "ckpt" / "final" / "model.safetensors").exists()
    assert (tmp_path / model_type / "config.yaml").exists()


@pytest.fixture
def cpu():
    """MLX's GPU backward of gathers (E_U[ids], embedding lookups) accumulates with atomics, so two
    identical fresh GPU runs already differ (~3e-5 after 10 steps, growing to ~1e-2 by step 20
    through Adam's sign-like updates of near-zero gradients). On the CPU the same code is
    bitwise deterministic, so resume equivalence is tested there exactly."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _params(m):
    return dict(tree_flatten(m.parameters()))


@pytest.mark.parametrize("model_type", ["pse", "bert"])
def test_resume_matches(synth, tmp_path, model_type, cpu):
    """20 straight steps vs 10 + resume + 10 on the CPU: bitwise identical parameters and logs.
    PSE uses late_probes from step 18 on, so the probe switch is crossed after the resume."""
    cfg = tiny_cfg(synth, model_type, steps=20, eval_batches=1)
    a = _params(run(cfg, tmp_path / "a", quiet=True)["model"])
    run(cfg, tmp_path / "b", max_steps=10, quiet=True)
    assert (tmp_path / "b" / "ckpt" / "step_000010").exists()
    b = _params(run(cfg, tmp_path / "b", resume=True, quiet=True)["model"])
    assert a.keys() == b.keys()
    worst = max(float(mx.max(mx.abs(a[k] - b[k]))) for k in a)
    assert worst == 0.0, worst
    la = [r for r in read_log(tmp_path / "a") if r.get("step") == 20 and "loss" in r]
    lb = [r for r in read_log(tmp_path / "b") if r.get("step") == 20 and "loss" in r]
    for x, y in zip(la, lb):
        assert x["loss"] == y["loss"] and x.get("tokens") == y.get("tokens")


@pytest.mark.parametrize("kw", [dict(act_checkpoint=False), dict(compile=False, concat_views=False),
                                dict(aux_every=4)])
def test_pse_loop_variants(synth, tmp_path, kw):
    """Inline aux (compiled, no checkpointing), the uncompiled two-forward path, and sparse aux."""
    cfg = tiny_cfg(synth, "pse", steps=12, eval_batches=1, **kw)
    out = run(cfg, tmp_path / "v", quiet=True)
    recs = [r for r in read_log(tmp_path / "v") if "loss" in r and not r.get("eval")]
    assert out["step"] == 12 and all(np.isfinite(r["loss"]) for r in recs)
    assert out["violations_total"] == 0
    assert "blk_lam" in recs[-1]
    n_aux = recs[-1]["aux_steps_total"]
    assert n_aux == (12 if kw.get("aux_every", 1) == 1 else 5)    # steps 0,4,8 + log steps 4,9 -> {0,4,8,9,11}


def test_nan_abort(synth, tmp_path):
    cfg = tiny_cfg(synth, "pse", steps=10, lr=1e30, warmup_steps=1, grad_clip=1e30)
    with pytest.raises(SystemExit):
        run(cfg, tmp_path / "nan", quiet=True)
    diags = list((tmp_path / "nan" / "ckpt").glob("diag_step_*"))
    assert len(diags) == 1
    meta = json.loads((diags[0] / "meta.json").read_text())
    assert meta["abort"] is True
    w = mx.load(str(diags[0] / "model.safetensors"))
    assert all(bool(mx.all(mx.isfinite(v))) for v in w.values())


@pytest.mark.parametrize("rot", ["mode", "ctx"])
def test_pse_phase_rot_smoke(synth, tmp_path, rot):
    """10 compiled, activation-checkpointed steps with the phase rotation on: finite, valid, and
    the rotation leaves its identity initialization."""
    model_kw = dict(TINY_MODEL, phase_rot=rot)
    cfg = tiny_cfg(synth, "pse", steps=10, eval_batches=1, model=model_kw)
    assert cfg.compile and cfg.act_checkpoint and cfg.model.phase_rot == rot
    out = run(cfg, tmp_path / rot, quiet=True)
    recs = [r for r in read_log(tmp_path / rot) if "loss" in r and not r.get("eval")]
    assert out["step"] == 10 and all(np.isfinite(r["loss"]) for r in recs)
    assert out["violations_total"] == 0
    p = dict(tree_flatten(out["model"].parameters()))
    for i in range(TINY_MODEL["n_blocks"]):
        assert float(mx.max(mx.abs(p[f"encoder.blocks_b.{i}.theta0"]))) > 0
        if rot == "ctx":
            assert float(mx.max(mx.abs(p[f"encoder.blocks_b.{i}.W_theta.weight"]))) > 0
    decay, nodecay = decay_split(out["model"])
    assert "encoder.blocks_b.0.theta0" in nodecay
    if rot == "ctx":
        assert "encoder.blocks_b.0.W_theta.weight" in decay
