"""Model, data and training configuration (spec §8). Ablation switches live here."""
from dataclasses import dataclass, field, asdict

# Special token ids, fixed across tokenizer, data, noise, model and baselines.
PAD_ID, UNK_ID, MASK_ID, CLS_ID, SEP_ID = 0, 1, 2, 3, 4
N_SPECIAL = 5

# Corruption kinds produced by noise.Corruptor (int8 array, same shape as ids).
KIND_CLEAN, KIND_TYPO, KIND_SYNONYM, KIND_RANDOM, KIND_MASK = 0, 1, 2, 3, 4


@dataclass
class ModelConfig:
    vocab_size: int = 16000
    n_modes: int = 128
    n_blocks: int = 6
    n_heads: int = 4
    head_dim: int = 32
    hidden_mult: int = 4            # m = hidden_mult * n_modes
    film_rank: int = 32
    gamma_max: float = 1.0
    r_max: float = 0.5              # spec: 2.0; diverges in training (squeeze saturates, variances reach 1e8)
    rho_min: float = 0.1
    max_len: int = 128
    score: str = "v1"               # v0 | v1 | v2 (§5.1)
    cov_mode: str = "hutchinson"    # exact | hutchinson | diag
    n_probes: int = 2
    # ablations
    shear: str = "wide"             # wide | mode (v0.1) | ancilla (§5.4)
    n_ancilla: int = 128            # only for shear == "ancilla"
    learn_hbar: bool = True
    log_hbar_init: float = 0.0      # H1 ablation: learn_hbar=False, log_hbar_init=log(1e-3)
    zero_c: bool = False            # H3 ablation: c := 0 after every operation
    gamma_init: float = 0.0         # std of the kick/drift gains gamma0 at init (spec: 0, B = identity)
    phase_rot: str = "none"         # none | mode | ctx: per-mode (a, b) rotation at the end of B
    log_tau_init: float = 4.6      # tau ~ 100 (span length); tau = 1 makes InfoNCE far too sharp at init

    @property
    def hidden(self) -> int:
        return self.hidden_mult * self.n_modes


@dataclass
class NoiseConfig:
    p_min: float = 0.05
    p_max: float = 0.8
    fixed_p: float | None = None    # ablation: 0.15 disables sampling and 1/p weighting
    share_typo: float = 0.30
    share_synonym: float = 0.25
    share_random: float = 0.15
    share_mask: float = 0.30
    clean_loss_frac: float = 0.10
    w_max: float = 10.0


@dataclass
class TrainConfig:
    data: str = "data/train_10m"
    batch_size: int = 64
    total_tokens: int = 10_000_000
    lr: float = 1e-3
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    alpha_sent: float = 0.1
    gamma_rec: float = 0.1
    late_probes: int = 8            # for the last 10% of steps
    ckpt_every: int = 500
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    # --- training loop (phase_encoder/train.py) ---
    model_type: str = "pse"         # pse | bert | simcse | tsdae
    baseline: dict = field(default_factory=dict)   # kwargs of the baseline's config dataclass
    data_dir: str = "data"          # noise tables (typo/synonym)
    seq_len: int = 128              # batches are padded to this length; steps = tokens/(B*seq_len)
    grad_clip: float = 1.0
    log_every: int = 20
    eval_every: int = 500
    eval_data: str = "data/heldout_1m"
    eval_batches: int = 20
    eval_seed: int = 12345          # fixed span choice and corruption for every evaluation
    eval_cov_mode: str = "exact"    # PSE covariance mode at evaluation
    eval_chunk: int = 16            # spans per forward at evaluation (memory)
    keep_ckpts: int = 2
    compile: bool = True
    act_checkpoint: bool = True     # PSE: recompute blocks in the backward pass
    concat_views: bool = True       # PSE: encode both views in one 2B forward
    aux_mode: str = "auto"          # PSE aux stats: inline | separate (extra no-grad forward) | auto
    aux_every: int = 1              # PSE, separate aux: stats/violations every k steps (+~300 ms each)
    idx_bucket: int = 512           # PSE: loss-position count padded to a multiple (compile shapes)

    def to_dict(self):
        return asdict(self)
