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
    r_max: float = 2.0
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

    def to_dict(self):
        return asdict(self)
