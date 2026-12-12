from scaling_llms.lr_schedulers import LRSchedule
from scaling_llms.models import MLPType, NormType, PosEnc

# -------------------------
# DATA CONFIGS
# -------------------------
DATASET_KWARGS = dict(
    dataset_name="Salesforce/wikitext",
    dataset_config="wikitext-103-raw-v1",
    train_split="train",
    eval_split="validation",
    tokenizer_name="gpt2_tiktoken",
    text_field="text",
)

DATALOADER_KWARGS = dict(
    seq_len=1024,
    train_batch_size=64,
    train_global_batch_size=64,
    eval_batch_size=32,
    start_sample_idx=0,
    seed=42,
)

# -------------------------
# MODEL CONFIGS (mup_test proxy)
# -------------------------
BASE_WIDTH = 128


def gpt_hparams(width: int) -> dict:
    return dict(
        n_embd=width,
        n_layer=6,
        n_head=4,
        mlp_type=MLPType.STANDARD_GELU,
        mlp_bias=False,
        d_ff=None,
        norm_type=NormType.RMSNORM,
        pos_encoding_type=PosEnc.ROTARY,
        attn_bias=False,
        tied_embeddings=False,
        lm_head_bias=False,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
        mup_base_width=BASE_WIDTH,
    )


# -------------------------
# TRAINER CONFIGS
# -------------------------
WARMUP_STEPS = 100
DECAY_FRAC = 0.2
MIN_LR_RATIO = 0.0

TRAINER_ARGS = dict(
    lr=2**-9,  # mup_test optimum
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.0,
    precision="bf16",
    grad_clip_norm=1.0,
    device="auto",
    use_compile=False,
    seed=42,
    iter_mode="infinite",
    lr_schedule=LRSchedule.TRAPEZOIDAL,
    warmup_steps=WARMUP_STEPS,
    min_lr_ratio=MIN_LR_RATIO,
    enable_tb=False,
    net_log_freq=-1,
    sys_log_freq=100,
    eval_log_freq=100,
    ckpt_log_freq=-1,
    best_eval_nll_tol=1e-4,
    enable_cuda_timer=False,
)


def decay_steps(num_steps: int) -> int:
    return round(DECAY_FRAC * num_steps)


def wsd_args(num_steps: int, **overrides) -> dict:
    return {**TRAINER_ARGS, "num_steps": num_steps, "decay_steps": decay_steps(num_steps), **overrides}
