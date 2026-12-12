from scaling_llms.models import NormType, MLPType, PosEnc
from scaling_llms.lr_schedulers import LRSchedule

EXPERIMENT_NAME = "trap_lr_sched_test"

# -------------------------
# DATA CONFIGS
# -------------------------
DATASET_KWARGS = dict(
    dataset_name="Salesforce/wikitext",
    dataset_config="wikitext-103-raw-v1",
    train_split="train",
    eval_split="validation",
    tokenizer_name="gpt2_tiktoken",
    text_field="text"
)

DATALOADER_KWARGS = dict(
    seq_len=512,
    train_batch_size=64,          
    train_global_batch_size=64,
    eval_batch_size=32,
    start_sample_idx=0,
    seed=42
)

# -------------------------
# MODEL CONFIGS
# -------------------------
GPT_HPARAMS = dict(
    # --- Dimensions ---
    n_embd=128,
    n_layer=4,           
    n_head=2,
    # --- MLP ---
    mlp_type=MLPType.STANDARD_GELU,
    mlp_bias=False,
    d_ff = None,  
    # --- Normalization ---
    norm_type=NormType.RMSNORM,
    # --- Positional Encoding ---
    pos_encoding_type=PosEnc.ROTARY,
    # --- Attention / LM head ---
    attn_bias=False,
    tied_embeddings=False,
    lm_head_bias=False,
   # --- Dropout ---
    attn_pdrop=0.0,
    resid_pdrop=0.0,
)

# -------------------------
# TRAINER CONFIGS
# -------------------------
TRAINER_ARGS = dict(
    # Optimization
    num_steps=100, 
    lr=3e-4,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.0,
    weight_decay_base_depth=None,
    precision="bf16",
    grad_clip_norm=1.0,
    device="auto",

    # Runtime
    use_compile=False,
    seed=42,

    # Dataloader
    iter_mode="infinite",

    # LR Scheduler
    lr_schedule=LRSchedule.TRAPEZOIDAL,
    warmup_steps=20,
    min_lr_ratio=0.5,
    decay_steps=20,

    # Trackers / Logging
    enable_tb=False,
    net_log_freq=-1,
    sys_log_freq=-1,
    eval_log_freq=10,  # also evaluates at every run's last step, so branches can be compared
    ckpt_log_freq=-1,
    best_eval_nll_tol=1e-4,
    # Extra eval + kept checkpoint (step_<s>.pt) after these steps, on top of the
    # *_log_freq cadences; never rotated out, so they are the branch points.
    # Ints or LR phase names: "stable_end" = step 79 here (warmup 0..19, stable
    # 20..79, decay 80..99) and resumes exactly at the first decay step.
    ckpt_steps=[39, 59, "stable_end"],
    enable_cuda_timer=False,
)

# One long warmup-stable-decay run, then decay branches off its stable phase:
# each branch is the run you would get by training a shorter WSD schedule from
# scratch, without re-training the shared warmup + stable steps.
RUNS = [
    {
        "method": "start",
        "run_name": "long-run",
        "overwrite": False,
        "dataset_kwargs": DATASET_KWARGS,
        "dataloader_kwargs": DATALOADER_KWARGS,
        "trainer_kwargs": TRAINER_ARGS,
        "gpt_hparams": GPT_HPARAMS,
        "ignore_if_run_exists": True,
    },
    # Check: no overrides from the stable end, so steps 80..99 should match
    # long-run's own decay (up to GPU non-determinism).
    {
        "method": "branch",
        "run_name": "branch-79-check",
        "ckpt_run_name": "long-run",
        "ckpt_step": "stable_end",
        "ignore_if_run_exists": True,
    },
    # 80-step WSD: stable until step 59, decay 60..79.
    {
        "method": "branch",
        "run_name": "branch-59-decay20",
        "ckpt_run_name": "long-run",
        "ckpt_step": 59,
        "trainer_overrides": {"num_steps": 80, "decay_steps": 20},
        "ignore_if_run_exists": True,
    },
    # 60-step WSD: stable until step 39, decay 40..59.
    {
        "method": "branch",
        "run_name": "branch-39-decay20",
        "ckpt_run_name": "long-run",
        "ckpt_step": 39,
        "trainer_overrides": {"num_steps": 60, "decay_steps": 20},
        "ignore_if_run_exists": True,
    },
]