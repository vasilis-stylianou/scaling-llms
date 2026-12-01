from scaling_llms.constants import CKPT_FILES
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
    local_rank=0,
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
    eval_log_freq=-1,
    ckpt_log_freq=-1,
    best_eval_nll_tol=1e-4,
    enable_cuda_timer=False,
)
"""
Improve ckpt / logging logic. e.g instead of using frequency we can use pre-computed steps
e.g. ckpt_log_freq: int | set[int] 
    if int then interpret as freq (perhaps to derive set[int]?)
    else: check if step is in set[int] 
"""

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
    {
        "method": "resume",
        "run_name": "resume-from-trapezoidal-branch",
        "ckpt_filename": CKPT_FILES.trapezoidal_ckpt,
        "max_steps": TRAINER_ARGS["num_steps"]
    },
    {
        "method"
    }
]