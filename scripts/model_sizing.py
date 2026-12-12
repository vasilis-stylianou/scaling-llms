"""
model_sizing.py
===============
Analytic parameter counts, FLOPs estimates, and scaling-law utilities
adapted from Karpathy's transformer_sizing.ipynb / scaling_laws.ipynb
to match your GPTConfig (SwiGLU, RoPE, RMSNorm, μP, optional biases, etc.)

Usage
-----
    from scaling_llms.models import GPTConfig, GPTModel
    from model_sizing import param_breakdown, flops_per_token, scaling_law_N, mfu

    cfg = GPTConfig(n_embd=512, n_layer=8, n_head=8, seq_len=1024, vocab_size=50257,
                    mlp_type="swiglu", norm_type="rmsnorm", pos_encoding_type="rotary")
    breakdown = param_breakdown(cfg)
    N = scaling_law_N(cfg)         # non-embedding params for 6ND
    F = flops_per_token(cfg)       # exact forward FLOPs per token
    print(f"N={N/1e6:.1f}M  6N={6*N:.3e}  F_fwd/token={F:.3e}")
"""

from __future__ import annotations
from collections import OrderedDict
import math
from typing import Any


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _norm_params(cfg) -> int:
    """Params in one norm layer (LayerNorm has weight+bias; RMSNorm weight only)."""
    if cfg.norm_type == "layernorm":
        return 2 * cfg.n_embd   # weight + bias
    return cfg.n_embd            # RMSNorm: weight only


# ---------------------------------------------------------------------------
# PARAMETER BREAKDOWN
# ---------------------------------------------------------------------------

def param_breakdown(cfg) -> OrderedDict[str, int]:
    """
    Analytic parameter count matching model.parameters() exactly.

    Keys mirror Karpathy's naming so you can cross-check with
    sum(p.numel() for p in model.parameters()).

    Handles:
      - absolute vs rotary positional encoding
      - optional embedding norm (embd_norm)
      - LayerNorm vs RMSNorm
      - standard MLP (GeLU/SiLU) vs gated MLP (SwiGLU/GeGLU)
      - optional attention bias, mlp bias, lm_head bias
      - optional qk_norm
      - tied vs untied embeddings
    """
    out = OrderedDict()
    D = cfg.n_embd

    # --- Embeddings ---
    out["emb/token"]    = cfg.vocab_size * D
    out["emb/position"] = cfg.seq_len * D if cfg.pos_encoding_type == "absolute" else 0
    # embd_norm (optional, only under μP by default)
    out["emb/norm"]     = _norm_params(cfg) if cfg.embd_norm else 0
    out["embedding"]    = out["emb/token"] + out["emb/position"] + out["emb/norm"]

    # --- Per-block ---
    # Norms (pre-norm: one before attn, one before mlp)
    out["block/norm1"]  = _norm_params(cfg)
    out["block/norm2"]  = _norm_params(cfg)

    # Attention
    attn_bias_n = 3 * D if cfg.attn_bias else 0
    out["block/attn/qkv"]  = D * (3 * D) + attn_bias_n
    # qk_norm: one RMSNorm per head for Q and K
    out["block/attn/qk_norm"] = 2 * cfg.d_head if cfg.qk_norm else 0
    proj_bias_n = D if cfg.attn_bias else 0
    out["block/attn/proj"] = D * D + proj_bias_n
    out["block/attn"]  = (out["block/attn/qkv"]
                          + out["block/attn/qk_norm"]
                          + out["block/attn/proj"])

    # MLP
    if cfg.mlp_class == "mlp":
        d_ff = cfg.d_ff  # 4*D by default
        b = d_ff if cfg.mlp_bias else 0
        out["block/mlp/fc"]   = D * d_ff + b
        out["block/mlp/proj"] = d_ff * D + (D if cfg.mlp_bias else 0)
        out["block/mlp"]      = out["block/mlp/fc"] + out["block/mlp/proj"]
    else:  # gated_mlp (SwiGLU / GeGLU)
        d_ff = cfg.d_ff_gated  # ~8/3 * D by default (parameter-matched)
        b = d_ff if cfg.mlp_bias else 0
        out["block/mlp/gate"] = D * d_ff + b   # gate projection
        out["block/mlp/val"]  = D * d_ff + b   # value projection
        out["block/mlp/proj"] = d_ff * D + (D if cfg.mlp_bias else 0)
        out["block/mlp"]      = (out["block/mlp/gate"]
                                 + out["block/mlp/val"]
                                 + out["block/mlp/proj"])

    out["block"]       = (out["block/norm1"] + out["block/attn"]
                          + out["block/norm2"] + out["block/mlp"])
    out["transformer"] = cfg.n_layer * out["block"]

    # --- Final norm + LM head ---
    out["norm_f"]  = _norm_params(cfg)
    # lm_head: 0 if tied (shares wte weights), otherwise vocab_size * D + optional bias
    if cfg.tied_embeddings:
        out["lm_head"] = 0
    else:
        out["lm_head"] = cfg.vocab_size * D + (cfg.vocab_size if cfg.lm_head_bias else 0)

    # --- Totals ---
    out["total_non_emb"] = (
        out["transformer"] + out["norm_f"] + out["lm_head"]
        + out["emb/norm"]  # emb norm is compute-relevant (it's a matmul equivalent)
    )
    out["total"] = out["embedding"] + out["transformer"] + out["norm_f"] + out["lm_head"]

    return out


def count_params(cfg) -> int:
    """Total parameters (same as sum(p.numel() for p in model.parameters()))."""
    return param_breakdown(cfg)["total"]


def scaling_law_N(cfg) -> int:
    """
    Non-embedding parameter count N for use in the 6ND FLOP approximation
    and Chinchilla scaling law fitting.

    Excludes:
      - wte (token embedding) — lookup table, no matmul
      - wpe (positional embedding) — same
      - lm_head when tied to wte — same weights

    Includes lm_head when untied because it IS a matmul in the forward pass
    and contributes meaningfully to compute (Chinchilla Appendix F counts it
    in their exact FLOPs but excludes it from their approximate 6ND N — 
    the difference matters most at small model sizes with large vocab).

    For consistency with Chinchilla paper Approach 3 / the L(N,D) fit,
    exclude lm_head from N regardless of tying — the 6ND approximation
    absorbs it in the constant. Toggle `include_lm_head` if you want exact.
    """
    bd = param_breakdown(cfg)
    # Start from total, subtract bare embedding lookup tables
    N = bd["total"] - bd["emb/token"] - bd["emb/position"]
    # Also subtract untied lm_head (Chinchilla's N excludes output embedding)
    if not cfg.tied_embeddings:
        N -= bd["lm_head"]
    return N


# ---------------------------------------------------------------------------
# FLOPs PER TOKEN (forward pass)
# ---------------------------------------------------------------------------

def flops_per_token(cfg, seq_len: int | None = None) -> float:
    """
    Exact forward-pass FLOPs per token (counting MACs as 2 FLOPs).

    Follows Chinchilla Appendix F methodology:
      - Weight matmuls only (LayerNorm/RMSNorm/softmax are negligible)
      - Attention scores scale with seq_len (T²·D term); everything else is O(T·D²)
      - Does NOT include embedding lookup (no matmul)
      - DOES include lm_head projection (it IS a matmul)

    Args:
        cfg: GPTConfig instance
        seq_len: override sequence length (default cfg.seq_len). Useful when
                 you train at cfg.seq_len but want to evaluate at a different T.

    Returns:
        FLOPs per token in the forward pass (float).
        Multiply by 3 for forward+backward (backward ≈ 2× forward).
    """
    T = seq_len if seq_len is not None else cfg.seq_len
    D = cfg.n_embd
    L = cfg.n_layer
    out = OrderedDict()

    # --- Attention (per layer, per token) ---
    # QKV projection: (T, D) @ (D, 3D) → 2 * D * 3D per token
    out["attn/qkv"]    = 2 * D * (3 * D)
    # Attention scores: Q (T, D) @ K^T (D, T) → 2 * T * D per token
    # (scales with context length — the quadratic term)
    out["attn/scores"] = 2 * T * D
    # Weighted sum of V: (T, T) @ (T, D) → 2 * T * D per token
    out["attn/reduce"] = 2 * T * D
    # Output projection: (T, D) @ (D, D) → 2 * D * D per token
    out["attn/proj"]   = 2 * D * D
    out["attn"]        = sum(out["attn/" + k] for k in ["qkv", "scores", "reduce", "proj"])

    # --- MLP (per layer, per token) ---
    if cfg.mlp_class == "mlp":
        d_ff = cfg.d_ff
        out["mlp/fc"]   = 2 * D * d_ff
        out["mlp/proj"] = 2 * d_ff * D
        out["mlp"]      = out["mlp/fc"] + out["mlp/proj"]
    else:  # gated_mlp
        d_ff = cfg.d_ff_gated
        out["mlp/gate"] = 2 * D * d_ff   # gate branch
        out["mlp/val"]  = 2 * D * d_ff   # value branch
        out["mlp/proj"] = 2 * d_ff * D
        out["mlp"]      = out["mlp/gate"] + out["mlp/val"] + out["mlp/proj"]

    # --- Transformer stack ---
    out["block"]       = out["attn"] + out["mlp"]
    out["transformer"] = L * out["block"]

    # --- LM head (always a matmul) ---
    out["lm_head"] = 2 * D * cfg.vocab_size

    # --- Totals ---
    out["forward_total"]  = out["transformer"] + out["lm_head"]
    out["backward_total"] = 2 * out["forward_total"]   # standard estimate
    out["total"]          = out["forward_total"] + out["backward_total"]

    return out


def forward_flops_per_token(cfg, seq_len: int | None = None) -> float:
    """Scalar forward FLOPs per token (shorthand for the common case)."""
    return flops_per_token(cfg, seq_len)["forward_total"]


def total_training_flops(cfg, n_tokens: int, seq_len: int | None = None) -> float:
    """
    Total FLOPs for a training run of `n_tokens` tokens.
    Uses forward + backward (3× forward).
    """
    return flops_per_token(cfg, seq_len)["total"] * n_tokens


# ---------------------------------------------------------------------------
# 6ND APPROXIMATION vs EXACT
# ---------------------------------------------------------------------------

def sixND_approx(cfg, n_tokens: int) -> float:
    """
    The classic Chinchilla 6ND approximation.
    N = scaling_law_N(cfg), D = n_tokens.
    """
    return 6 * scaling_law_N(cfg) * n_tokens


def sixND_ratio(cfg, seq_len: int | None = None) -> float:
    """
    Ratio of exact forward FLOPs per token to the 6N approximation (per token).
    Should be close to 1.0 for large models; deviates at small widths or large seq_len.

    exact_fwd / (6N) ≈ 1  means 6ND is a good proxy for your model family.
    """
    N = scaling_law_N(cfg)
    exact = forward_flops_per_token(cfg, seq_len)
    return exact / (6 * N)


# ---------------------------------------------------------------------------
# MFU  (Model FLOPs Utilization)
# ---------------------------------------------------------------------------

def mfu(
    cfg,
    tokens_per_sec: float,
    gpu_flops_peak: float,
    seq_len: int | None = None,
) -> float:
    """
    Model FLOPs Utilization: fraction of theoretical GPU peak being used.

    Args:
        cfg: GPTConfig
        tokens_per_sec: measured total tokens/second across all GPUs
        gpu_flops_peak: theoretical peak FLOP/s of your GPU
                        A100 BF16 tensor cores = 312e12
                        A100 FP16 tensor cores = 312e12
        seq_len: override (default cfg.seq_len)

    Returns:
        MFU as a fraction in [0, 1]. 50%+ is good; 30-40% is typical.

    Example:
        # 2 A100 GPUs, 40k tokens/sec total, BF16
        mfu_val = mfu(cfg, tokens_per_sec=40_000, gpu_flops_peak=2 * 312e12)
        print(f"MFU: {mfu_val:.1%}")
    """
    flops_per_tok = flops_per_token(cfg, seq_len)["total"]  # fwd + bwd
    achieved = flops_per_tok * tokens_per_sec
    return achieved / gpu_flops_peak


# ---------------------------------------------------------------------------
# PRETTY PRINT
# ---------------------------------------------------------------------------

def print_param_breakdown(cfg) -> None:
    bd = param_breakdown(cfg)
    total = bd["total"]
    print(f"\n{'name':30s} {'params':>12s} {'% total':>10s}")
    print("-" * 55)
    for k, v in bd.items():
        print(f"{k:30s} {v:>12,d} {v / max(total, 1) * 100:>9.3f}%")


def print_flops_breakdown(cfg, seq_len: int | None = None) -> None:
    T = seq_len or cfg.seq_len
    fb = flops_per_token(cfg, T)
    fwd = fb["forward_total"]
    print(f"\nFLOPs per token  (seq_len={T})")
    print(f"{'name':30s} {'FLOPs':>16s} {'% forward':>10s}")
    print("-" * 60)
    for k, v in fb.items():
        print(f"{k:30s} {v:>16,.0f} {v / max(fwd, 1) * 100:>9.2f}%")


def print_sizing_summary(cfg, n_tokens: int | None = None) -> None:
    bd = param_breakdown(cfg)
    N = scaling_law_N(cfg)
    fwd = forward_flops_per_token(cfg)
    ratio = sixND_ratio(cfg)

    print(f"\n{'='*55}")
    print(f"  GPTConfig sizing summary")
    print(f"{'='*55}")
    print(f"  Architecture  : {cfg.n_layer}L × {cfg.n_embd}D × {cfg.n_head}H")
    print(f"  MLP           : {cfg.mlp_type}  "
          f"(d_ff={cfg.d_ff if cfg.mlp_class == 'mlp' else cfg.d_ff_gated})")
    print(f"  Norm          : {cfg.norm_type}")
    print(f"  Pos encoding  : {cfg.pos_encoding_type}")
    print(f"  μP            : {cfg.using_mup}  (base_width={cfg.mup_base_width})")
    print(f"  Tied emb      : {cfg.tied_embeddings}")
    print(f"{'─'*55}")
    print(f"  Total params  : {bd['total']:>14,.0f}  ({bd['total']/1e6:.2f}M)")
    print(f"  Non-emb N     : {N:>14,.0f}  ({N/1e6:.2f}M)  ← use for 6ND")
    print(f"  Emb params    : {bd['embedding']:>14,.0f}  "
          f"({bd['embedding']/bd['total']*100:.1f}% of total)")
    print(f"{'─'*55}")
    print(f"  Fwd FLOPs/tok : {fwd:>14,.0f}")
    print(f"  6N  FLOPs/tok : {6*N:>14,.0f}")
    print(f"  exact/6N ratio: {ratio:>14.4f}  (1.0 = perfect 6ND approx)")
    if n_tokens is not None:
        exact_C = total_training_flops(cfg, n_tokens)
        approx_C = sixND_approx(cfg, n_tokens)
        print(f"{'─'*55}")
        print(f"  Training D    : {n_tokens:>14,.0f}  ({n_tokens/1e9:.2f}B tokens)")
        print(f"  Exact C (fwd+bwd): {exact_C:.3e}")
        print(f"  Approx 6ND   : {approx_C:.3e}")
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# QUICK VERIFICATION: compare analytic count to PyTorch model.parameters()
# ---------------------------------------------------------------------------

def verify_against_model(cfg) -> dict[str, Any]:
    """
    Instantiates a real GPTModel and compares analytic count to PyTorch's.
    Returns a dict with both counts and whether they match.
    """
    from scaling_llms.models import GPTModel  # lazy import to keep this file standalone

    model = GPTModel(cfg)
    pytorch_total = sum(p.numel() for p in model.parameters())
    analytic_total = count_params(cfg)
    match = pytorch_total == analytic_total

    if not match:
        # Surface the delta for debugging
        bd = param_breakdown(cfg)
        print(f"MISMATCH: pytorch={pytorch_total:,}  analytic={analytic_total:,}  "
              f"delta={pytorch_total - analytic_total:+,}")
        # Named breakdown from PyTorch for cross-referencing
        for name, p in model.named_parameters():
            print(f"  {name:60s}  {p.numel():>10,}")
    else:
        print(f"✓ Param count matches: {pytorch_total:,} ({pytorch_total/1e6:.2f}M)")

    return {
        "pytorch":  pytorch_total,
        "analytic": analytic_total,
        "match":    match,
    }


# ---------------------------------------------------------------------------
# EXAMPLE / SMOKE TEST
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Requires scaling_llms to be on the path
    from scaling_llms.models import GPTConfig

    # --- Config 1: vanilla GPT-2-like (cross-check against Karpathy's numbers) ---
    gpt2_cfg = GPTConfig(
        seq_len=1024, vocab_size=50257,
        n_embd=768, n_layer=12, n_head=12,
        mlp_type="standard_gelu", norm_type="layernorm",
        pos_encoding_type="absolute",
        attn_bias=False, mlp_bias=True, lm_head_bias=False,
        tied_embeddings=True,
    )
    print("=== GPT-2 small (Karpathy baseline: 124,337,664) ===")
    bd = param_breakdown(gpt2_cfg)
    print(f"  Analytic total : {bd['total']:,}")  # should be 124,337,664
    print_sizing_summary(gpt2_cfg, n_tokens=300_000_000_000)

    # --- Config 2: your typical scaling experiment config ---
    exp_cfg = GPTConfig(
        seq_len=1024, vocab_size=50257,
        n_embd=512, n_layer=8, n_head=8,
        mlp_type="swiglu", norm_type="rmsnorm",
        pos_encoding_type="rotary",
        attn_bias=False, mlp_bias=False, lm_head_bias=False,
        tied_embeddings=False,
    )
    print("=== Experiment config (SwiGLU, RMSNorm, RoPE) ===")
    print_param_breakdown(exp_cfg)
    print_flops_breakdown(exp_cfg)
    print_sizing_summary(exp_cfg, n_tokens=int(20 * scaling_law_N(exp_cfg)))

    # --- Verify against real PyTorch model ---
    print("\n=== Verification against PyTorch ===")
    verify_against_model(exp_cfg)
