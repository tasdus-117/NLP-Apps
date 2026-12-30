"""
Lab 06 — Pure NumPy Scaled Dot-Product Attention & Self-Attention.

Implements:
- softmax(x, axis=-1): numerically stable softmax with safe handling of fully masked rows.
- attention_entropy(weights, axis=-1): Shannon entropy in nats.
- scaled_dot_product_attention(Q, K, V, mask=None, temperature=1.0, scale=True):
  supports 2D (N_q, d_k) and 3D batched (B, N_q, d_k) inputs, masking, scaling toggle,
  and temperature scaling.
- self_attention_numpy(X, W_Q, W_K, W_V, mask=None, temperature=1.0, scale=True):
  full self-attention projection flow Q, K, V -> scores -> weights -> context.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along ``axis``.

    Safely handles rows where every entry is ``-np.inf`` (e.g. completely masked
    queries) by returning ``0.0`` instead of ``NaN``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    x_max = np.max(x_arr, axis=axis, keepdims=True)
    # Rows that are entirely -inf would yield (-inf) - (-inf) = NaN; replace max with 0 there.
    safe_max = np.where(np.isfinite(x_max), x_max, 0.0)
    shifted = x_arr - safe_max
    exp_x = np.exp(shifted)
    # Ensure exact 0 where input was -inf
    exp_x = np.where(np.isfinite(x_arr), exp_x, 0.0)
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return np.divide(exp_x, denom, out=np.zeros_like(exp_x), where=denom > 0.0)


def attention_entropy(weights: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute Shannon entropy ``H(p) = -sum(p * ln(p))`` in nats."""
    p = np.asarray(weights, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > 0.0, np.log(p), 0.0)
    return -np.sum(np.where(p > 0.0, p * log_p, 0.0), axis=axis)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
    temperature: float = 1.0,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy Scaled Dot-Product Attention.

    Parameters
    ----------
    Q : np.ndarray
        Query matrix of shape ``(N_q, d_k)`` or ``(B, N_q, d_k)``.
    K : np.ndarray
        Key matrix of shape ``(N_k, d_k)`` or ``(B, N_k, d_k)``.
    V : np.ndarray
        Value matrix of shape ``(N_k, d_v)`` or ``(B, N_k, d_v)``.
    mask : np.ndarray | None, optional
        Boolean or binary (0/1) keep-mask broadcastable to ``scores.shape``.
        Entries equal to ``False`` or ``0`` are masked out (receive weight ``0.0``).
    temperature : float, default=1.0
        Softmax temperature ``T > 0``. Smaller ``T`` sharpens the distribution;
        larger ``T`` flattens it.
    scale : bool, default=True
        If ``True``, divide dot-product scores by ``sqrt(d_k)``.

    Returns
    -------
    scores : np.ndarray
        (Scaled, temperature-adjusted, masked) attention logits.
    attention_weights : np.ndarray
        Normalized attention probability matrix ``A = softmax(scores)``.
    context : np.ndarray
        Context representation ``C = A @ V``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {temperature}")

    Q_arr = np.asarray(Q, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    V_arr = np.asarray(V, dtype=np.float64)

    if Q_arr.ndim not in (2, 3) or K_arr.ndim != Q_arr.ndim or V_arr.ndim != Q_arr.ndim:
        raise ValueError(
            f"Q, K, V must all be 2D or all 3D; got shapes {Q_arr.shape}, {K_arr.shape}, {V_arr.shape}"
        )
    if Q_arr.shape[-1] != K_arr.shape[-1]:
        raise ValueError(f"Q and K last dim must match, got {Q_arr.shape[-1]} vs {K_arr.shape[-1]}")
    if K_arr.shape[-2] != V_arr.shape[-2]:
        raise ValueError(f"K and V sequence len must match, got {K_arr.shape[-2]} vs {V_arr.shape[-2]}")

    d_k = Q_arr.shape[-1]
    scores = np.matmul(Q_arr, np.swapaxes(K_arr, -2, -1))
    if scale:
        scores = scores / np.sqrt(d_k)
    if temperature != 1.0:
        scores = scores / float(temperature)

    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.dtype == np.bool_:
            keep = mask_arr
        else:
            keep = mask_arr != 0
        scores = np.where(keep, scores, -np.inf)

    attention_weights = softmax(scores, axis=-1)
    context = np.matmul(attention_weights, V_arr)
    return scores, attention_weights, context


def self_attention_numpy(
    X: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    mask: np.ndarray | None = None,
    temperature: float = 1.0,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full Self-Attention forward pass in pure NumPy.

    Computes ``Q = X @ W_Q``, ``K = X @ W_K``, ``V = X @ W_V`` and applies
    :func:`scaled_dot_product_attention`.

    Returns
    -------
    Q, K, V, scores, attention_weights, context
    """
    X_arr = np.asarray(X, dtype=np.float64)
    Q = np.matmul(X_arr, np.asarray(W_Q, dtype=np.float64))
    K = np.matmul(X_arr, np.asarray(W_K, dtype=np.float64))
    V = np.matmul(X_arr, np.asarray(W_V, dtype=np.float64))
    scores, attention_weights, context = scaled_dot_product_attention(
        Q, K, V, mask=mask, temperature=temperature, scale=scale
    )
    return Q, K, V, scores, attention_weights, context


def _run_smoke_tests() -> dict[str, np.ndarray]:
    """Run unit/smoke tests covering normalization, stability, masking, temperature, batching, and Bài 21."""
    # (a) Normalization: weights sum to 1.0 and are non-negative
    Q1 = np.array([[1.0, 0.0]])
    K1 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    V1 = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])
    s1, a1, c1 = scaled_dot_product_attention(Q1, K1, V1)
    assert np.all(a1 >= 0.0), "Attention weights must be non-negative"
    assert np.allclose(a1.sum(axis=-1), 1.0, atol=1e-12), "Attention weights must sum to 1"

    # (b) Numerical stability with huge logits (1e4)
    huge_logits = np.array([[1e4, 1e4 + 1.0, 1e4 + 2.0]])
    sm_huge = softmax(huge_logits, axis=-1)
    sm_base = softmax(np.array([[0.0, 1.0, 2.0]]), axis=-1)
    assert np.all(np.isfinite(sm_huge)), "Softmax produced NaN/Inf on large logits"
    assert np.allclose(sm_huge, sm_base, atol=1e-12), "Shift-invariance failed on large logits"

    # (c) Masking: masked entries get exact 0.0; all-masked row stays finite (all 0.0)
    mask_partial = np.array([[1, 0, 1]])
    _, a_masked, _ = scaled_dot_product_attention(Q1, K1, V1, mask=mask_partial)
    assert a_masked[0, 1] == 0.0, f"Masked entry must be 0.0, got {a_masked[0, 1]}"
    assert np.isclose(a_masked.sum(), 1.0, atol=1e-12), "Unmasked entries must sum to 1.0"

    mask_all_zero = np.array([[0, 0, 0]], dtype=bool)
    _, a_all_masked, c_all_masked = scaled_dot_product_attention(Q1, K1, V1, mask=mask_all_zero)
    assert np.all(np.isfinite(a_all_masked)) and np.all(a_all_masked == 0.0), "All-masked row must be 0 without NaN"
    assert np.all(np.isfinite(c_all_masked)) and np.all(c_all_masked == 0.0), "All-masked context must be 0 without NaN"

    # (d) Temperature behavior: lower T -> higher max weight & lower entropy
    # Also cross-check calculations.md (s = [1, 2, 3], T in {0.5, 1.0, 2.0})
    s_temp = np.array([[1.0, 2.0, 3.0]])
    a_t05 = softmax(s_temp / 0.5)
    a_t10 = softmax(s_temp / 1.0)
    a_t20 = softmax(s_temp / 2.0)
    h_t05 = float(attention_entropy(a_t05)[0])
    h_t10 = float(attention_entropy(a_t10)[0])
    h_t20 = float(attention_entropy(a_t20)[0])
    assert a_t05.max() > a_t10.max() > a_t20.max(), "Lower temperature must increase max weight"
    assert h_t05 < h_t10 < h_t20, "Lower temperature must decrease entropy"
    assert np.allclose(a_t05[0], [0.0159, 0.1173, 0.8668], atol=1e-3), f"T=0.5 mismatch: {a_t05}"
    assert np.allclose(a_t10[0], [0.0900, 0.2447, 0.6652], atol=1e-3), f"T=1.0 mismatch: {a_t10}"
    assert np.allclose(a_t20[0], [0.1863, 0.3072, 0.5065], atol=1e-3), f"T=2.0 mismatch: {a_t20}"

    # Verify temperature inside scaled_dot_product_attention directly
    _, a_low_t, _ = scaled_dot_product_attention(Q1, K1, V1, temperature=0.25)
    _, a_high_t, _ = scaled_dot_product_attention(Q1, K1, V1, temperature=2.5)
    assert a_low_t.max() > a1.max() > a_high_t.max()
    assert float(attention_entropy(a_low_t)[0]) < float(attention_entropy(a1)[0]) < float(attention_entropy(a_high_t)[0])

    # (e) 2D & 3D batched consistency + Bai 21 self_attention_numpy exact verification
    rng = np.random.default_rng(42)
    Q_b = rng.standard_normal((3, 4, 8))
    K_b = rng.standard_normal((3, 5, 8))
    V_b = rng.standard_normal((3, 5, 6))
    mask_b = np.array([
        [[1, 1, 1, 0, 0]],
        [[1, 1, 1, 1, 0]],
        [[1, 1, 1, 1, 1]],
    ], dtype=bool)
    _, attn_b, ctx_b = scaled_dot_product_attention(Q_b, K_b, V_b, mask=mask_b)
    for b in range(3):
        _, attn_single, ctx_single = scaled_dot_product_attention(Q_b[b], K_b[b], V_b[b], mask=mask_b[b])
        assert np.allclose(attn_b[b], attn_single, atol=1e-12), f"3D vs 2D mismatch on batch {b}"
        assert np.allclose(ctx_b[b], ctx_single, atol=1e-12), f"3D vs 2D context mismatch on batch {b}"

    # Bai 21 ("I", "like", "cats") from calculations.md
    X_21 = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    W_Q_21 = np.array([[1.0, 0.0], [0.0, 1.0]])
    W_K_21 = np.array([[1.0, 1.0], [0.0, 1.0]])
    W_V_21 = np.array([[1.0, 0.0], [1.0, 2.0]])
    Q_21, K_21, V_21, S_21, A_21, Z_21 = self_attention_numpy(X_21, W_Q_21, W_K_21, W_V_21)

    expected_A_21 = np.array([
        [0.4011, 0.4011, 0.1978],
        [0.2840, 0.5760, 0.1400],
        [0.2483, 0.5035, 0.2483],
    ])
    expected_Z_21 = np.array([
        [1.4011, 1.1978],
        [1.5760, 1.4320],
        [1.5035, 1.5035],
    ])
    assert np.allclose(A_21, expected_A_21, atol=1e-3), f"Bai 21 A mismatch:\n{A_21}"
    assert np.allclose(Z_21, expected_Z_21, atol=1e-3), f"Bai 21 Z mismatch:\n{Z_21}"

    return {"S_21": S_21, "A_21": A_21, "Z_21": Z_21, "s1": s1, "a1": a1, "c1": c1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NumPy Scaled Dot-Product Attention smoke tests.")
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Optional CSV path to export the Bài 21 NumPy attention verification table.",
    )
    args = parser.parse_args()

    out = _run_smoke_tests()
    print("[PASS] (a) Normalization: weights >= 0 and sum(axis=-1) == 1.0")
    print("[PASS] (b) Numerical stability: softmax(1e4 + [0,1,2]) finite & shift-invariant")
    print("[PASS] (c) Masking: masked keys = 0.0, all-masked rows finite (0.0, no NaN)")
    print("[PASS] (d) Temperature: T=0.5 < T=1.0 < T=2.0 entropy & calculations.md verified")
    print("[PASS] (e) 2D & 3D batch consistency + Bai 21 self_attention_numpy verified:")
    print("       A_21 =\n", np.round(out["A_21"], 4))
    print("       Z_21 =\n", np.round(out["Z_21"], 4))

    if args.export is not None:
        import pandas as pd

        tokens = ["I", "like", "cats"]
        rows = []
        for i, tok in enumerate(tokens):
            rows.append({
                "Token": tok,
                "Scaled_Scores": np.round(out["S_21"][i], 4).tolist(),
                "Attention_Weights": np.round(out["A_21"][i], 4).tolist(),
                "Context_Z": np.round(out["Z_21"][i], 4).tolist(),
            })
        args.export.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.export, index=False, encoding="utf-8-sig")
        print(f"[EXPORT] Saved Bai 21 verification table to {args.export}")


if __name__ == "__main__":
    main()
