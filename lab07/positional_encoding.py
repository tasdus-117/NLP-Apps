"""Sinusoidal positional encoding (Vaswani et al., 2017) cho LAB 07."""

import math

import torch
from torch import nn


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
    dtype: torch.dtype = torch.float32,
    device=None,
) -> torch.Tensor:
    """Tính ma trận sinusoidal positional encoding có shape (max_len, d_model).

    Công thức:
        PE(pos, 2i)     = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))
    """
    if max_len <= 0 or d_model <= 0:
        raise ValueError("max_len và d_model phải là số nguyên dương")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype phải là torch.float32 hoặc torch.float64")

    positions = torch.arange(max_len, dtype=dtype, device=device).unsqueeze(1)
    even_dims = torch.arange(0, d_model, 2, dtype=dtype, device=device)
    angles = positions / (10000.0 ** (even_dims / d_model))

    pe = torch.zeros(max_len, d_model, dtype=dtype, device=device)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles[:, : d_model // 2])
    return pe


class SinusoidalPositionalEncoding(nn.Module):
    """Module cộng sinusoidal positional encoding cố định theo độ dài chuỗi T."""

    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        dtype: torch.dtype = torch.float32,
        device=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        pe = sinusoidal_positional_encoding(
            max_len=max_len, d_model=d_model, dtype=dtype, device=device
        )
        # Shape (1, max_len, d_model) để broadcast theo batch và tương thích checkpoint.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Nhận tensor shape (B, T, d_model) và trả về x + pe[:, :T, :]."""
        if x.ndim != 3:
            raise ValueError("x phải có shape (B, T, d_model)")
        seq_len, dim = x.size(1), x.size(2)
        if dim != self.d_model:
            raise ValueError(
                f"Chiều cuối của x ({dim}) phải bằng d_model ({self.d_model})"
            )
        if seq_len > self.max_len:
            raise ValueError(
                f"Độ dài chuỗi T={seq_len} vượt quá max_len={self.max_len}"
            )
        pe_slice = self.pe[:, :seq_len, :]
        if pe_slice.dtype != x.dtype or pe_slice.device != x.device:
            pe_slice = pe_slice.to(dtype=x.dtype, device=x.device)
        return x + pe_slice


if __name__ == "__main__":
    # (a) Khớp 100% giá trị tính tay d_model=4, pos=0, 1, 2 trong calculations.md.
    pe_f64 = sinusoidal_positional_encoding(max_len=3, d_model=4, dtype=torch.float64)
    pe_f32 = sinusoidal_positional_encoding(max_len=3, d_model=4, dtype=torch.float32)

    expected_exact = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0],
            [math.sin(1.0), math.cos(1.0), math.sin(0.01), math.cos(0.01)],
            [math.sin(2.0), math.cos(2.0), math.sin(0.02), math.cos(0.02)],
        ],
        dtype=torch.float64,
    )
    expected_calc_md = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0],
            [0.841471, 0.540302, 0.010000, 0.999950],
            [0.909297, -0.416147, 0.019999, 0.999800],
        ],
        dtype=torch.float64,
    )

    assert torch.allclose(pe_f64, expected_exact, atol=1e-12, rtol=1e-12), (
        "PE float64 không khớp công thức giải tích"
    )
    assert torch.allclose(pe_f64, expected_calc_md, atol=1e-6, rtol=0.0), (
        "PE float64 không khớp giá trị tính tay trong calculations.md"
    )
    assert torch.allclose(pe_f32, expected_exact.to(torch.float32), atol=1e-6, rtol=1e-6), (
        "PE float32 không khớp công thức giải tích"
    )
    print("PASS (a): PE(d_model=4, pos=0,1,2) khớp 100% giá trị tính tay trong calculations.md.")
    print(pe_f64)

    # (b) Các vị trí khác nhau tạo vector khác nhau.
    pe_long = sinusoidal_positional_encoding(max_len=256, d_model=128, dtype=torch.float32)
    pairwise_dist = torch.cdist(pe_long, pe_long)
    eye_mask = torch.eye(256, dtype=torch.bool)
    min_distinct_dist = pairwise_dist.masked_fill(eye_mask, float("inf")).min().item()
    assert min_distinct_dist > 0.0, "Tồn tại hai vị trí khác nhau có vector PE trùng nhau"
    print(f"PASS (b): 256 vị trí khác nhau đều có vector riêng (min L2 dist = {min_distinct_dist:.6f}).")

    # (c) Không có NaN/Inf với cả float32 và float64.
    for dt in (torch.float32, torch.float64):
        pe_layer = SinusoidalPositionalEncoding(d_model=128, max_len=256, dtype=dt)
        assert pe_layer.pe.shape == (1, 256, 128)
        assert pe_layer.pe.dtype == dt
        assert torch.isfinite(pe_layer.pe).all(), f"PE buffer có NaN/Inf với {dt}"
    print("PASS (c): Không có NaN/Inf trên cả float32 và float64.")

    # (d) forward giữ nguyên shape (B, T, D) và bảo toàn gradient.
    for dt in (torch.float32, torch.float64):
        pe_layer = SinusoidalPositionalEncoding(d_model=128, max_len=256, dtype=dt)
        x = torch.randn(4, 37, 128, dtype=dt, requires_grad=True)
        out = pe_layer(x)
        assert out.shape == x.shape, "forward làm thay đổi shape"
        assert out.dtype == dt, "forward làm thay đổi dtype"
        assert torch.isfinite(out).all(), "Output forward có NaN/Inf"
        weights = torch.randn_like(out)
        loss = (out * weights).sum()
        loss.backward()
        assert x.grad is not None, "Thiếu gradient cho x"
        assert torch.isfinite(x.grad).all(), "Gradient có NaN/Inf"
        assert torch.allclose(x.grad, weights, atol=1e-6, rtol=1e-5), (
            "Gradient d(x + PE)/dx phải bằng 1"
        )
    print("PASS (d): forward giữ nguyên shape (B, T, D) và bảo toàn gradient chính xác.")
    print("Tất cả unit tests positional_encoding.py thành công.")
