"""Custom Simple RNN Cell implementation and verification against PyTorch nn.RNNCell."""

import torch
import torch.nn as nn


class SimpleRNNCell(nn.Module):
    """Single-step Elman RNN cell implemented with explicit nn.Parameter tensors.

    Computes:
        h_t = tanh(x_t @ W_xh.T + h_{t-1} @ W_hh.T + b_h)
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_xh = nn.Parameter(torch.randn(hidden_size, input_size) * 0.1)
        self.W_hh = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        self.b_h = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor | None = None) -> torch.Tensor:
        """Compute one recurrent step.

        Args:
            x_t: Input tensor of shape (batch_size, input_size).
            h_prev: Previous hidden state of shape (batch_size, hidden_size).
                Defaults to zeros on the same device/dtype as x_t if None.

        Returns:
            Next hidden state h_t of shape (batch_size, hidden_size).
        """
        if h_prev is None:
            h_prev = torch.zeros(
                x_t.size(0), self.hidden_size, device=x_t.device, dtype=x_t.dtype
            )
        a_t = torch.matmul(x_t, self.W_xh.T) + torch.matmul(h_prev, self.W_hh.T) + self.b_h
        h_t = torch.tanh(a_t)
        return h_t


def _sync_weights(custom_cell: SimpleRNNCell, pytorch_cell: nn.RNNCell) -> None:
    """Copy parameters from custom SimpleRNNCell into PyTorch nn.RNNCell."""
    with torch.no_grad():
        pytorch_cell.weight_ih.copy_(custom_cell.W_xh)
        pytorch_cell.weight_hh.copy_(custom_cell.W_hh)
        pytorch_cell.bias_ih.copy_(custom_cell.b_h)
        pytorch_cell.bias_hh.zero_()


def verify_single_step() -> None:
    """Verify single-step forward pass against torch.nn.RNNCell."""
    torch.manual_seed(42)
    batch_size, input_size, hidden_size = 1, 3, 2

    x_t = torch.randn(batch_size, input_size)
    h_prev = torch.randn(batch_size, hidden_size)

    custom_cell = SimpleRNNCell(input_size, hidden_size)
    pytorch_cell = nn.RNNCell(input_size, hidden_size, nonlinearity="tanh")
    _sync_weights(custom_cell, pytorch_cell)

    h_custom = custom_cell(x_t, h_prev)
    h_pytorch = pytorch_cell(x_t, h_prev)

    mae = torch.mean(torch.abs(h_custom - h_pytorch)).item()
    max_diff = torch.max(torch.abs(h_custom - h_pytorch)).item()

    print("=== [TEST 1] SINGLE-STEP FORWARD (batch_size=1, input_size=3, hidden_size=2) ===")
    print("Custom SimpleRNNCell h_t:\n", h_custom.detach().numpy())
    print("PyTorch nn.RNNCell h_t:\n", h_pytorch.detach().numpy())
    print(f"MAE: {mae:.10f} | Max Abs Diff: {max_diff:.10f}")
    assert mae < 1e-6, f"Single-step MAE too large: {mae}"
    assert max_diff < 1e-6, f"Single-step max diff too large: {max_diff}"
    print("PASS: Single-step output matches torch.nn.RNNCell (MAE < 1e-6).\n")


def verify_multi_step_and_backward() -> None:
    """Verify multi-timestep unrolling (T=5, batch_size=4) and backward gradients."""
    torch.manual_seed(42)
    batch_size, seq_len, input_size, hidden_size = 4, 5, 6, 5

    x_seq_custom = torch.randn(batch_size, seq_len, input_size, requires_grad=True)
    h0_custom = torch.randn(batch_size, hidden_size, requires_grad=True)

    x_seq_pytorch = x_seq_custom.detach().clone().requires_grad_(True)
    h0_pytorch = h0_custom.detach().clone().requires_grad_(True)

    custom_cell = SimpleRNNCell(input_size, hidden_size)
    pytorch_cell = nn.RNNCell(input_size, hidden_size, nonlinearity="tanh")
    _sync_weights(custom_cell, pytorch_cell)

    h_c = h0_custom
    h_p = h0_pytorch
    step_maes = []
    for t in range(seq_len):
        h_c = custom_cell(x_seq_custom[:, t, :], h_c)
        h_p = pytorch_cell(x_seq_pytorch[:, t, :], h_p)
        step_mae = torch.mean(torch.abs(h_c - h_p)).item()
        step_maes.append(step_mae)
        assert step_mae < 1e-6, f"Timestep {t} MAE too large: {step_mae}"

    final_mae = torch.mean(torch.abs(h_c - h_p)).item()
    final_max_diff = torch.max(torch.abs(h_c - h_p)).item()

    # Backward pass check
    loss_custom = h_c.pow(2).mean()
    loss_pytorch = h_p.pow(2).mean()
    loss_custom.backward()
    loss_pytorch.backward()

    grad_checks = {
        "W_xh": (custom_cell.W_xh.grad, pytorch_cell.weight_ih.grad),
        "W_hh": (custom_cell.W_hh.grad, pytorch_cell.weight_hh.grad),
        "b_h": (custom_cell.b_h.grad, pytorch_cell.bias_ih.grad),
        "x_seq": (x_seq_custom.grad, x_seq_pytorch.grad),
        "h_0": (h0_custom.grad, h0_pytorch.grad),
    }

    print(
        f"=== [TEST 2] MULTI-STEP FORWARD & BACKWARD "
        f"(T={seq_len}, batch_size={batch_size}, input_size={input_size}, hidden_size={hidden_size}) ==="
    )
    print("Per-timestep MAE:", [f"{m:.2e}" for m in step_maes])
    print(f"Final h_T MAE: {final_mae:.10f} | Max Abs Diff: {final_max_diff:.10f}")

    for name, (g_custom, g_pytorch) in grad_checks.items():
        assert g_custom is not None, f"Gradient for {name} is None"
        assert torch.isfinite(g_custom).all(), f"Gradient for {name} contains NaN/Inf"
        grad_mae = torch.mean(torch.abs(g_custom - g_pytorch)).item()
        print(f"Grad check [{name:5s}]: shape={tuple(g_custom.shape)} | finite=True | MAE vs nn.RNNCell={grad_mae:.2e}")
        assert grad_mae < 1e-6, f"Gradient mismatch for {name}: MAE={grad_mae}"

    print("PASS: Multi-step forward and backward gradients match torch.nn.RNNCell (MAE < 1e-6).")


if __name__ == "__main__":
    verify_single_step()
    verify_multi_step_and_backward()
