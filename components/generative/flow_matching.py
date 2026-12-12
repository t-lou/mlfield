"""Conditional flow matching on straight paths (rectified flow).

Data ``x1`` and Gaussian noise ``x0`` are joined by ``x_t = (1 - t) * x0 + t * x1``; a network learns the velocity
``x1 - x0``. Sampling integrates that velocity from t=0 (noise) to t=1 (data). Conditioning is up to the caller,
who closes over it in ``velocity_fn``.
"""

from collections.abc import Callable

import torch


def sample_times(n: int, device: torch.device, mode: str = "logit_normal", generator=None) -> torch.Tensor:
    """(n,) training times in (0, 1). ``logit_normal`` puts more weight on the middle of the path."""
    if mode == "uniform":
        return torch.rand(n, device=device, generator=generator)
    if mode == "logit_normal":
        return torch.sigmoid(torch.randn(n, device=device, generator=generator))
    raise ValueError(f"Unknown time sampling: {mode}")


def interpolate(x1: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (x_t, target velocity)."""
    t_ = t.view(-1, *([1] * (x1.ndim - 1)))
    return (1 - t_) * noise + t_ * x1, x1 - noise


@torch.no_grad()
def integrate(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    noise: torch.Tensor,
    steps: int,
    solver: str = "heun",
) -> torch.Tensor:
    """Solve dx/dt = velocity_fn(x, t) from noise to data. ``heun`` costs about two evaluations per step."""
    if solver not in {"euler", "heun"}:
        raise ValueError(f"Unknown solver: {solver}")
    x = noise
    times = torch.linspace(0, 1, steps + 1, device=noise.device)
    for i in range(steps):
        t, t_next = times[i].expand(len(x)), times[i + 1].expand(len(x))
        dt = times[i + 1] - times[i]
        v = velocity_fn(x, t).float()
        x_next = x + dt * v
        if solver == "heun" and i < steps - 1:
            x_next = x + dt * 0.5 * (v + velocity_fn(x_next, t_next).float())
        x = x_next
    return x
