"""Renyi Differential Privacy (RDP) accountant for subsampled Gaussian mechanism."""

from __future__ import annotations

import math


def compute_rdp_epsilon(
    q: float,
    sigma: float,
    steps: int,
    delta: float = 1e-5,
) -> float | None:
    """Compute (epsilon, delta)-DP guarantee via subsampled Gaussian RDP composition.

    Args:
        q: Subsampling rate per step (batch_size / client_dataset_size).
        sigma: Gaussian noise multiplier (0.0 disables DP and returns None).
        steps: Total number of DP optimizer steps.
        delta: Target failure probability (default: 1e-5).

    Returns:
        Tightest epsilon rounded to 2 decimal places, or None when sigma <= 0.
    """
    if sigma <= 0:
        return None

    best_eps = float("inf")
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 129))
    for alpha in orders:
        if q >= 1.0:
            rdp_step = alpha / (2.0 * (sigma ** 2))
        else:
            rdp_step = (
                (q ** 2) * alpha * (math.exp(1.0 / (sigma ** 2)) - 1.0)
                if sigma < 0.7
                else (2.0 * (q ** 2) * alpha / (sigma ** 2))
            )
            rdp_step = min(rdp_step, alpha / (2.0 * (sigma ** 2)))

        total_rdp = steps * rdp_step
        eps = total_rdp + math.log(1.0 / delta) / (alpha - 1.0)
        if eps < best_eps:
            best_eps = eps

    return round(float(best_eps), 2)
