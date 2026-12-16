"""Federated Averaging (FedAvg), Dirichlet non-IID partitioning, and Pairwise Additive Secure Aggregation."""

from __future__ import annotations

import time
import numpy as np
import torch


def partition_dirichlet(
    labels: np.ndarray,
    num_clients: int,
    alpha: float = 1.0,
    num_classes: int = 3,
    seed: int = 42,
) -> list[np.ndarray]:
    """Partition dataset indices across federated clients using a Dirichlet distribution."""
    rng = np.random.default_rng(seed)
    client_indices: list[list[np.ndarray]] = [[] for _ in range(num_clients)]

    for cls_id in range(num_classes):
        idx_k = np.where(labels == cls_id)[0]
        rng.shuffle(idx_k)
        props = rng.dirichlet(np.repeat(alpha, num_clients))
        splits = (np.cumsum(props)[:-1] * len(idx_k)).astype(int)
        for c_id, part in enumerate(np.split(idx_k, splits)):
            client_indices[c_id].append(part)

    out: list[np.ndarray] = []
    for c_id in range(num_clients):
        merged = np.concatenate(client_indices[c_id])
        rng.shuffle(merged)
        out.append(merged)
    return out


def fedavg_with_optional_sa(
    global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[int],
    use_secure_agg: bool = False,
    round_seed: int = 0,
) -> tuple[dict[str, torch.Tensor], float]:
    """Weighted FedAvg with optional pairwise additive zero-sum masking (Secure Aggregation).

    When ``use_secure_agg=True``, for every client pair (i < j), a zero-sum pseudorandom
    mask R_{i,j} is added to client i's weighted update and subtracted from client j's
    weighted update. The server only sees masked updates whose masks cancel algebraically
    to zero upon summation.
    """
    t_sa0 = time.time()
    total_w = float(sum(client_weights))
    num_clients = len(client_states)

    weighted_updates: list[dict[str, torch.Tensor]] = []
    for st, w in zip(client_states, client_weights):
        scale = w / total_w
        upd: dict[str, torch.Tensor] = {}
        for k, v in st.items():
            if v.is_floating_point():
                upd[k] = (v.float() - global_state[k].float()) * scale
        weighted_updates.append(upd)

    if use_secure_agg:
        for i in range(num_clients):
            for j in range(i + 1, num_clients):
                gen = torch.Generator()
                gen.manual_seed(100000 * round_seed + 100 * i + j)
                for k in weighted_updates[0].keys():
                    mask_t = torch.empty_like(weighted_updates[i][k]).normal_(
                        mean=0.0, std=0.05, generator=gen
                    )
                    weighted_updates[i][k].add_(mask_t)
                    weighted_updates[j][k].sub_(mask_t)

    new_state: dict[str, torch.Tensor] = {}
    for k, v0 in global_state.items():
        if v0.is_floating_point():
            agg_delta = torch.zeros_like(v0, dtype=torch.float32)
            for upd in weighted_updates:
                agg_delta.add_(upd[k])
            new_state[k] = (v0.float() + agg_delta).to(dtype=v0.dtype)
        else:
            new_state[k] = v0.clone()

    sa_sec = round(time.time() - t_sa0, 3)
    return new_state, sa_sec
