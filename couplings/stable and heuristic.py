from __future__ import annotations
import torch
from utils.registry import COUPLING_REGISTRY


def pairwise_squared_l2(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    b = x0.shape[0]
    x0f = x0.reshape(b, -1)
    x1f = x1.reshape(b, -1)
    return torch.cdist(x0f, x1f, p=2).pow(2)


def gale_shapley_from_cost(cost: torch.Tensor) -> torch.Tensor:
    """
    Stable matching via the Gale–Shapley algorithm.

    Args:
        cost: ``[B, B]``; ``cost[i, j]`` is the cost between ``x0_i`` and ``x1_j``.

    Returns:
        match_for_x1: ``[B]``; ``match_for_x1[j] = i`` means ``x1_j`` is matched to ``x0_i``.
    """
    device = cost.device
    b = cost.shape[0]

    x0_pref = torch.argsort(cost, dim=1)      # each x0 prefers closer x1
    x1_pref = torch.argsort(cost, dim=0).t()  # each x1 prefers closer x0

    x1_rank = torch.empty((b, b), dtype=torch.long, device=device)
    for j in range(b):
        x1_rank[j, x1_pref[j]] = torch.arange(b, device=device)

    next_proposal = torch.zeros(b, dtype=torch.long, device=device)
    x1_partner = torch.full((b,), -1, dtype=torch.long, device=device)
    free_x0 = list(range(b))

    while free_x0:
        i = free_x0.pop(0)
        j = x0_pref[i, next_proposal[i]].item()
        next_proposal[i] += 1

        current = x1_partner[j].item()
        if current == -1:
            x1_partner[j] = i
        else:
            if x1_rank[j, i] < x1_rank[j, current]:
                x1_partner[j] = i
                free_x0.append(current)
            else:
                free_x0.append(i)

    return x1_partner


def heuristic_gale_shapley_from_cost(cost: torch.Tensor) -> torch.Tensor:
    """
    Gale–Shapley with an extra constraint that cost must not increase on acceptance.

    Args:
        cost: ``[B, B]``; ``cost[i, j]`` is the cost between ``x0_i`` and ``x1_j``.

    Returns:
        match_for_x1: ``[B]``; ``match_for_x1[j] = i``.
    """
    device = cost.device
    b = cost.shape[0]

    x0_pref = torch.argsort(cost, dim=1)
    x1_pref = torch.argsort(cost, dim=0).t()

    x1_rank = torch.empty((b, b), dtype=torch.long, device=device)
    for j in range(b):
        x1_rank[j, x1_pref[j]] = torch.arange(b, device=device)

    next_proposal = torch.zeros(b, dtype=torch.long, device=device)
    x1_partner = torch.full((b,), -1, dtype=torch.long, device=device)
    free_x0 = list(range(b))

    while free_x0:
        i = free_x0.pop(0)

        accepted = False
        while next_proposal[i] < b and not accepted:
            j = x0_pref[i, next_proposal[i]].item()
            next_proposal[i] += 1

            current = x1_partner[j].item()

            if current == -1:
                x1_partner[j] = i
                accepted = True
            else:
                rank_better = x1_rank[j, i] < x1_rank[j, current]
                cost_not_worse = cost[i, j] <= cost[current, j]

                if rank_better and cost_not_worse:
                    x1_partner[j] = i
                    free_x0.append(current)
                    accepted = True

        if not accepted and next_proposal[i] < b:
            free_x0.append(i)

    unmatched_x1 = (x1_partner == -1).nonzero(as_tuple=False).flatten()
    if len(unmatched_x1) > 0:
        matched_x0 = set(x1_partner[x1_partner >= 0].tolist())
        remaining_x0 = [i for i in range(b) if i not in matched_x0]
        for j, i in zip(unmatched_x1.tolist(), remaining_x0):
            x1_partner[j] = i

    return x1_partner


@COUPLING_REGISTRY.register("stable")
class StableCoupling:
    def __init__(self):
        pass

    @torch.no_grad()
    def sample(self, x1: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Stable permutation coupling:
        1) Sample a batch of candidate x0
        2) Run Gale–Shapley stable matching on the batch cost matrix
        3) Return x0 reordered to pair one-to-one with x1
        """
        x0_candidates = torch.randn_like(x1)
        cost = pairwise_squared_l2(x0_candidates, x1)   # [B, B]
        match_for_x1 = gale_shapley_from_cost(cost)     # [B]

        x0_matched = x0_candidates[match_for_x1]
        return {"x0": x0_matched, "x1": x1}


@COUPLING_REGISTRY.register("heuristic")
class HeuristicCoupling:
    def __init__(self):
        pass

    @torch.no_grad()
    def sample(self, x1: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Heuristic Gale–Shapley matching with non-increasing cost constraint.

        Args:
            x1: ``[B, ...]``; ``x1[i]`` is the i-th sample.

        Returns:
            ``x0``: matched x0, ``x1``: original x1.
        """
        x0_candidates = torch.randn_like(x1)
        cost = pairwise_squared_l2(x0_candidates, x1)   # [B, B]
        match_for_x1 = heuristic_gale_shapley_from_cost(cost)     # [B]

        x0_matched = x0_candidates[match_for_x1]
        return {"x0": x0_matched, "x1": x1}
