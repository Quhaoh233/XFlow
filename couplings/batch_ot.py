"""
Mini-batch OT couplings (Exact / Sinkhorn / Soft-OT) in one module.

All three couplings share the same skeleton:
1) Sample x0 from a simple prior (default: standard Gaussian).
2) Build a batch-wise cost matrix between x0 and x1.
3) Solve for a transport plan:
   - exact (hard one-to-one): SciPy ``linear_sum_assignment`` on the cost matrix
   - Sinkhorn (entropic): POT ``ot.bregman.sinkhorn_log``
   - Soft-OT (entropic, practical): POT ``ot.bregman.sinkhorn_log`` with reg = 1/step_size
4) Construct the paired output (x0, x1'):
   - exact: x1' is a permutation of the original batch
   - soft: x1' is a barycentric projection target
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from utils.registry import COUPLING_REGISTRY


def _require_ot():
    try:
        import ot
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "batch_sinkhorn and batch_soft_ot require POT (Python Optimal Transport). "
            "Install with: pip install pot"
        ) from e
    return ot


class BaseBatchOTCoupling:
    def __init__(self, prior: str = "gaussian", cost: str = "sqeuclidean") -> None:
        if prior not in {"gaussian"}:
            raise ValueError(f"unsupported prior: {prior}")
        if cost not in {"sqeuclidean"}:
            raise ValueError(f"unsupported cost: {cost}")
        self.prior = prior
        self.cost = cost

    # -------------------- validation (self-contained) --------------------
    def validate_input(self, x1: torch.Tensor) -> None:
        if not isinstance(x1, torch.Tensor):
            raise TypeError(f"x1 must be a torch.Tensor, got {type(x1)}")
        if x1.ndim < 2:
            raise ValueError(f"x1 should have shape [B, ...], but got shape {tuple(x1.shape)}")

    def validate_output(self, out: dict[str, Any], x1: torch.Tensor) -> None:
        if not isinstance(out, dict):
            raise TypeError(f"coupling output must be a dict, got {type(out)}")
        if "x0" not in out or "x1" not in out:
            raise KeyError("coupling output must contain keys 'x0' and 'x1'")

        x0_out = out["x0"]
        x1_out = out["x1"]
        if not isinstance(x0_out, torch.Tensor):
            raise TypeError(f"out['x0'] must be torch.Tensor, got {type(x0_out)}")
        if not isinstance(x1_out, torch.Tensor):
            raise TypeError(f"out['x1'] must be torch.Tensor, got {type(x1_out)}")

        if x0_out.shape != x1.shape:
            raise ValueError(f"out['x0'] shape {tuple(x0_out.shape)} != input x1 shape {tuple(x1.shape)}")
        if x1_out.shape != x1.shape:
            raise ValueError(f"out['x1'] shape {tuple(x1_out.shape)} != input x1 shape {tuple(x1.shape)}")
        if x0_out.device != x1.device:
            raise ValueError(f"out['x0'] device {x0_out.device} != input x1 device {x1.device}")
        if x1_out.device != x1.device:
            raise ValueError(f"out['x1'] device {x1_out.device} != input x1 device {x1.device}")

    # -------------------- shared utilities --------------------
    def _sample_prior(self, ref: torch.Tensor) -> torch.Tensor:
        if self.prior == "gaussian":
            return torch.randn_like(ref)
        raise ValueError(f"unsupported prior: {self.prior}")

    @staticmethod
    def _flatten(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)

    def _build_cost_matrix(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        x0_flat = self._flatten(x0)
        x1_flat = self._flatten(x1)
        if self.cost == "sqeuclidean":
            return torch.cdist(x0_flat, x1_flat, p=2).pow(2)
        raise ValueError(f"unsupported cost: {self.cost}")

    @staticmethod
    def _barycentric_projection(gamma: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        x1_flat = x1.reshape(x1.shape[0], -1)
        row_mass = gamma.sum(dim=1, keepdim=True).clamp_min(1e-12)
        weights = gamma / row_mass
        x1_soft_flat = weights @ x1_flat
        return x1_soft_flat.reshape_as(x1)

    @staticmethod
    def _uniform_marginals(n: int) -> np.ndarray:
        return np.full(n, 1.0 / n, dtype=np.float64)

    @staticmethod
    def _cost_numpy(cost_matrix: torch.Tensor) -> np.ndarray:
        return cost_matrix.detach().float().cpu().numpy()

    @staticmethod
    def _gamma_torch(gamma: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(gamma, device=ref.device, dtype=ref.dtype)

    def _solve_sinkhorn_log(
        self,
        cost_matrix: torch.Tensor,
        reg: float,
        max_iter: int,
        tol: float,
    ) -> torch.Tensor:
        """Entropic OT plan via POT log-domain Sinkhorn (uniform batch marginals)."""
        ot = _require_ot()
        n = cost_matrix.shape[0]
        a = self._uniform_marginals(n)
        b = self._uniform_marginals(n)
        m = self._cost_numpy(cost_matrix)
        gamma = ot.bregman.sinkhorn_log(a, b, m, reg, numItermax=max_iter, stopThr=tol)
        return self._gamma_torch(gamma, cost_matrix)


@COUPLING_REGISTRY.register("batch_exact_ot")
class BatchExactOTCoupling(BaseBatchOTCoupling):
    """
    Within a batch, find a one-to-one matching from x₀ to x₁ with minimum total cost.

    Output x1 is only a permutation of the original batch. The assignment is solved by SciPy
    ``scipy.optimize.linear_sum_assignment`` (requires scipy).
    """

    def __init__(self, prior: str = "gaussian", cost: str = "sqeuclidean") -> None:
        super().__init__(prior=prior, cost=cost)
        try:
            from scipy.optimize import linear_sum_assignment as lsa
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "batch_exact_ot requires SciPy (scipy.optimize.linear_sum_assignment). "
                "Install with: pip install scipy"
            ) from e
        self._linear_sum_assignment = lsa

    def _assignment_col_indices(self, cost_matrix: torch.Tensor) -> torch.Tensor:
        """For each row i, return column j in an optimal assignment (min total cost)."""
        if cost_matrix.ndim != 2 or cost_matrix.shape[0] != cost_matrix.shape[1]:
            raise ValueError(f"cost_matrix must be square, got shape {tuple(cost_matrix.shape)}")
        n = cost_matrix.shape[0]
        device = cost_matrix.device
        c = self._cost_numpy(cost_matrix)
        r, c_ass = self._linear_sum_assignment(c)
        rr = torch.as_tensor(r, dtype=torch.long, device=device)
        cc = torch.as_tensor(c_ass, dtype=torch.long, device=device)
        col_for_row = torch.empty(n, dtype=torch.long, device=device)
        col_for_row[rr] = cc
        return col_for_row

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        self.validate_input(x1)

        x0_raw = self._sample_prior(x1)
        cost_matrix = self._build_cost_matrix(x0_raw, x1)
        col_ind = self._assignment_col_indices(cost_matrix)
        n = x1.shape[0]
        row_ind = torch.arange(n, device=x1.device, dtype=torch.long)

        # Permute x0 to match x1's original order so auxiliary batch fields
        # (such as class `label` for CFG conditioning) remain aligned with `x1`.
        row_for_col = torch.empty_like(row_ind)
        row_for_col[col_ind] = row_ind
        x0_matched = x0_raw.index_select(0, row_for_col)
        out = {"x0": x0_matched, "x1": x1}
        self.validate_output(out, x1)
        return out


@COUPLING_REGISTRY.register("batch_sinkhorn")
class BatchSinkhornCoupling(BaseBatchOTCoupling):
    """
    Entropic OT coupling via POT ``sinkhorn_log``, then barycentric projection.
    """

    def __init__(
        self,
        prior: str = "gaussian",
        cost: str = "sqeuclidean",
        epsilon: float = 0.1,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> None:
        super().__init__(prior=prior, cost=cost)
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be > 0, got {epsilon}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}")
        if tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol}")
        self.epsilon = float(epsilon)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        self.validate_input(x1)

        x0 = self._sample_prior(x1)
        cost_matrix = self._build_cost_matrix(x0, x1)
        gamma = self._solve_sinkhorn_log(
            cost_matrix, reg=self.epsilon, max_iter=self.max_iter, tol=self.tol
        )
        x1_soft = self._barycentric_projection(gamma, x1)

        out = {"x0": x0, "x1": x1_soft}
        self.validate_output(out, x1)
        return out


@COUPLING_REGISTRY.register("batch_soft_ot")
class BatchSoftOTCoupling(BaseBatchOTCoupling):
    """
    Entropic soft-OT via POT ``sinkhorn_log`` (reg = 1/step_size), then barycentric target.

    ``proj_iter`` is kept for config compatibility but unused (POT handles iteration).
    """

    def __init__(
        self,
        prior: str = "gaussian",
        cost: str = "sqeuclidean",
        step_size: float = 1.0,
        max_iter: int = 50,
        proj_iter: int = 50,
        tol: float = 1e-6,
    ) -> None:
        super().__init__(prior=prior, cost=cost)
        if step_size <= 0.0:
            raise ValueError(f"step_size must be > 0, got {step_size}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}")
        if proj_iter <= 0:
            raise ValueError(f"proj_iter must be > 0, got {proj_iter}")
        if tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol}")

        self.reg = 1.0 / float(step_size)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def sample(self, x1: torch.Tensor) -> dict[str, Any]:
        self.validate_input(x1)

        x0 = self._sample_prior(x1)
        cost_matrix = self._build_cost_matrix(x0, x1)
        gamma = self._solve_sinkhorn_log(
            cost_matrix, reg=self.reg, max_iter=self.max_iter, tol=self.tol
        )
        x1_soft = self._barycentric_projection(gamma, x1)

        out = {"x0": x0, "x1": x1_soft}
        self.validate_output(out, x1)
        return out
