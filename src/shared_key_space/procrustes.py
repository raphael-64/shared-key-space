"""Closed-form maps between key spaces: orthogonal Procrustes plus one scale.

    y ≈ mu_out + scale * R (x - mu_in),   R = U Vᵀ from one SVD of the cross-covariance.

When the two spaces have different widths R is semi-orthogonal (orthonormal rows or columns).
The same class serves as a direct A→B map (E1) and as a model→hub map (E2 onwards), where a
message is routed with `route`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Map:
    R: torch.Tensor  # [d_out, d_in]
    scale: float
    mu_in: torch.Tensor  # [d_in]
    mu_out: torch.Tensor  # [d_out]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu_out + self.scale * (x - self.mu_in) @ self.R.T

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Transpose map back to the input space (exact inverse when d_in <= d_out)."""
        return self.mu_in + (y - self.mu_out) @ self.R / self.scale


def fit(X: torch.Tensor, Y: torch.Tensor, device: str | None = None) -> Map:
    """Least-squares fit of Y[i] ≈ map(X[i]) over paired rows. X: [n, d_in], Y: [n, d_out].

    Pass device="cuda" to do the SVD on the GPU (much faster for d in the thousands); the
    returned map is always on the CPU.
    """
    X, Y = X.float().to(device), Y.float().to(device)
    mu_in, mu_out = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu_in, Y - mu_out
    M = (Yc.T @ Xc).double()
    try:
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    except torch.linalg.LinAlgError:  # gesdd can fail on rank-deficient M (few anchors)
        import scipy.linalg

        U, S, Vh = (
            torch.from_numpy(a).to(device)
            for a in scipy.linalg.svd(M.cpu().numpy(), full_matrices=False, lapack_driver="gesvd")
        )
    scale = (S.sum() / Xc.double().pow(2).sum()).item()
    return Map((U @ Vh).float().cpu(), scale, mu_in.cpu(), mu_out.cpu())


def random_like(m: Map, seed: int = 0) -> Map:
    """Control: a random (semi-)orthogonal R with the fitted map's scale and means."""
    d_out, d_in = m.R.shape
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(max(d_out, d_in), max(d_out, d_in), generator=g))
    return Map(Q[:d_out, :d_in].contiguous(), m.scale, m.mu_in, m.mu_out)


def route(x: torch.Tensor, a_to_hub: Map, b_to_hub: Map) -> torch.Tensor:
    """Send A's key to B through the hub: A's map, then the transpose of B's map."""
    return b_to_hub.inverse(a_to_hub(x))
