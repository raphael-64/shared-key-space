import torch

from shared_key_space import procrustes


def _orthogonal(d, seed):
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(seed)))
    return q


def test_recovers_rotation_scale_and_shift():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(500, 16, generator=g)
    R = _orthogonal(16, 1)
    Y = 3.0 + 2.5 * (X - 1.0) @ R.T
    m = procrustes.fit(X, Y)
    assert abs(m.scale - 2.5) < 1e-3
    assert torch.allclose(m.R, R, atol=1e-3)
    assert torch.allclose(m(X), Y, atol=1e-2)
    assert torch.allclose(m.inverse(Y), X, atol=1e-2)


def test_different_widths_give_semi_orthogonal_map():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(400, 8, generator=g)
    Y = X @ _orthogonal(12, 2)[:, :8].T  # embed 8 dims isometrically into 12
    up, down = procrustes.fit(X, Y), procrustes.fit(Y, X)
    assert up.R.shape == (12, 8) and down.R.shape == (8, 12)
    assert torch.allclose(up.R.T @ up.R, torch.eye(8), atol=1e-4)
    assert torch.allclose(down.R @ down.R.T, torch.eye(8), atol=1e-4)
    assert torch.allclose(up(X), Y, atol=1e-3)
    assert torch.allclose(down(Y), X, atol=1e-3)


def test_hub_route_matches_direct_when_spaces_are_rotations_of_each_other():
    g = torch.Generator().manual_seed(0)
    hub = torch.randn(300, 10, generator=g)
    A = 2.0 * hub @ _orthogonal(10, 3).T + 0.5
    B = 0.7 * hub @ _orthogonal(10, 4).T - 1.0
    routed = procrustes.route(A, procrustes.fit(A, hub), procrustes.fit(B, hub))
    assert torch.allclose(routed, B, atol=1e-2)
    assert torch.allclose(routed, procrustes.fit(A, B)(A), atol=1e-2)


def test_random_control_keeps_shape_and_is_orthogonal():
    g = torch.Generator().manual_seed(0)
    m = procrustes.fit(torch.randn(100, 8, generator=g), torch.randn(100, 12, generator=g))
    r = procrustes.random_like(m, seed=1)
    assert r.R.shape == m.R.shape and r.scale == m.scale
    assert torch.allclose(r.R.T @ r.R, torch.eye(8), atol=1e-4)
