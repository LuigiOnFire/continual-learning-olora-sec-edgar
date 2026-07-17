import sys
from pathlib import Path
import torch
import pytest

# Add project root to sys path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.o_lora_wrapper import compute_orthogonal_projection

@pytest.fixture
def random_w_old():
    """Provides a deterministically random, realistically scaled weight matrix."""
    torch.manual_seed(42)
    # Scaled to 0.05 to reflect realistic neural network variance (1 / sqrt(fan_in))
    return torch.randn(16, 256, dtype=torch.float32) * 0.05


def test_olora_symmetry(random_w_old):
    """LAW 1: The projection matrix must be symmetric (P^T = P)."""
    P = compute_orthogonal_projection(random_w_old, threshold=1e-5)
    assert P is not None
    assert torch.allclose(P, P.transpose(0, 1), atol=1e-6), "FAILED: Projection matrix is not symmetric."


def test_olora_idempotency(random_w_old):
    """LAW 2: The projection matrix must be idempotent (P^2 = P)."""
    P = compute_orthogonal_projection(random_w_old, threshold=1e-5)
    assert torch.allclose(P, torch.matmul(P, P), atol=1e-5), "FAILED: Projection matrix is not idempotent."


def test_olora_annihilation(random_w_old):
    """LAW 3: The projection must completely annihilate old weights (P * W_old^T = 0)."""
    P = compute_orthogonal_projection(random_w_old, threshold=1e-5)
    erased_weights = torch.matmul(random_w_old, P)
    assert torch.allclose(erased_weights, torch.zeros_like(random_w_old), atol=1e-5), "FAILED: Does not annihilate old weights."


def test_olora_orthogonal_gradients(random_w_old):
    """LAW 4: Projected gradients must be orthogonal to old weights (G_proj * W_old^T = 0)."""
    P = compute_orthogonal_projection(random_w_old, threshold=1e-5)
    G_new = torch.randn(16, 256, dtype=torch.float32) * 0.01
    
    G_proj = torch.matmul(G_new, P)
    orthogonality_check = torch.matmul(G_proj, random_w_old.transpose(0, 1))
    
    assert torch.allclose(orthogonality_check, torch.zeros_like(orthogonality_check), atol=1e-5), "FAILED: Gradients not orthogonal."


def test_olora_known_projection():
    """Small analytical example where the correct answer is known exactly."""
    W_old = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    P = compute_orthogonal_projection(W_old, threshold=1e-5)

    expected = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=torch.float32)

    assert torch.allclose(P, expected, atol=1e-6), "Projection matrix does not match the analytical solution."


def test_olora_preserves_nullspace(random_w_old):
    """Any vector already orthogonal to W_old should remain unchanged after projection."""
    W_old = random_w_old
    P = compute_orthogonal_projection(W_old, threshold=1e-5)

    # Full SVD so that Vh contains a complete basis of R^256
    _, S, Vh = torch.linalg.svd(W_old, full_matrices=True)
    rank = int((S > 1e-5).sum().item())
    null_basis = Vh[rank:]

    assert null_basis.shape[0] > 0, "Random test matrix unexpectedly has no null space."

    # Test a few basis vectors
    for x in null_basis[:5]:
        projected = torch.matmul(P, x)
        assert torch.allclose(projected, x, atol=1e-5), "Projection altered a vector already in the null space."


def test_olora_expected_rank(random_w_old):
    """The projector should have rank = total_dims - rank(W_old)."""
    W_old = random_w_old
    P = compute_orthogonal_projection(W_old, threshold=1e-5)

    # Use standard PyTorch rank calculation instead of custom eigenvalue logic
    actual_projector_rank = torch.linalg.matrix_rank(P, atol=1e-5).item()
    w_old_rank = torch.linalg.matrix_rank(W_old, atol=1e-5).item()
    
    expected_rank = W_old.shape[1] - w_old_rank

    assert actual_projector_rank == expected_rank, f"Expected projector rank {expected_rank}, got {actual_projector_rank}."


def main():
    """Main entry point to execute the test suite directly."""
    sys.exit(pytest.main(["-v", __file__]))


if __name__ == "__main__":
    main()