from __future__ import annotations

import torch
import torch.nn as nn
from safetensors import safe_open
from pathlib import Path


def compute_orthogonal_projection(old_weight: torch.Tensor, threshold: float = 1e-5) -> torch.Tensor | None:
    """
    Computes the orthogonal projection matrix P = I - V V^T using SVD.
    Projecting a gradient G via (G @ P) guarantees that (G @ P) @ old_weight.T = 0.
    """
    with torch.no_grad():
        # Ensure 2D tensor for linear algebra
        if old_weight.ndim > 2:
            old_weight = old_weight.view(old_weight.size(0), -1)

        # Compute SVD. Vh is V^T in the equation W = U S V^T
        U, S, Vh = torch.linalg.svd(old_weight.float(), full_matrices=False)

        # Filter out noise to find the true active subspace
        active_indices = S > threshold
        if not active_indices.any():
            return None  # No meaningful subspace to project away from

        # Extract the active basis vectors
        Vh_active = Vh[active_indices]

        # Construct projection matrix: P = I - V^T V
        # Using double precision for the identity generation to ensure exact numerical stability
        in_features = Vh_active.size(1)
        I = torch.eye(in_features, device=old_weight.device, dtype=Vh_active.dtype)
        
        P = I - torch.matmul(Vh_active.transpose(0, 1), Vh_active)
        return P.to(old_weight.dtype) # Cast back to original dtype (e.g., bfloat16)


def create_gradient_hook(P_matrix: torch.Tensor):
    """Factory function to bind the projection matrix to the backward hook."""
    def hook_fn(grad: torch.Tensor) -> torch.Tensor:
        # G_proj = G @ P
        return torch.matmul(grad, P_matrix)
    return hook_fn


def apply_olora_gradient_projections(new_model: nn.Module, prev_adapter_path: str, threshold: float = 1e-5) -> int:
    """
    Loads the previous adapter weights from disk, computes their projection matrices,
    and registers backward hooks on the matching active LoRA parameters in the new model.
    """
    adapter_file = Path(prev_adapter_path) / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"Could not find previous adapter safetensors at {adapter_file}")

    hooks_applied = 0

    # Open the old adapter weights without loading the entire model into memory
    with safe_open(adapter_file, framework="pt", device="cpu") as f:
        old_keys = f.keys()

        # Iterate through the trainable parameters of the active (new) model
        for name, param in new_model.named_parameters():
            if not param.requires_grad:
                continue

            # In PEFT, the adapter weights usually end with 'lora_A.weight' or 'lora_B.weight'
            # We must find the exact corresponding key in the old adapter file
            clean_key = name.replace("base_model.model.", "")
            
            if clean_key in old_keys:
                old_weight = f.get_tensor(clean_key).to(param.device)
                
                # Compute the projection matrix
                P_matrix = compute_orthogonal_projection(old_weight, threshold=threshold)
                
                if P_matrix is not None:
                    # Register the backward hook to intercept gradients
                    param.register_hook(create_gradient_hook(P_matrix))
                    hooks_applied += 1

    return hooks_applied