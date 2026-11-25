"""functions expect batch 2D fields of shape (B, 1, H, W)."""

import torch


def l2_norm_sq(field, condition):
    return (condition * field.pow(2)).sum(dim=(1, 2, 3))


def relative_l2(pred, target, condition, tol=1e-8, reduce="mean"):
    """relative L2 error: ||sqrt(w) * (pred - target)||_2 / ||sqrt(w) * target||_2.

    Args:
        pred, target, condition: tensors of shape (B, 1, H, W)
        tol: for numerical stability in the denominator
        reduce: "mean" (scalar loss for backprop) or "none" (shape (B,) per sample)
    """
    diff_sq = l2_norm_sq(pred - target, condition)
    ref_sq = l2_norm_sq(target, condition)

    # pytorch unhappy without +1e-12
    rel = torch.sqrt(diff_sq + 1e-12) / (torch.sqrt(ref_sq + 1e-12) + tol)
    if reduce == "mean":
        return rel.mean()
    return rel


def relative_h1_semi(pred, target, mask, h, tol=1e-8, reduce="mean"):
    """gradient using central differences."""
    pred_dx = (pred[..., :, 2:] - pred[..., :, :-2]) / (2.0 * h)
    target_dx = (target[..., :, 2:] - target[..., :, :-2]) / (2.0 * h)
    pred_dy = (pred[..., 2:, :] - pred[..., :-2, :]) / (2.0 * h)
    target_dy = (target[..., 2:, :] - target[..., :-2, :]) / (2.0 * h)

    mask_x = mask[..., :, 2:] * mask[..., :, 1:-1] * mask[..., :, :-2]
    mask_y = mask[..., 2:, :] * mask[..., 1:-1, :] * mask[..., :-2, :]

    diff_sq = l2_norm_sq(pred_dx - target_dx, mask_x) + l2_norm_sq(
        pred_dy - target_dy, mask_y
    )
    ref_sq = l2_norm_sq(target_dx, mask_x) + l2_norm_sq(target_dy, mask_y)

    rel = torch.sqrt(diff_sq + 1e-12) / (torch.sqrt(ref_sq + 1e-12) + tol)
    if reduce == "mean":
        return rel.mean()
    return rel


def evaluate(pred, target, phi, h, epsilon, tol=1e-8):
    """returns dict of 1D tensors of shape (B,).

    rel_l2: interior relative L2 error
    rel_h1: interior relative gradient (H1 semi-norm) error
    bnd_l2: weighted relative L2 error along the diffuse interface
    """
    chi = (phi >= 0.5).float()

    bnd_w = phi * (1 - phi)
    # bnd_w = 6 / epsilon * phi * (1 - phi)
    # because |∇phi| = 6/epsilon * phi * (1-phi)
    # but cancels out with relative

    return {
        "rel_l2": relative_l2(pred, target, chi, tol=tol, reduce="none"),
        "rel_h1": relative_h1_semi(pred, target, chi, h, tol=tol, reduce="none"),
        "bnd_l2": relative_l2(pred, target, bnd_w, tol=tol, reduce="none"),
    }
