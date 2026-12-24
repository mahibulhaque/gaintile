import torch


def charbonnier(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-3,
                mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over all values, or over those where `mask` (broadcast to the shape) is True."""
    error = torch.sqrt((prediction - target) ** 2 + eps * eps)
    if mask is None:
        return error.mean()
    mask = mask.expand_as(error)
    return (error * mask).sum() / mask.sum()
