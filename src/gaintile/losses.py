import torch


def charbonnier(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-3,
                mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean over all values, or over those where `mask` (broadcast to the shape) is True."""
    error = torch.sqrt((prediction - target) ** 2 + eps * eps)
    if mask is None:
        return error.mean()
    mask = mask.expand_as(error)
    return (error * mask).sum() / mask.sum()


def fft_l1(prediction: torch.Tensor, target: torch.Tensor,
           mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean absolute difference of the real and imaginary parts of the 2D spectra.

    Computed in float32, unnormalised. The error is zeroed where `mask` is False before the
    transform, so those pixels add nothing.
    """
    error = prediction.float() - target.float()  # the transform is linear
    if mask is not None:
        error = error * mask
    return torch.view_as_real(torch.fft.rfft2(error)).abs().mean()
