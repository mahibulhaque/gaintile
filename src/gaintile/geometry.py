"""Where pixels live. Tiling, gather, taper and write-back belong here (not built yet)."""

import torch

POOL = 8  # the base sees the image average-pooled by this factor


def _axis(positions: torch.Tensor, size: int):
    """Neighbouring coarse indices and weight for full-resolution pixel positions."""
    q = ((positions.float() + 0.5) / POOL - 0.5).clamp(0, size - 1)
    low = q.floor().long()
    return low, (low + 1).clamp(max=size - 1), q - low


def sample_coarse(maps: torch.Tensor, top: torch.Tensor, left: torch.Tensor,
                  height: int, width: int) -> torch.Tensor:
    """Bilinearly read coarse maps over full-resolution windows.

    maps: (M, C, hc, wc). top, left: (M,) full-image coordinates of each window.
    Returns (M, C, height, width). The full image is just the window at (0, 0), so a
    crop always equals the same region of the full-image result.
    """
    m, c, hc, wc = maps.shape
    ys = top[:, None] + torch.arange(height, device=maps.device)
    xs = left[:, None] + torch.arange(width, device=maps.device)
    y0, y1, fy = _axis(ys, hc)
    x0, x1, fx = _axis(xs, wc)

    def rows(index):
        return maps.gather(2, index[:, None, :, None].expand(m, c, height, wc))

    strip = torch.lerp(rows(y0), rows(y1), fy[:, None, :, None].to(maps.dtype))

    def cols(index):
        return strip.gather(3, index[:, None, None, :].expand(m, c, height, width))

    return torch.lerp(cols(x0), cols(x1), fx[:, None, None, :].to(maps.dtype))
