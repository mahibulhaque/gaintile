"""Where pixels live: coarse-map sampling, tiling, gather, taper and write-back.

Tiles are the cells of a `TILE` grid over the output, numbered row-major. Where the image
size is not a multiple of `TILE`, the last row or column is partly padding.
"""

import math

import torch
import torch.nn.functional as F

POOL = 8  # the base sees the image average-pooled by this factor
TILE = 128  # core size


def pool_coarse(x: torch.Tensor) -> torch.Tensor:
    """The whole-image thumbnail the base reads: (B, C, H, W) average-pooled by `POOL`."""
    if x.shape[-2] % POOL or x.shape[-1] % POOL:
        raise ValueError(f"Image size {tuple(x.shape[-2:])} is not divisible by {POOL}")
    return F.avg_pool2d(x, POOL)


def _axis(positions: torch.Tensor, size: int):
    """Neighbouring coarse indices and weight for full-resolution pixel positions."""
    q = ((positions.float() + 0.5) / POOL - 0.5).clamp(0, size - 1)
    low = q.floor().long()
    return low, (low + 1).clamp(max=size - 1), q - low


def sample_coarse(maps: torch.Tensor, top: torch.Tensor, left: torch.Tensor,
                  height: int, width: int) -> torch.Tensor:
    """Bilinearly read coarse maps over full-resolution windows.

    maps: (M, C, hc, wc). top, left: (M,) full-image coordinates of each window, or
    (M, height) and (M, width) positions of every row and column, for windows that are
    not contiguous (reflected halos, see `crop_positions`).
    Returns (M, C, height, width). The full image is just the window at (0, 0), so a
    crop always equals the same region of the full-image result.
    """
    m, c, hc, wc = maps.shape
    ys = top[:, None] + torch.arange(height, device=maps.device) if top.dim() == 1 else top
    xs = left[:, None] + torch.arange(width, device=maps.device) if left.dim() == 1 else left
    y0, y1, fy = _axis(ys, hc)
    x0, x1, fx = _axis(xs, wc)

    def rows(index):
        return maps.gather(2, index[:, None, :, None].expand(m, c, height, wc))

    strip = torch.lerp(rows(y0), rows(y1), fy[:, None, :, None].to(maps.dtype))

    def cols(index):
        return strip.gather(3, index[:, None, None, :].expand(m, c, height, width))

    return torch.lerp(cols(x0), cols(x1), fx[:, None, None, :].to(maps.dtype))


def tile_grid(height: int, width: int) -> tuple[int, int]:
    """Rows and columns of tiles covering an image. 2160 x 3840 gives (17, 30)."""
    return math.ceil(height / TILE), math.ceil(width / TILE)


def _reflect(positions: torch.Tensor, size: int) -> torch.Tensor:
    """Mirror out-of-range positions back into [0, size), without repeating the edge pixel.

    Same as reflect padding, but also valid when the padding is wider than the image.
    """
    period = 2 * (size - 1)
    folded = positions % period
    return torch.where(folded < size, folded, period - folded)


def crop_positions(tiles: torch.Tensor, height: int, width: int,
                   halo: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The image rows and columns each crop (core plus halo) reads, reflected past the image.

    Returns (ys, xs), both (K, TILE + 2 * halo).
    """
    cols = tile_grid(height, width)[1]
    offsets = torch.arange(-halo, TILE + halo, device=tiles.device)
    return (_reflect((tiles // cols)[:, None] * TILE + offsets, height),
            _reflect((tiles % cols)[:, None] * TILE + offsets, width))


def gather(image: torch.Tensor, tiles: torch.Tensor, halo: int) -> torch.Tensor:
    """Cut the crops (core plus halo) of the given tiles out of a (C, H, W) image.

    Returns (K, C, TILE + 2 * halo, TILE + 2 * halo), reflect-padded past the image.
    """
    ys, xs = crop_positions(tiles, *image.shape[-2:], halo)
    return image[:, ys[:, :, None], xs[:, None, :]].movedim(1, 0)


def valid_mask(height: int, width: int, tiles: torch.Tensor) -> torch.Tensor:
    """(K, 1, TILE, TILE), True where a core pixel is inside the image and not padding."""
    cols = tile_grid(height, width)[1]
    offsets = torch.arange(TILE, device=tiles.device)
    in_rows = (tiles // cols)[:, None] * TILE + offsets < height
    in_cols = (tiles % cols)[:, None] * TILE + offsets < width
    return (in_rows[:, :, None] & in_cols[:, None, :])[:, None]


def taper_weights(height: int, width: int, tiles: torch.Tensor, taper: int) -> torch.Tensor:
    """(K, 1, TILE, TILE) residual weights: a raised-cosine ramp on every internal tile edge.

    Image borders are not tapered. `taper` is the ramp length in pixels; 0 means none.
    """
    rows, cols = tile_grid(height, width)
    distance = torch.arange(TILE, device=tiles.device).float()
    rise = torch.ones_like(distance)
    rise[:taper] = 0.5 * (1 - torch.cos(math.pi * (distance[:taper] + 0.5) / max(taper, 1)))

    def along(index, count):
        low = torch.where(index[:, None] > 0, rise, 1.0)
        high = torch.where(index[:, None] < count - 1, rise.flip(0), 1.0)
        return low * high

    return (along(tiles // cols, rows)[:, :, None] * along(tiles % cols, cols)[:, None, :])[:, None]


def write_back(residuals: torch.Tensor, tiles: torch.Tensor,
               height: int, width: int) -> torch.Tensor:
    """Place (K, C, TILE, TILE) core residuals by tile index on a (C, H, W) canvas of zeros.

    Padding falls outside the canvas and is dropped.
    """
    rows, cols = tile_grid(height, width)
    canvas = residuals.new_zeros(rows, cols, residuals.shape[1], TILE, TILE)
    canvas[tiles // cols, tiles % cols] = residuals
    return canvas.permute(2, 0, 3, 1, 4).reshape(residuals.shape[1], rows * TILE, cols * TILE)[
        :, :height, :width]
