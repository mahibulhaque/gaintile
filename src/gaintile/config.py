"""One YAML file per experiment, loaded into typed dataclasses. Unknown keys are errors."""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import get_type_hints

import yaml

SCORER_INPUTS = ("coarse", "coarse_stats")
REFINERS = ("probe", "paper")
LPIPS_NETS = ("alex", "vgg", "squeeze")


@dataclass
class DataConfig:
    root: str = "datasets/4K-Rain13K"
    train_input: str = "train/input"
    train_target: str = "train/target"
    test_input: str = "test/input"
    test_target: str = "test/target"
    splits: str = "splits/4krain13k.json"
    split_sizes: dict = field(default_factory=lambda: {"train": 10000, "scorer": 2000, "val": 500})
    crop: int = 128
    crops_per_image: int = 8
    images_per_gpu: int = 4
    workers: int = 2  # per GPU
    cache: str = ""  # crop cache folder that training reads; empty decodes the full images
    cache_crops: int = 8  # grid tiles stored per image when the cache is built
    cache_shards: int = 8
    leakage_threshold: float = 0.95  # targets this similar share a background

    def __post_init__(self):
        for name in ("cache_crops", "cache_shards"):
            if getattr(self, name) < 1:
                raise ValueError(f"data.{name} must be at least 1, got {getattr(self, name)}")
        if not 0 < self.leakage_threshold <= 1:
            raise ValueError(f"data.leakage_threshold must be in (0, 1], got {self.leakage_threshold}")


@dataclass
class TrainConfig:
    steps: int = 20000
    lr: float = 2e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.01
    charbonnier_eps: float = 1e-3
    fft_weight: float = 0.05  # FFT L1 next to Charbonnier, in refiner training
    seed: int = 0
    amp: bool = True
    log_every: int = 50
    val_every: int = 1000
    val_images: int = 50
    checkpoint_minutes: float = 20.0
    max_hours: float = 0.0  # 0 = no limit


@dataclass
class RefineConfig:
    taper: int = 8        # ramp in pixels on internal tile edges; the spec compares 0, 4 and 8
    chunk_size: int = 32  # crops per refiner call

    def __post_init__(self):
        self.taper, self.chunk_size = int(self.taper), int(self.chunk_size)
        if not 0 <= self.taper <= 64:
            raise ValueError(f"refine.taper must be between 0 and 64, got {self.taper}")
        if self.chunk_size < 1:
            raise ValueError(f"refine.chunk_size must be at least 1, got {self.chunk_size}")


@dataclass
class MetricsConfig:
    lpips_net: str = "alex"
    lpips_tile: int = 0  # 0: whole image; else tiles of at most this size, for every method

    def __post_init__(self):
        self.lpips_tile = int(self.lpips_tile)
        if self.lpips_net not in LPIPS_NETS:
            raise ValueError(f"metrics.lpips_net must be one of {LPIPS_NETS}, got {self.lpips_net!r}")
        if self.lpips_tile and self.lpips_tile < 128:
            raise ValueError(f"metrics.lpips_tile must be 0 or at least 128, got {self.lpips_tile}")


@dataclass
class Config:
    name: str = "base"
    out_dir: str = "runs/base"
    scorer_inputs: str = "coarse"  # or coarse_stats: adds full-resolution luminance statistics
    refiner: str = "probe"  # or paper: the 0.3M-parameter model
    base_checkpoint: str = ""  # the trained base, frozen while a refiner trains
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    def __post_init__(self):
        if self.scorer_inputs not in SCORER_INPUTS:
            raise ValueError(f"scorer_inputs must be one of {SCORER_INPUTS}, "
                             f"got {self.scorer_inputs!r}")
        if self.refiner not in REFINERS:
            raise ValueError(f"refiner must be one of {REFINERS}, got {self.refiner!r}")


def _build(cls, values: dict, where: str):
    hints = get_type_hints(cls)
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown config keys in {where}: {sorted(unknown)}")
    kwargs = {}
    for key, value in values.items():
        kind = hints[key]
        if is_dataclass(kind):
            value = _build(kind, value or {}, f"{where}.{key}")
        elif kind in (int, float):
            value = kind(value)  # PyYAML reads "2e-4" as a string
        kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str, overrides: list[str] | None = None) -> Config:
    """Load `path`, then apply overrides such as `train.steps=100`."""
    with open(path) as handle:
        values = yaml.safe_load(handle) or {}
    for item in overrides or []:
        dotted, _, raw = item.partition("=")
        *parents, leaf = dotted.split(".")
        node = values
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = yaml.safe_load(raw)
    return _build(Config, values, "config")


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)
