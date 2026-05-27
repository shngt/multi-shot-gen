"""Model-agnostic interface for the baseline study.

Any video model (Wan2.2 now, LTX/others later) implements `VideoModel` so the
runner in run_matrix.py never needs to know model internals. The contract is
deliberately small: load once, then `generate(prompt, params, init_image) -> GenResult`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class GenParams:
    """Everything that influences a single generation. Recorded verbatim in meta.json."""
    size: str = "832*480"              # "W*H" key understood by the adapter
    frame_num: int = 49               # must be 4n+1 for Wan
    steps: int = 40
    guide_scale: Optional[float] = None   # None -> model/variant default; float applies to all experts
    shift: Optional[float] = None         # None -> model default
    solver: str = "unipc"
    seed: int = 42
    negative_prompt: Optional[str] = None  # None -> model default

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GenResult:
    mp4_path: str
    gen_seconds: float
    peak_vram_gb: float
    fps: int
    frames: int
    width: int
    height: int
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class VideoModel(ABC):
    """Abstract base every model adapter implements."""

    #: short stable id, e.g. "wan2.2"
    name: str = "abstract"
    #: specific checkpoint/variant, e.g. "t2v-A14B"
    variant: str = "unknown"

    @abstractmethod
    def load(self) -> None:
        """Load weights onto the device. Called once before any generate()."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        params: GenParams,
        init_image: Optional[str] = None,
        save_path: Optional[str] = None,
    ) -> GenResult:
        """Generate one clip, write it to save_path (mp4), return a GenResult."""

    @abstractmethod
    def supported_sizes(self) -> list[str]:
        """List of "W*H" size keys this variant accepts."""

    def code_version(self) -> str:
        """Git commit (or other id) of the model code, for reproducibility."""
        return "unknown"
