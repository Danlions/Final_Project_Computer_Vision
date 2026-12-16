"""Pipeline end-to-end: foto -> sudut -> perspektif -> enhancement."""
from dataclasses import dataclass, field, asdict
from time import perf_counter

import numpy as np

from .detect import find_document_corners
from .enhance import enhance
from .transform import four_point_transform


@dataclass
class ScanConfig:
    blur: str = "median"                 # gaussian | median | bilateral | none
    ksize: int = 5
    clahe: bool = False                  # CLAHE sebelum filtering (efeknya diuji di eksperimen lowlight)
    strategy: str = "both"               # canny | otsu | both
    threshold: str = "adaptive_gaussian"  # global | otsu | adaptive_mean | adaptive_gaussian | clahe | none
    C: int = 12
    max_dim: int = 800
    min_area_ratio: float = 0.15

    def as_dict(self):
        return asdict(self)


@dataclass
class ScanResult:
    corners: "np.ndarray | None"
    method: str
    warped: "np.ndarray | None"
    enhanced: "np.ndarray | None"
    runtime_ms: float
    debug: dict = field(default_factory=dict)

    @property
    def detected(self):
        return self.corners is not None


def scan_image(img, cfg=None):
    """Jalankan seluruh pipeline pada satu gambar BGR. runtime_ms tidak termasuk I/O file."""
    cfg = cfg or ScanConfig()
    t0 = perf_counter()
    det = find_document_corners(img, cfg.blur, cfg.ksize, cfg.clahe, cfg.strategy,
                                cfg.max_dim, cfg.min_area_ratio)
    warped = enhanced = None
    if det.corners is not None:
        warped, _ = four_point_transform(img, det.corners)
        enhanced = enhance(warped, cfg.threshold, C=cfg.C)
    runtime_ms = (perf_counter() - t0) * 1000.0
    return ScanResult(det.corners, det.method, warped, enhanced, runtime_ms, det.debug)
