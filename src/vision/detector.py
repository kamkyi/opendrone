"""
src/vision/detector.py
----------------------
Object detection abstraction layer.

Provides a unified ``Detection`` result type and a ``BaseDetector`` interface
with two concrete implementations:

``YOLOv8Detector``
    Uses Ultralytics YOLOv8 (requires the ``ultralytics`` package and a
    downloaded ``.pt`` model file).  Suitable for production on edge hardware.

``PlaceholderDetector``
    Returns a single synthetic detection near the frame centre with small
    random jitter.  Requires no ML framework and is ideal for SITL testing,
    CI pipelines, and first-time setup.

Use the ``build_detector`` factory to get the right implementation
automatically — it falls back to ``PlaceholderDetector`` if the model or the
``ultralytics`` package is unavailable.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Detection result data class
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """A single object detection result from any backend."""

    class_id: int
    class_name: str
    confidence: float
    x1: int  # Top-left column (pixels)
    y1: int  # Top-left row    (pixels)
    x2: int  # Bottom-right column (pixels)
    y2: int  # Bottom-right row    (pixels)

    # Derived geometry — computed on access, no storage overhead.

    @property
    def center_x(self) -> int:
        """Horizontal centre of the bounding box in pixels."""
        return (self.x1 + self.x2) // 2

    @property
    def center_y(self) -> int:
        """Vertical centre of the bounding box in pixels."""
        return (self.y1 + self.y2) // 2

    @property
    def width(self) -> int:
        """Bounding-box width in pixels."""
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        """Bounding-box height in pixels."""
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        """Bounding-box area in pixels²."""
        return self.width * self.height


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseDetector(ABC):
    """Common interface for all detection backends."""

    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        target_class: Optional[str] = None,
    ) -> List[Detection]:
        """
        Run inference on *frame* and return a (possibly empty) list of
        ``Detection`` objects, optionally filtered to *target_class*.

        Parameters
        ----------
        frame        : BGR ``numpy.ndarray`` of shape ``(H, W, 3)``.
        target_class : If given, only detections for this class are returned.
        """
        ...


# ---------------------------------------------------------------------------
# YOLOv8 implementation
# ---------------------------------------------------------------------------


class YOLOv8Detector(BaseDetector):
    """
    Object detector backed by Ultralytics YOLOv8.

    Parameters
    ----------
    model_path : str
        Path to the ``.pt`` model weights file (e.g. ``"models/yolov8n.pt"``).
    confidence_threshold : float
        Minimum per-detection confidence to include in results (0–1).
    nms_threshold : float
        IoU threshold used in Non-Maximum Suppression (0–1).
    """

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.50,
        nms_threshold: float = 0.45,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "The 'ultralytics' package is required for YOLOv8Detector. "
                "Install it with: poetry install --extras ai"
            ) from exc

        self._model = YOLO(model_path)
        self._conf = confidence_threshold
        self._iou = nms_threshold
        logger.info("YOLOv8 model loaded: '%s'.", model_path)

    def detect(
        self,
        frame: np.ndarray,
        target_class: Optional[str] = None,
    ) -> List[Detection]:
        """Run YOLOv8 inference and return filtered detections."""
        results = self._model(frame, conf=self._conf, iou=self._iou, verbose=False)
        detections: List[Detection] = []

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = self._model.names[cls_id]
                if target_class is not None and cls_name != target_class:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=float(box.conf[0]),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        return detections


# ---------------------------------------------------------------------------
# Placeholder (SITL / CI) implementation
# ---------------------------------------------------------------------------


class PlaceholderDetector(BaseDetector):
    """
    Synthetic detector for SITL testing and CI pipelines.

    Returns a single ``Detection`` centred in the frame with small
    pseudorandom jitter to simulate realistic noisy detections.
    No ML framework or GPU is required.

    .. warning::
        This detector is for simulation only.  Replace with a real model
        (``YOLOv8Detector``) before deploying to physical hardware.
    """

    def __init__(self, target_class: str = "person") -> None:
        self._target_class = target_class
        logger.warning(
            "PlaceholderDetector is active.  Using synthetic detections — "
            "replace with a real model for production use."
        )

    def detect(
        self,
        frame: np.ndarray,
        target_class: Optional[str] = None,
    ) -> List[Detection]:
        """Return one synthetic centred detection for the target class."""
        effective_class = target_class or self._target_class
        if effective_class != self._target_class:
            return []

        h, w = frame.shape[:2]

        # Deterministic-but-varied jitter based on frame data content.
        rng = np.random.default_rng(seed=int(frame.sum()) % (2**32))
        jitter_x = int(rng.integers(-20, 20))
        jitter_y = int(rng.integers(-20, 20))

        cx = w // 2 + jitter_x
        cy = h // 2 + jitter_y
        bw = w // 6  # ~17 % of frame width
        bh = h // 4  # ~25 % of frame height

        return [
            Detection(
                class_id=0,
                class_name=self._target_class,
                confidence=0.85,
                x1=max(0, cx - bw // 2),
                y1=max(0, cy - bh // 2),
                x2=min(w, cx + bw // 2),
                y2=min(h, cy + bh // 2),
            )
        ]


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def build_detector(
    model_path: str = "models/yolov8n.pt",
    confidence_threshold: float = 0.50,
    nms_threshold: float = 0.45,
    target_class: str = "person",
    use_placeholder: bool = False,
) -> BaseDetector:
    """
    Construct and return the most capable available detector.

    Falls back to ``PlaceholderDetector`` if:
      - ``use_placeholder=True`` is explicitly requested, OR
      - the ``ultralytics`` package is not installed, OR
      - the model file does not exist.

    Parameters
    ----------
    model_path           : Path to the YOLOv8 ``.pt`` weights file.
    confidence_threshold : Minimum detection confidence (0–1).
    nms_threshold        : NMS IoU threshold (0–1).
    target_class         : Default COCO class name to filter on.
    use_placeholder      : If ``True``, always use the synthetic detector.
    """
    if use_placeholder:
        logger.info("Placeholder detector requested explicitly.")
        return PlaceholderDetector(target_class=target_class)

    try:
        import ultralytics  # noqa: F401  # availability check

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: '{model_path}'")
        return YOLOv8Detector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
        )
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        logger.warning(
            "Cannot load YOLOv8 (%s) — falling back to PlaceholderDetector.", exc
        )
        return PlaceholderDetector(target_class=target_class)
