"""
tests/conftest.py
-----------------
Shared pytest fixtures used across the test suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.vision.detector import Detection


@pytest.fixture
def blank_frame_640x480() -> np.ndarray:
    """A blank (black) BGR frame at 640×480."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def blank_frame_1280x720() -> np.ndarray:
    """A blank (black) BGR frame at 1280×720."""
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def centred_detection_640x480() -> Detection:
    """A Detection whose centre coincides with the centre of a 640×480 frame."""
    # Frame centre: (320, 240).  BBox 100×80 centred there.
    return Detection(
        class_id=0,
        class_name="person",
        confidence=0.90,
        x1=270,
        y1=200,
        x2=370,
        y2=280,
    )


@pytest.fixture
def offset_detection_640x480() -> Detection:
    """A Detection offset 50 px right and 30 px below centre of a 640×480 frame."""
    # Frame centre: (320, 240).  BBox centred at (370, 270).
    return Detection(
        class_id=0,
        class_name="person",
        confidence=0.80,
        x1=320,
        y1=230,
        x2=420,
        y2=310,
    )
