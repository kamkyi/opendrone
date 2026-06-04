"""
tests/test_detector.py
----------------------
Unit tests for the detection abstraction layer.

Tests cover:
  - Detection geometry helpers (center, area, etc.)
  - PlaceholderDetector behaviour
  - build_detector factory fallback logic
"""

from __future__ import annotations

import numpy as np
import pytest

from src.vision.detector import Detection, PlaceholderDetector, build_detector

# ---------------------------------------------------------------------------
# Detection data class
# ---------------------------------------------------------------------------


class TestDetection:
    def test_center(self):
        d = Detection(0, "cat", 0.9, x1=100, y1=50, x2=200, y2=150)
        assert d.center_x == 150
        assert d.center_y == 100

    def test_dimensions(self):
        d = Detection(0, "cat", 0.9, x1=10, y1=20, x2=110, y2=70)
        assert d.width == 100
        assert d.height == 50

    def test_area(self):
        d = Detection(0, "cat", 0.9, x1=0, y1=0, x2=40, y2=30)
        assert d.area == 1200

    def test_zero_width_area(self):
        d = Detection(0, "cat", 0.9, x1=50, y1=50, x2=50, y2=100)
        assert d.width == 0
        assert d.area == 0


# ---------------------------------------------------------------------------
# PlaceholderDetector
# ---------------------------------------------------------------------------


class TestPlaceholderDetector:
    def test_returns_detection_for_matching_class(self, blank_frame_640x480):
        det = PlaceholderDetector(target_class="person")
        results = det.detect(blank_frame_640x480, target_class="person")
        assert len(results) == 1
        assert results[0].class_name == "person"

    def test_returns_empty_for_wrong_class(self, blank_frame_640x480):
        det = PlaceholderDetector(target_class="person")
        results = det.detect(blank_frame_640x480, target_class="car")
        assert results == []

    def test_detection_is_near_centre(self, blank_frame_640x480):
        det = PlaceholderDetector(target_class="person")
        results = det.detect(blank_frame_640x480, target_class="person")

        frame_cx = 640 // 2
        frame_cy = 480 // 2
        d = results[0]

        # Centre should be within ±50 px of frame centre (jitter is ±20).
        assert abs(d.center_x - frame_cx) <= 50
        assert abs(d.center_y - frame_cy) <= 50

    def test_bounding_box_within_frame(self, blank_frame_640x480):
        det = PlaceholderDetector(target_class="person")
        results = det.detect(blank_frame_640x480, target_class="person")
        d = results[0]

        assert d.x1 >= 0 and d.y1 >= 0
        assert d.x2 <= 640 and d.y2 <= 480

    def test_confidence_value(self, blank_frame_640x480):
        det = PlaceholderDetector(target_class="person")
        results = det.detect(blank_frame_640x480, target_class="person")
        assert 0.0 < results[0].confidence <= 1.0

    def test_no_target_class_uses_default(self, blank_frame_640x480):
        det = PlaceholderDetector(target_class="person")
        results = det.detect(blank_frame_640x480)  # no target_class argument
        assert len(results) == 1


# ---------------------------------------------------------------------------
# build_detector factory
# ---------------------------------------------------------------------------


class TestBuildDetector:
    def test_placeholder_flag_returns_placeholder(self):
        detector = build_detector(use_placeholder=True)
        assert isinstance(detector, PlaceholderDetector)

    def test_missing_model_file_falls_back_to_placeholder(self):
        # Model file does not exist → should silently fall back.
        detector = build_detector(
            model_path="models/nonexistent_model.pt",
            use_placeholder=False,
        )
        assert isinstance(detector, PlaceholderDetector)

    def test_placeholder_detects_on_real_frame(self):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detector = build_detector(use_placeholder=True, target_class="person")
        results = detector.detect(frame, target_class="person")
        assert isinstance(results, list)
        assert all(isinstance(r, Detection) for r in results)
