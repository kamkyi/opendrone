"""
tests/test_tracker.py
---------------------
Unit tests for PIDController and VisualTracker.

Tests verify:
  - PID arithmetic (P, I, D terms independently).
  - PID reset clears accumulated state.
  - VisualTracker output directions match expectations.
  - Dead zone suppresses small errors.
  - no_target_command() returns zero-velocity hover.
"""

from __future__ import annotations

import time

import pytest

from src.tracking.tracker import PIDController, VelocityCommand, VisualTracker
from src.vision.detector import Detection

# ---------------------------------------------------------------------------
# PIDController
# ---------------------------------------------------------------------------


class TestPIDController:
    def _pid(self, kp=1.0, ki=0.0, kd=0.0, limits=(-10.0, 10.0)):
        return PIDController(kp=kp, ki=ki, kd=kd, output_limits=limits)

    def test_proportional_only_positive_error(self):
        pid = self._pid(kp=2.0)
        out = pid.compute(error=3.0, timestamp=0.0)
        # On first call dt is assumed ~0.033; P = 2 * 3 = 6.
        assert abs(out - 6.0) < 1e-6

    def test_proportional_only_negative_error(self):
        pid = self._pid(kp=2.0)
        out = pid.compute(error=-3.0, timestamp=0.0)
        assert abs(out - (-6.0)) < 1e-6

    def test_output_clamped_to_limits(self):
        pid = self._pid(kp=100.0, limits=(-5.0, 5.0))
        out = pid.compute(error=10.0, timestamp=0.0)
        assert out == pytest.approx(5.0)

    def test_reset_clears_integral(self):
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, output_limits=(-100.0, 100.0))
        # Accumulate integral.
        pid.compute(error=10.0, timestamp=0.0)
        pid.compute(error=10.0, timestamp=1.0)
        pid.reset()
        # After reset, integral should be zero so output should be near zero.
        out = pid.compute(error=0.0, timestamp=2.0)
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_derivative_detects_change(self):
        pid = self._pid(kp=0.0, ki=0.0, kd=1.0, limits=(-100.0, 100.0))
        # t=0: first call, dt assumed 0.033, prev_error=0 → d = 5/0.033 ≈ 151
        # Clamped to 100.
        pid.compute(error=0.0, timestamp=0.0)
        # t=1: error goes from 0 → 5 over dt=1 s → derivative = 5
        out = pid.compute(error=5.0, timestamp=1.0)
        assert abs(out - 5.0) < 1e-6

    def test_zero_error_produces_zero_output_fresh(self):
        pid = self._pid(kp=1.0, ki=1.0, kd=1.0)
        out = pid.compute(error=0.0, timestamp=0.0)
        assert out == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# VisualTracker
# ---------------------------------------------------------------------------

_DEFAULT_PID = {"kp": 0.1, "ki": 0.0, "kd": 0.0}
_FRAME_W, _FRAME_H = 640, 480


def _make_tracker(**kwargs) -> VisualTracker:
    defaults = dict(
        pid_x_params=_DEFAULT_PID,
        pid_y_params=_DEFAULT_PID,
        pid_z_params=_DEFAULT_PID,
        target_area_ratio=0.05,
        max_yaw_rate_deg_s=30.0,
        max_vertical_vel=1.0,
        max_forward_vel=2.0,
        dead_zone_pixels=0,  # Disable dead zone for deterministic tests.
    )
    defaults.update(kwargs)
    return VisualTracker(**defaults)


def _detection_at(cx: int, cy: int, bw: int = 60, bh: int = 60) -> Detection:
    """Helper: create a Detection centred at (cx, cy) with given bbox size."""
    return Detection(
        class_id=0,
        class_name="person",
        confidence=0.9,
        x1=cx - bw // 2,
        y1=cy - bh // 2,
        x2=cx + bw // 2,
        y2=cy + bh // 2,
    )


class TestVisualTracker:
    def test_no_target_command_is_zero_velocity(self):
        tracker = _make_tracker()
        cmd = tracker.no_target_command()
        assert cmd.forward_m_s == 0.0
        assert cmd.right_m_s == 0.0
        assert cmd.down_m_s == 0.0
        assert cmd.yaw_speed_deg_s == 0.0

    def test_centred_detection_produces_near_zero_yaw_and_altitude(self):
        tracker = _make_tracker()
        cx, cy = _FRAME_W // 2, _FRAME_H // 2
        det = _detection_at(cx, cy)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)

        # Perfectly centred → pixel errors are zero → yaw and altitude ~0.
        assert abs(cmd.yaw_speed_deg_s) < 1e-6
        assert abs(cmd.down_m_s) < 1e-6

    def test_target_right_produces_positive_yaw_speed(self):
        tracker = _make_tracker()
        # Target 100 px to the RIGHT of frame centre.
        det = _detection_at(_FRAME_W // 2 + 100, _FRAME_H // 2)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        # Positive x_error → yaw clockwise → yaw_speed_deg_s > 0.
        assert cmd.yaw_speed_deg_s > 0.0

    def test_target_left_produces_negative_yaw_speed(self):
        tracker = _make_tracker()
        det = _detection_at(_FRAME_W // 2 - 100, _FRAME_H // 2)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        assert cmd.yaw_speed_deg_s < 0.0

    def test_target_below_centre_produces_positive_down(self):
        tracker = _make_tracker()
        # Target 80 px BELOW frame centre → descend.
        det = _detection_at(_FRAME_W // 2, _FRAME_H // 2 + 80)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        assert cmd.down_m_s > 0.0

    def test_target_above_centre_produces_negative_down(self):
        tracker = _make_tracker()
        det = _detection_at(_FRAME_W // 2, _FRAME_H // 2 - 80)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        assert cmd.down_m_s < 0.0

    def test_small_target_produces_positive_forward(self):
        tracker = _make_tracker(target_area_ratio=0.05)
        # Tiny bbox (2×2 px) → area_ratio ≪ target → forward_m_s > 0.
        det = _detection_at(_FRAME_W // 2, _FRAME_H // 2, bw=2, bh=2)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        assert cmd.forward_m_s > 0.0

    def test_large_target_produces_negative_forward(self):
        tracker = _make_tracker(target_area_ratio=0.01)
        # Large bbox → area_ratio ≫ target → retreat (forward_m_s < 0).
        det = _detection_at(_FRAME_W // 2, _FRAME_H // 2, bw=600, bh=450)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        assert cmd.forward_m_s < 0.0

    def test_dead_zone_suppresses_small_error(self):
        tracker = _make_tracker(dead_zone_pixels=50)
        # Target only 10 px right — inside the 50 px dead zone.
        det = _detection_at(_FRAME_W // 2 + 10, _FRAME_H // 2 + 10)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        # Both yaw and altitude correction should be exactly zero.
        assert cmd.yaw_speed_deg_s == pytest.approx(0.0, abs=1e-6)
        assert cmd.down_m_s == pytest.approx(0.0, abs=1e-6)

    def test_output_clamped_to_limits(self):
        # Set tight limits.
        tracker = _make_tracker(
            pid_x_params={"kp": 10.0, "ki": 0.0, "kd": 0.0},
            pid_y_params={"kp": 10.0, "ki": 0.0, "kd": 0.0},
            max_yaw_rate_deg_s=5.0,
            max_vertical_vel=0.5,
        )
        # Large errors — output must be clamped.
        det = _detection_at(_FRAME_W // 2 + 300, _FRAME_H // 2 + 200)
        cmd = tracker.compute(det, _FRAME_W, _FRAME_H)
        assert abs(cmd.yaw_speed_deg_s) <= 5.0
        assert abs(cmd.down_m_s) <= 0.5

    def test_reset_clears_pid_state(self):
        tracker = _make_tracker(
            pid_x_params={"kp": 0.0, "ki": 1.0, "kd": 0.0},
        )
        # Accumulate integral.
        det = _detection_at(_FRAME_W // 2 + 100, _FRAME_H // 2)
        tracker.compute(det, _FRAME_W, _FRAME_H)
        tracker.compute(det, _FRAME_W, _FRAME_H)

        tracker.reset()

        # After reset with zero error the integral-only PID should output ~0.
        det_centre = _detection_at(_FRAME_W // 2, _FRAME_H // 2)
        cmd = tracker.compute(det_centre, _FRAME_W, _FRAME_H)
        assert abs(cmd.yaw_speed_deg_s) < 1e-6
