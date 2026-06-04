"""
src/tracking/tracker.py
-----------------------
Visual target tracker using independent PID controllers.

Translates the pixel-space offset of a detected object relative to the
camera frame centre into body-frame velocity commands for the drone's
``OffboardController``.

Control strategy
----------------
Three independent PID loops act on three error signals derived from a single
``Detection`` bounding box:

  ┌─────────────────┬─────────────────────────────────┬───────────────────────┐
  │  Error signal   │  Source                         │  Output               │
  ├─────────────────┼─────────────────────────────────┼───────────────────────┤
  │  x_error (px)   │  detection.center_x - frame_cx  │  yaw_speed (deg/s)    │
  │  y_error (px)   │  detection.center_y - frame_cy  │  down_m_s  (m/s)      │
  │  area_error     │  target_ratio - actual_ratio     │  forward_m_s (m/s)    │
  └─────────────────┴─────────────────────────────────┴───────────────────────┘

Sign conventions (positive errors produce positive responses):
  - x_error > 0 → target is RIGHT of centre → yaw clockwise (+yaw_speed)
  - y_error > 0 → target is BELOW centre   → descend (+down_m_s)
  - area_error > 0 → target is too SMALL / FAR → fly forward (+forward_m_s)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from src.vision.detector import Detection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output command data class
# ---------------------------------------------------------------------------


@dataclass
class VelocityCommand:
    """Body-frame velocity + yaw-rate setpoint for ``OffboardController``."""

    forward_m_s: float = 0.0  # +forward / -backward
    right_m_s: float = 0.0  # +right   / -left
    down_m_s: float = 0.0  # +descend / -climb
    yaw_speed_deg_s: float = 0.0  # +clockwise (viewed from above)


# ---------------------------------------------------------------------------
# PID controller
# ---------------------------------------------------------------------------


class PIDController:
    """
    Discrete-time PID controller with integral windup clamping.

    Parameters
    ----------
    kp, ki, kd : float
        Proportional, integral, and derivative gains.
    output_limits : (min, max)
        Symmetric output clamp applied after gain summation.
        Also used as the anti-windup clamp on the integral term.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        output_limits: Tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._out_min, self._out_max = output_limits

        self._integral: float = 0.0
        self._prev_error: float = 0.0
        self._prev_time: Optional[float] = None

    def reset(self) -> None:
        """Reset integrator and derivative history (call on target re-acquire)."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = None

    def compute(self, error: float, timestamp: Optional[float] = None) -> float:
        """
        Compute the PID output for the given signed *error*.

        Parameters
        ----------
        error     : Setpoint minus process variable (signed).
        timestamp : Current time in seconds (``time.monotonic()`` default).

        Returns
        -------
        float
            Controller output, clamped to ``output_limits``.
        """
        now = timestamp if timestamp is not None else time.monotonic()

        if self._prev_time is None:
            # First call — assume nominal dt to avoid derivative spike.
            dt = 0.033
        else:
            dt = now - self._prev_time
            if dt <= 0.0:
                dt = 1e-6  # Guard against zero / negative dt.

        # Integral with anti-windup: clamp integral to output range.
        self._integral += error * dt
        integral_max = self._out_max / (self.ki + 1e-9)
        self._integral = max(-integral_max, min(integral_max, self._integral))

        derivative = (error - self._prev_error) / dt

        raw = self.kp * error + self.ki * self._integral + self.kd * derivative
        output = max(self._out_min, min(self._out_max, raw))

        self._prev_error = error
        self._prev_time = now

        return output


# ---------------------------------------------------------------------------
# Visual tracker
# ---------------------------------------------------------------------------


class VisualTracker:
    """
    Closed-loop visual tracker with three independent PID controllers.

    Parameters
    ----------
    pid_x_params : dict
        ``kp``, ``ki``, ``kd`` for yaw-rate control (horizontal centering).
    pid_y_params : dict
        ``kp``, ``ki``, ``kd`` for altitude control  (vertical centering).
    pid_z_params : dict
        ``kp``, ``ki``, ``kd`` for approach control  (distance control).
    target_area_ratio : float
        Desired ratio of (detection area / frame area).  The drone approaches
        or retreats to maintain this apparent size.
    max_yaw_rate_deg_s : float
        Output clamp for the yaw PID (deg/s).
    max_vertical_vel : float
        Output clamp for the altitude PID (m/s).
    max_forward_vel : float
        Output clamp for the approach PID (m/s).
    dead_zone_pixels : int
        Pixel radius around the frame centre inside which pixel errors are
        treated as zero (prevents hunting on small jitter).
    """

    def __init__(
        self,
        pid_x_params: dict,
        pid_y_params: dict,
        pid_z_params: dict,
        target_area_ratio: float = 0.05,
        max_yaw_rate_deg_s: float = 30.0,
        max_vertical_vel: float = 1.0,
        max_forward_vel: float = 2.0,
        dead_zone_pixels: int = 20,
    ) -> None:
        self._pid_yaw = PIDController(
            **pid_x_params,
            output_limits=(-max_yaw_rate_deg_s, max_yaw_rate_deg_s),
        )
        self._pid_alt = PIDController(
            **pid_y_params,
            output_limits=(-max_vertical_vel, max_vertical_vel),
        )
        self._pid_fwd = PIDController(
            **pid_z_params,
            output_limits=(-max_forward_vel, max_forward_vel),
        )

        self._target_area_ratio = target_area_ratio
        self._dead_zone = dead_zone_pixels

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Reset all PID integrators.

        Call this whenever the tracker loses and then re-acquires a target
        to prevent accumulated integral error from causing an initial jerk.
        """
        self._pid_yaw.reset()
        self._pid_alt.reset()
        self._pid_fwd.reset()

    def compute(
        self,
        detection: Detection,
        frame_width: int,
        frame_height: int,
    ) -> VelocityCommand:
        """
        Compute a body-frame velocity command to centre the target and
        maintain the desired apparent size (distance).

        Parameters
        ----------
        detection    : The detection to track.
        frame_width  : Width of the source frame in pixels.
        frame_height : Height of the source frame in pixels.

        Returns
        -------
        VelocityCommand
        """
        frame_cx = frame_width // 2
        frame_cy = frame_height // 2
        frame_area = frame_width * frame_height

        # ── Pixel error (signed, frame-relative) ─────────────────────────────
        x_error = float(detection.center_x - frame_cx)  # + → target right
        y_error = float(detection.center_y - frame_cy)  # + → target below

        # Apply dead zone: suppress micro-corrections near centre.
        if abs(x_error) < self._dead_zone:
            x_error = 0.0
        if abs(y_error) < self._dead_zone:
            y_error = 0.0

        # ── Area / distance error ─────────────────────────────────────────────
        area_ratio = detection.area / frame_area if frame_area > 0 else 0.0
        # Positive → target too small / too far away → fly forward.
        area_error = self._target_area_ratio - area_ratio

        # ── PID computations ─────────────────────────────────────────────────
        now = time.monotonic()
        yaw_speed = self._pid_yaw.compute(x_error, now)  # deg/s
        down_vel = self._pid_alt.compute(y_error, now)  # m/s (+ = descend)
        forward_vel = self._pid_fwd.compute(area_error, now)  # m/s (+ = forward)

        logger.debug(
            "Tracker | x_err=%+.1f px  y_err=%+.1f px  area_err=%+.4f "
            "→ yaw=%+.1f°/s  down=%+.2f m/s  fwd=%+.2f m/s",
            x_error,
            y_error,
            area_error,
            yaw_speed,
            down_vel,
            forward_vel,
        )

        return VelocityCommand(
            forward_m_s=forward_vel,
            right_m_s=0.0,  # Yaw control handles lateral centring.
            down_m_s=down_vel,
            yaw_speed_deg_s=yaw_speed,
        )

    @staticmethod
    def no_target_command() -> VelocityCommand:
        """Return a zero-velocity hover command (no target visible)."""
        return VelocityCommand()
