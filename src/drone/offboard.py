"""
src/drone/offboard.py
---------------------
Asynchronous MAVSDK offboard velocity controller.

Manages the full lifecycle of MAVSDK Offboard mode and provides clean,
clamped APIs for publishing both body-frame and NED-frame velocity setpoints.

Key design details
------------------
- PX4/ArduPilot requires at least one setpoint to be sent *before* the
  offboard-mode start command is issued; this class handles that automatically.
- A background heartbeat task continuously re-publishes the last setpoint so
  the flight controller never times out and exits offboard mode unexpectedly.
- Both ``VelocityBodyYawspeed`` (for visual tracking) and ``VelocityNedYaw``
  (for GPS waypoint following) setpoint types are supported.  The heartbeat
  always republishes whichever type was most recently commanded.
"""

from __future__ import annotations

import asyncio
import logging
from enum import Enum, auto
from typing import Optional, Union

from mavsdk import System
from mavsdk.offboard import (
    OffboardError,
    VelocityBodyYawspeed,
    VelocityNedYaw,
)

logger = logging.getLogger(__name__)

# Sentinel for "no setpoint ever sent"
_Setpoint = Union[VelocityBodyYawspeed, VelocityNedYaw]


class _Mode(Enum):
    BODY = auto()
    NED = auto()


class OffboardController:
    """
    Controls the drone via MAVSDK Offboard mode.

    Parameters
    ----------
    drone : mavsdk.System
        Connected MAVSDK System object.
    velocity_limit : float
        Absolute clamp applied to all translational velocity components (m/s).
    yaw_rate_limit : float
        Absolute clamp applied to yaw-rate commands (deg/s).
    heartbeat_interval : float
        Setpoint republish interval in seconds (default 0.1 s → 10 Hz).
        PX4 exits offboard mode if no setpoint arrives within ~500 ms.
    """

    def __init__(
        self,
        drone: System,
        velocity_limit: float = 3.0,
        yaw_rate_limit: float = 45.0,
        heartbeat_interval: float = 0.1,
    ) -> None:
        self._drone = drone
        self._vel_limit = velocity_limit
        self._yaw_limit = yaw_rate_limit
        self._heartbeat_ivl = heartbeat_interval
        self._active: bool = False
        self._mode: _Mode = _Mode.BODY
        self._last_body = VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0)
        self._last_ned = VelocityNedYaw(0.0, 0.0, 0.0, 0.0)
        self._hb_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        """True if offboard mode is currently engaged."""
        return self._active

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """
        Enter MAVSDK Offboard mode.

        Sends an initial hover setpoint before issuing the offboard-start
        command, as required by PX4/ArduPilot.

        Raises
        ------
        mavsdk.offboard.OffboardError
            If the flight controller rejects the offboard-start command.
        """
        logger.info("Requesting Offboard mode …")

        # Mandatory initial setpoint before offboard start.
        await self._drone.offboard.set_velocity_body(self._last_body)

        try:
            await self._drone.offboard.start()
        except OffboardError as exc:
            logger.error("Failed to enter Offboard mode: %s", exc)
            raise

        self._active = True
        self._hb_task = asyncio.create_task(
            self._heartbeat_loop(), name="offboard:heartbeat"
        )
        logger.info("Offboard mode active.")

    async def stop(self) -> None:
        """
        Exit Offboard mode cleanly.

        Cancels the heartbeat task and calls the MAVSDK offboard-stop command.
        The flight controller will typically fall back to Hold / Loiter.
        """
        logger.info("Stopping Offboard mode …")
        self._active = False

        if self._hb_task is not None:
            self._hb_task.cancel()
            try:
                await self._hb_task
            except asyncio.CancelledError:
                pass
            self._hb_task = None

        try:
            await self._drone.offboard.stop()
            logger.info("Offboard mode stopped.")
        except OffboardError as exc:
            logger.warning("Error while stopping Offboard mode: %s", exc)

    # ------------------------------------------------------------------
    # Body-frame velocity commands (primary — used for visual tracking)
    # ------------------------------------------------------------------

    async def send_velocity_body(
        self,
        forward_m_s: float = 0.0,
        right_m_s: float = 0.0,
        down_m_s: float = 0.0,
        yaw_speed_deg_s: float = 0.0,
    ) -> None:
        """
        Publish a body-frame velocity + yaw-rate setpoint.

        The body frame is defined as:
          - X forward (nose direction)
          - Y right (starboard)
          - Z down

        All components are clamped to their configured limits before sending.

        Parameters
        ----------
        forward_m_s     : Forward velocity (positive = forward).
        right_m_s       : Lateral velocity (positive = right / starboard).
        down_m_s        : Vertical velocity (positive = descend).
        yaw_speed_deg_s : Yaw rate (positive = clockwise when viewed from above).
        """
        forward_m_s = self._clamp(forward_m_s, self._vel_limit)
        right_m_s = self._clamp(right_m_s, self._vel_limit)
        down_m_s = self._clamp(down_m_s, self._vel_limit)
        yaw_speed_deg_s = self._clamp(yaw_speed_deg_s, self._yaw_limit)

        self._last_body = VelocityBodyYawspeed(
            forward_m_s, right_m_s, down_m_s, yaw_speed_deg_s
        )
        self._mode = _Mode.BODY

        if self._active:
            await self._drone.offboard.set_velocity_body(self._last_body)

    # ------------------------------------------------------------------
    # NED-frame velocity commands (for GPS-referenced navigation)
    # ------------------------------------------------------------------

    async def send_velocity_ned(
        self,
        north_m_s: float = 0.0,
        east_m_s: float = 0.0,
        down_m_s: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> None:
        """
        Publish a NED-frame velocity + absolute-yaw setpoint.

        Parameters
        ----------
        north_m_s : Velocity towards North (positive = North).
        east_m_s  : Velocity towards East  (positive = East).
        down_m_s  : Downward velocity      (positive = descend).
        yaw_deg   : Desired absolute heading in degrees (0 = North).
        """
        north_m_s = self._clamp(north_m_s, self._vel_limit)
        east_m_s = self._clamp(east_m_s, self._vel_limit)
        down_m_s = self._clamp(down_m_s, self._vel_limit)

        self._last_ned = VelocityNedYaw(north_m_s, east_m_s, down_m_s, yaw_deg)
        self._mode = _Mode.NED

        if self._active:
            await self._drone.offboard.set_velocity_ned(self._last_ned)

    async def hover(self) -> None:
        """Send a zero-velocity body-frame setpoint to hold current position."""
        await self.send_velocity_body(0.0, 0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _heartbeat_loop(self) -> None:
        """Continuously republish the last setpoint to prevent FC timeout."""
        while self._active:
            try:
                if self._mode is _Mode.BODY:
                    await self._drone.offboard.set_velocity_body(self._last_body)
                else:
                    await self._drone.offboard.set_velocity_ned(self._last_ned)
            except OffboardError as exc:
                logger.warning("Heartbeat setpoint publish failed: %s", exc)
            await asyncio.sleep(self._heartbeat_ivl)

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        """Clamp *value* symmetrically to [-limit, +limit]."""
        return max(-limit, min(limit, value))
