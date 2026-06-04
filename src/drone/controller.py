"""
src/drone/controller.py
-----------------------
High-level asynchronous drone controller built on MAVSDK-Python.

Responsibilities
----------------
- Establish and maintain a MAVLink connection to the flight controller.
- Provide safe, awaitable wrappers for common flight commands:
    arm, disarm, takeoff, land, return-to-launch (RTL), hold.
- Expose the underlying MAVSDK System object for lower-level access by
  TelemetryMonitor and OffboardController.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from mavsdk import System
from mavsdk.action import ActionError

logger = logging.getLogger(__name__)


class DroneController:
    """
    Manages the MAVSDK connection and high-level flight commands.

    Parameters
    ----------
    connection_address : str
        MAVLink URI recognised by MAVSDK, e.g.:
          ``udpin://0.0.0.0:14540``  (SITL default, listen on all interfaces)
          ``serial:///dev/ttyUSB0:57600``
          ``tcp://192.168.1.10:5760``
    connection_timeout : float
        Seconds to wait for the flight controller to appear before raising
        ``ConnectionError``.

    Example
    -------
    >>> ctrl = DroneController("udpin://0.0.0.0:14540")
    >>> await ctrl.connect()
    >>> await ctrl.arm()
    >>> await ctrl.takeoff(altitude_m=5.0)
    >>> await ctrl.return_to_launch()
    """

    def __init__(
        self,
        connection_address: str = "udpin://0.0.0.0:14540",
        connection_timeout: float = 30.0,
    ) -> None:
        self._address = connection_address
        self._timeout = connection_timeout
        self._drone = System()
        self._connected = False

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def drone(self) -> System:
        """The raw MAVSDK System, accessible by other subsystems."""
        return self._drone

    @property
    def is_connected(self) -> bool:
        """True once the flight controller has been discovered."""
        return self._connected

    def close(self) -> None:
        """Stop MAVSDK's managed server process if this controller started one."""
        stop_server = getattr(self._drone, "_stop_mavsdk_server", None)
        if callable(stop_server):
            try:
                stop_server()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Could not stop MAVSDK server cleanly: %s", exc)

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """
        Connect to the flight controller and wait until it is discovered.

        Also waits for a valid global position estimate (GPS lock) before
        returning, so that flight commands can be safely issued.

        Raises
        ------
        ConnectionError
            If no flight controller is found within ``connection_timeout``.
        """
        logger.info("Connecting to flight controller at %s …", self._address)

        async def wait_until_connected() -> None:
            async for state in self._drone.core.connection_state():
                if state.is_connected:
                    self._connected = True
                    logger.info("Flight controller connected.")
                    return
            raise ConnectionError("Connection state stream ended before discovery.")

        async def connect_and_wait() -> None:
            await self._drone.connect(system_address=self._address)
            await wait_until_connected()

        try:
            await asyncio.wait_for(connect_and_wait(), timeout=self._timeout)
        except asyncio.TimeoutError:
            self.close()
            raise ConnectionError(
                f"Could not connect to flight controller at '{self._address}' "
                f"within {self._timeout} s."
            ) from None
        except asyncio.CancelledError:
            self.close()
            raise

        # Wait for a healthy global position estimate before allowing any
        # flight commands.  This ensures GPS lock + home position are set.
        logger.info("Waiting for global position estimate (GPS lock) …")
        async for health in self._drone.telemetry.health():
            if health.is_global_position_ok and health.is_home_position_ok:
                logger.info("Global position estimate OK. Ready for flight.")
                break

    # ------------------------------------------------------------------
    # Arming
    # ------------------------------------------------------------------

    async def arm(self) -> None:
        """Arm the vehicle's motors."""
        logger.info("Arming …")
        try:
            await self._drone.action.arm()
            logger.info("Armed.")
        except ActionError as exc:
            logger.error("Arm failed: %s", exc)
            raise

    async def disarm(self) -> None:
        """
        Disarm the vehicle's motors.

        Only safe to call when the vehicle is on the ground and stationary.
        """
        logger.info("Disarming …")
        try:
            await self._drone.action.disarm()
            logger.info("Disarmed.")
        except ActionError as exc:
            logger.error("Disarm failed: %s", exc)
            raise

    # ------------------------------------------------------------------
    # Flight commands
    # ------------------------------------------------------------------

    async def takeoff(self, altitude_m: float = 5.0) -> None:
        """
        Command the vehicle to take off to the given altitude above home.

        Parameters
        ----------
        altitude_m : float
            Target takeoff altitude in metres AGL (default 5 m).
        """
        logger.info("Taking off to %.1f m …", altitude_m)
        try:
            await self._drone.action.set_takeoff_altitude(altitude_m)
            await self._drone.action.takeoff()
            logger.info("Takeoff command sent.")
        except ActionError as exc:
            logger.error("Takeoff failed: %s", exc)
            raise

    async def land(self) -> None:
        """Land the vehicle at its current position."""
        logger.info("Landing …")
        try:
            await self._drone.action.land()
            logger.info("Land command sent.")
        except ActionError as exc:
            logger.error("Land failed: %s", exc)
            raise

    async def return_to_launch(self) -> None:
        """
        Command the vehicle to fly back to its home/launch position and land.

        Used as the primary safety fallback for unrecoverable conditions.
        """
        logger.info("Return-To-Launch (RTL) initiated.")
        try:
            await self._drone.action.return_to_launch()
            logger.info("RTL command sent.")
        except ActionError as exc:
            logger.error("RTL failed: %s", exc)
            raise

    async def hold(self) -> None:
        """
        Command the vehicle to hold its current position (loiter / brake).

        Used as a safe intermediate state when a non-critical condition is
        detected (e.g., GPS degraded but not lost).
        """
        logger.info("Switching to Hold mode.")
        try:
            await self._drone.action.hold()
            logger.info("Hold mode active.")
        except ActionError as exc:
            logger.error("Hold failed: %s", exc)
            raise

    async def set_maximum_speed(self, speed_m_s: float) -> None:
        """Set the maximum speed for autonomous navigation commands (m/s)."""
        await self._drone.action.set_maximum_speed(speed_m_s)
        logger.debug("Maximum speed set to %.2f m/s.", speed_m_s)
