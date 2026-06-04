"""
src/drone/telemetry.py
----------------------
Asynchronous telemetry monitor for the drone.

Subscribes to MAVSDK telemetry streams (battery, GPS, position, velocity,
heading, flight mode, armed state) and maintains a live ``TelemetrySnapshot``.

Threshold violations fire registered callbacks so that the SafetyMonitor and
other consumers can react immediately without polling.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from mavsdk import System

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Snapshot data class
# ---------------------------------------------------------------------------


@dataclass
class TelemetrySnapshot:
    """Atomically updated snapshot of all monitored telemetry values."""

    timestamp: float = 0.0  # monotonic clock, seconds

    # Battery
    battery_remaining: float = 1.0  # Normalised 0.0–1.0
    battery_voltage: float = 0.0  # Volts

    # Position (WGS-84)
    position_lat: float = 0.0  # Degrees
    position_lon: float = 0.0  # Degrees
    position_alt_m: float = 0.0  # Metres AGL (relative)

    # Velocity (NED frame, m/s)
    velocity_n: float = 0.0
    velocity_e: float = 0.0
    velocity_d: float = 0.0

    # Attitude
    heading_deg: float = 0.0  # Yaw / compass heading (degrees)

    # GPS
    gps_fix_type: int = 0
    gps_num_satellites: int = 0

    # Vehicle state
    flight_mode: str = "UNKNOWN"
    is_armed: bool = False


# ---------------------------------------------------------------------------
# TelemetryMonitor
# ---------------------------------------------------------------------------


class TelemetryMonitor:
    """
    Subscribes to all relevant MAVSDK telemetry streams and maintains a
    live ``TelemetrySnapshot``.

    Parameters
    ----------
    drone : mavsdk.System
        Connected MAVSDK System object.
    battery_warning : float
        Fractional battery level (0–1) that fires a ``"battery_warning"``
        callback once (default 0.20).
    battery_critical : float
        Fractional battery level (0–1) that fires a ``"battery_critical"``
        callback once (default 0.15).
    stale_timeout : float
        Seconds without a telemetry update before ``"telemetry_stale"``
        callbacks are fired repeatedly (default 3.0).

    Subscribable events
    -------------------
    ``"battery_warning"``  — fired once when battery drops below warning level.
    ``"battery_critical"`` — fired once when battery drops below critical level.
    ``"telemetry_stale"``  — fired each check cycle while telemetry is stale.
    ``"armed"``            — fired on each arm transition.
    ``"disarmed"``         — fired on each disarm transition.
    """

    def __init__(
        self,
        drone: System,
        battery_warning: float = 0.20,
        battery_critical: float = 0.15,
        stale_timeout: float = 3.0,
    ) -> None:
        self._drone = drone
        self._battery_warning = battery_warning
        self._battery_critical = battery_critical
        self._stale_timeout = stale_timeout

        self.snapshot = TelemetrySnapshot()

        # Event callbacks: event_name → list of callables
        self._callbacks: Dict[str, List[Callable]] = {
            "battery_warning": [],
            "battery_critical": [],
            "telemetry_stale": [],
            "armed": [],
            "disarmed": [],
        }

        # One-shot guards so warning/critical events fire only once per flight.
        self._warning_fired = False
        self._critical_fired = False

        self._tasks: List[asyncio.Task] = []

    # ------------------------------------------------------------------
    # Callback registration
    # ------------------------------------------------------------------

    def on(self, event: str, callback: Callable) -> None:
        """Register *callback* to be called when *event* occurs."""
        if event not in self._callbacks:
            raise ValueError(f"Unknown telemetry event: '{event}'")
        self._callbacks[event].append(callback)

    def _fire(self, event: str, **kwargs: object) -> None:
        """Invoke all callbacks registered for *event*."""
        for cb in self._callbacks.get(event, []):
            try:
                cb(**kwargs)
            except Exception:
                logger.exception("Unhandled exception in '%s' callback.", event)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Spawn all background telemetry listener tasks."""
        self._tasks = [
            asyncio.create_task(self._stream_battery(), name="telem:battery"),
            asyncio.create_task(self._stream_position(), name="telem:position"),
            asyncio.create_task(self._stream_velocity(), name="telem:velocity"),
            asyncio.create_task(self._stream_gps(), name="telem:gps"),
            asyncio.create_task(self._stream_heading(), name="telem:heading"),
            asyncio.create_task(self._stream_flight_mode(), name="telem:mode"),
            asyncio.create_task(self._stream_armed(), name="telem:armed"),
            asyncio.create_task(self._check_staleness(), name="telem:staleness"),
        ]
        logger.info("Telemetry monitor started (%d streams).", len(self._tasks))

    def stop(self) -> None:
        """Cancel all background telemetry tasks."""
        for task in self._tasks:
            task.cancel()
        self._tasks.clear()
        logger.info("Telemetry monitor stopped.")

    # ------------------------------------------------------------------
    # Individual stream coroutines
    # ------------------------------------------------------------------

    async def _stream_battery(self) -> None:
        async for battery in self._drone.telemetry.battery():
            # MAVSDK returns remaining_percent as 0–100; normalise to 0–1.
            self.snapshot.battery_remaining = battery.remaining_percent / 100.0
            self.snapshot.battery_voltage = battery.voltage_v
            self.snapshot.timestamp = time.monotonic()

            if (
                not self._critical_fired
                and self.snapshot.battery_remaining <= self._battery_critical
            ):
                self._critical_fired = True
                logger.warning(
                    "CRITICAL battery: %.0f%%",
                    self.snapshot.battery_remaining * 100,
                )
                self._fire("battery_critical", level=self.snapshot.battery_remaining)

            elif (
                not self._warning_fired
                and self.snapshot.battery_remaining <= self._battery_warning
            ):
                self._warning_fired = True
                logger.warning(
                    "Low battery warning: %.0f%%",
                    self.snapshot.battery_remaining * 100,
                )
                self._fire("battery_warning", level=self.snapshot.battery_remaining)

    async def _stream_position(self) -> None:
        async for pos in self._drone.telemetry.position():
            self.snapshot.position_lat = pos.latitude_deg
            self.snapshot.position_lon = pos.longitude_deg
            self.snapshot.position_alt_m = pos.relative_altitude_m
            self.snapshot.timestamp = time.monotonic()

    async def _stream_velocity(self) -> None:
        async for vel in self._drone.telemetry.velocity_ned():
            self.snapshot.velocity_n = vel.north_m_s
            self.snapshot.velocity_e = vel.east_m_s
            self.snapshot.velocity_d = vel.down_m_s
            self.snapshot.timestamp = time.monotonic()

    async def _stream_gps(self) -> None:
        async for gps in self._drone.telemetry.gps_info():
            self.snapshot.gps_fix_type = gps.fix_type.value
            self.snapshot.gps_num_satellites = gps.num_satellites
            self.snapshot.timestamp = time.monotonic()

    async def _stream_heading(self) -> None:
        async for euler in self._drone.telemetry.euler_angle():
            self.snapshot.heading_deg = euler.yaw_deg
            self.snapshot.timestamp = time.monotonic()

    async def _stream_flight_mode(self) -> None:
        async for mode in self._drone.telemetry.flight_mode():
            self.snapshot.flight_mode = mode.name
            self.snapshot.timestamp = time.monotonic()

    async def _stream_armed(self) -> None:
        prev_armed: Optional[bool] = None
        async for armed in self._drone.telemetry.armed():
            self.snapshot.is_armed = armed
            self.snapshot.timestamp = time.monotonic()
            if prev_armed is not None and prev_armed != armed:
                self._fire("armed" if armed else "disarmed", armed=armed)
            prev_armed = armed

    async def _check_staleness(self) -> None:
        """Periodically verify that telemetry data is still fresh."""
        while True:
            await asyncio.sleep(1.0)
            age = time.monotonic() - self.snapshot.timestamp
            if age > self._stale_timeout:
                logger.error(
                    "Telemetry stale: last update %.1f s ago (threshold %.1f s).",
                    age,
                    self._stale_timeout,
                )
                self._fire("telemetry_stale", age_s=age)
