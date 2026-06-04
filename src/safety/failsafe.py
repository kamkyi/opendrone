"""
src/safety/failsafe.py
----------------------
Safety monitor and failsafe response coordinator.

Continuously evaluates drone health conditions and triggers the appropriate
failsafe response the moment a critical threshold is crossed.

Failsafe hierarchy (most → least severe)
-----------------------------------------
1. Telemetry stale  → immediate RTL (or Hold if RTL also fails)
2. Battery critical → immediate RTL
3. Battery warning  → log + warn operator; continue flight
4. GPS degraded     → log + warn operator; continue flight

Design
------
``SafetyMonitor`` registers callback hooks on ``TelemetryMonitor`` for
instant response to battery and staleness events, AND runs an independent
polling loop that catches GPS degradation and other conditions that are not
covered by callbacks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from src.drone.controller import DroneController
from src.drone.offboard import OffboardController
from src.drone.telemetry import TelemetryMonitor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Status types
# ---------------------------------------------------------------------------


class FailsafeLevel(Enum):
    OK = auto()
    WARNING = auto()
    CRITICAL = auto()


@dataclass
class SafetyStatus:
    level: FailsafeLevel = FailsafeLevel.OK
    reason: str = ""
    handled: bool = False


# ---------------------------------------------------------------------------
# SafetyMonitor
# ---------------------------------------------------------------------------


class SafetyMonitor:
    """
    Monitors drone health and executes failsafe actions when needed.

    Parameters
    ----------
    controller : DroneController
        Used to issue RTL / Hold commands.
    offboard : OffboardController
        Stopped cleanly before any action command is issued.
    telemetry : TelemetryMonitor
        Source of live telemetry; callbacks are registered here.
    battery_warning_level : float
        Fractional battery level that triggers a WARNING (default 0.20).
    battery_critical_level : float
        Fractional battery level that triggers RTL (default 0.15).
    stale_timeout_s : float
        Seconds without a telemetry heartbeat before RTL is triggered.
    check_interval_s : float
        Polling interval for GPS and other conditions (seconds).
    min_gps_fix_type : int
        Minimum acceptable GPS fix type (3 = 3D Fix).
    """

    def __init__(
        self,
        controller: DroneController,
        offboard: OffboardController,
        telemetry: TelemetryMonitor,
        battery_warning_level: float = 0.20,
        battery_critical_level: float = 0.15,
        stale_timeout_s: float = 3.0,
        check_interval_s: float = 0.5,
        min_gps_fix_type: int = 3,
    ) -> None:
        self._controller = controller
        self._offboard = offboard
        self._telemetry = telemetry
        self._batt_warn = battery_warning_level
        self._batt_crit = battery_critical_level
        self._stale_to = stale_timeout_s
        self._interval = check_interval_s
        self._min_gps = min_gps_fix_type

        self._active = False
        self._poll_task: Optional[asyncio.Task] = None

        # Publicly readable safety status.
        self.status = SafetyStatus()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Begin safety monitoring.

        Registers immediate-response callbacks on the TelemetryMonitor and
        starts the background polling loop.
        """
        # Register callbacks for instant response (fires in the telemetry task).
        self._telemetry.on("battery_critical", self._on_battery_critical)
        self._telemetry.on("battery_warning", self._on_battery_warning)
        self._telemetry.on("telemetry_stale", self._on_telemetry_stale)

        self._active = True
        self._poll_task = asyncio.create_task(self._poll_loop(), name="safety:poll")
        logger.info("Safety monitor started.")

    def stop(self) -> None:
        """Stop the safety monitor and cancel the polling loop."""
        self._active = False
        if self._poll_task is not None:
            self._poll_task.cancel()
            self._poll_task = None
        logger.info("Safety monitor stopped.")

    # ------------------------------------------------------------------
    # Callback handlers (invoked from TelemetryMonitor's async task)
    # ------------------------------------------------------------------

    def _on_battery_critical(self, level: float, **_: object) -> None:
        """Immediate callback when critical battery threshold is crossed."""
        asyncio.create_task(
            self._trigger_critical(f"Battery critical: {level * 100:.1f}%."),
            name="safety:rtl_battery_critical",
        )

    def _on_battery_warning(self, level: float, **_: object) -> None:
        """Callback for low-battery warning (informational — no action)."""
        self._set_warning(f"Low battery: {level * 100:.1f}%.")

    def _on_telemetry_stale(self, age_s: float, **_: object) -> None:
        """Immediate callback when telemetry goes stale."""
        asyncio.create_task(
            self._trigger_critical(
                f"Telemetry stale for {age_s:.1f} s (threshold {self._stale_to} s)."
            ),
            name="safety:rtl_stale",
        )

    # ------------------------------------------------------------------
    # Polling loop (GPS, extended checks)
    # ------------------------------------------------------------------

    async def _poll_loop(self) -> None:
        """Periodic safety evaluation (catches GPS degradation, etc.)."""
        while self._active:
            await asyncio.sleep(self._interval)
            snap = self._telemetry.snapshot

            # GPS check (only warn — not treated as critical by default).
            if snap.gps_fix_type < self._min_gps:
                self._set_warning(
                    f"GPS fix degraded: type {snap.gps_fix_type} "
                    f"(minimum required: {self._min_gps})."
                )
            elif self.status.level == FailsafeLevel.WARNING:
                # Clear warning if all conditions are now nominal.
                if (
                    snap.battery_remaining > self._batt_warn
                    and snap.gps_fix_type >= self._min_gps
                ):
                    self.status = SafetyStatus(level=FailsafeLevel.OK)

    # ------------------------------------------------------------------
    # Failsafe response helpers
    # ------------------------------------------------------------------

    async def _trigger_critical(self, reason: str) -> None:
        """
        Execute the critical failsafe response (RTL → Hold fallback).

        Idempotent: a second call while a handled critical is already active
        is a no-op so we do not issue duplicate RTL commands.
        """
        if self.status.level == FailsafeLevel.CRITICAL and self.status.handled:
            return

        logger.critical("FAILSAFE CRITICAL: %s", reason)
        self.status = SafetyStatus(
            level=FailsafeLevel.CRITICAL, reason=reason, handled=False
        )

        # Step 1: cleanly exit offboard mode so PX4 will accept action commands.
        if self._offboard.is_active:
            try:
                await self._offboard.stop()
            except Exception as exc:
                logger.error("Could not stop offboard mode during failsafe: %s", exc)

        # Step 2: command RTL.
        try:
            await self._controller.return_to_launch()
            self.status.handled = True
            logger.critical("Failsafe RTL command issued successfully.")
        except Exception as exc:
            logger.critical(
                "RTL command failed (%s) — attempting Hold as fallback …", exc
            )
            try:
                await self._controller.hold()
                self.status.handled = True
                logger.critical("Fallback Hold command issued.")
            except Exception as hold_exc:
                logger.critical("Hold command also failed: %s", hold_exc)

    def _set_warning(self, reason: str) -> None:
        """Record a WARNING-level condition (non-critical, no action taken)."""
        if self.status.level != FailsafeLevel.CRITICAL:
            logger.warning("SAFETY WARNING: %s", reason)
            self.status = SafetyStatus(level=FailsafeLevel.WARNING, reason=reason)
