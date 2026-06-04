"""
tests/test_controller.py
------------------------
Unit tests for DroneController.

MAVSDK's System object is mocked so these tests run without a live flight
controller or SITL simulator.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest

from src.drone.controller import DroneController

# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------


def _make_mock_drone():
    """Return a MagicMock that mimics enough of mavsdk.System for tests."""
    drone = MagicMock()

    # core.connection_state() is an async generator.
    state_connected = MagicMock()
    state_connected.is_connected = True

    async def _connection_states():
        yield state_connected

    drone.core.connection_state = _connection_states

    # telemetry.health() is an async generator.
    health_ok = MagicMock()
    health_ok.is_global_position_ok = True
    health_ok.is_home_position_ok = True

    async def _health_stream():
        yield health_ok

    drone.telemetry.health = _health_stream

    # action methods are coroutines.
    drone.action.arm = AsyncMock()
    drone.action.disarm = AsyncMock()
    drone.action.takeoff = AsyncMock()
    drone.action.land = AsyncMock()
    drone.action.return_to_launch = AsyncMock()
    drone.action.hold = AsyncMock()
    drone.action.set_takeoff_altitude = AsyncMock()
    drone.action.set_maximum_speed = AsyncMock()

    return drone


@pytest.fixture
def mock_drone():
    return _make_mock_drone()


# ---------------------------------------------------------------------------
# Connection tests
# ---------------------------------------------------------------------------


class TestConnect:
    async def test_connect_success(self, mock_drone):
        """connect() sets is_connected=True on a healthy system."""
        ctrl = DroneController(connection_timeout=5.0)

        with patch.object(ctrl, "_drone", mock_drone):
            mock_drone.connect = AsyncMock()
            await ctrl.connect()

        assert ctrl.is_connected is True

    async def test_connect_timeout_raises(self):
        """connect() raises ConnectionError when FC is never discovered."""
        drone = MagicMock()

        # connection_state never yields a connected state.
        async def _never_connected():
            await asyncio.sleep(10)
            # Pragma: unreachable
            yield  # noqa: unreachable

        drone.core.connection_state = _never_connected
        drone.connect = AsyncMock()

        ctrl = DroneController(connection_timeout=0.05)
        with patch.object(ctrl, "_drone", drone):
            with pytest.raises(ConnectionError, match="Could not connect"):
                await ctrl.connect()

    async def test_connect_timeout_during_mavsdk_connect_stops_server(self):
        """connect() cleans up mavsdk_server if MAVSDK connect itself hangs."""
        drone = MagicMock()

        async def _connect_hangs(*args, **kwargs):
            await asyncio.sleep(10)

        drone.connect = AsyncMock(side_effect=_connect_hangs)
        drone._stop_mavsdk_server = MagicMock()

        ctrl = DroneController(connection_timeout=0.05)
        with patch.object(ctrl, "_drone", drone):
            with pytest.raises(ConnectionError, match="Could not connect"):
                await ctrl.connect()

        drone._stop_mavsdk_server.assert_called_once()


# ---------------------------------------------------------------------------
# Arm / disarm tests
# ---------------------------------------------------------------------------


class TestArmDisarm:
    async def test_arm_calls_mavsdk(self, mock_drone):
        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            await ctrl.arm()
        mock_drone.action.arm.assert_awaited_once()

    async def test_disarm_calls_mavsdk(self, mock_drone):
        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            await ctrl.disarm()
        mock_drone.action.disarm.assert_awaited_once()

    async def test_arm_propagates_action_error(self, mock_drone):
        from mavsdk.action import ActionError

        result = MagicMock()
        result.result = "COMMAND_DENIED"
        result.result_str = "Arming denied"
        mock_drone.action.arm.side_effect = ActionError(result, "action.arm")

        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            with pytest.raises(ActionError):
                await ctrl.arm()


# ---------------------------------------------------------------------------
# Flight command tests
# ---------------------------------------------------------------------------


class TestFlightCommands:
    async def test_takeoff_sets_altitude_then_takes_off(self, mock_drone):
        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            await ctrl.takeoff(altitude_m=10.0)

        mock_drone.action.set_takeoff_altitude.assert_awaited_once_with(10.0)
        mock_drone.action.takeoff.assert_awaited_once()

    async def test_land_calls_mavsdk(self, mock_drone):
        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            await ctrl.land()
        mock_drone.action.land.assert_awaited_once()

    async def test_return_to_launch(self, mock_drone):
        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            await ctrl.return_to_launch()
        mock_drone.action.return_to_launch.assert_awaited_once()

    async def test_hold(self, mock_drone):
        ctrl = DroneController()
        with patch.object(ctrl, "_drone", mock_drone):
            await ctrl.hold()
        mock_drone.action.hold.assert_awaited_once()
