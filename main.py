"""
main.py
-------
Entry point for the AI-Assisted Remote Drone application.

Orchestrates all subsystems in a single asyncio event loop:
  1. Configuration loading and logging setup.
  2. Drone connection, arming, and takeoff.
  3. Telemetry monitoring and safety failsafe watchdog.
  4. Async camera capture pipeline.
  5. Object detection on each frame.
  6. PID-based visual tracking → offboard body-frame velocity commands.
  7. Graceful shutdown on SIGINT / SIGTERM or a critical safety event.

Usage
-----
    python main.py --connect udpin://0.0.0.0:14540
    python main.py --connect serial:///dev/ttyUSB0:57600 --config config.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import sys
from typing import Optional

import yaml

from src.drone.controller import DroneController
from src.drone.offboard import OffboardController
from src.drone.telemetry import TelemetryMonitor
from src.safety.failsafe import FailsafeLevel, SafetyMonitor
from src.tracking.tracker import VisualTracker
from src.vision.camera import CameraCapture
from src.vision.detector import build_detector
from src.web.dashboard import DashboardServer

# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------


def load_config(path: str) -> dict:
    """Load and return the YAML configuration file."""
    with open(path) as fh:
        return yaml.safe_load(fh)


def setup_logging(cfg: dict) -> None:
    """Configure the Python logging subsystem from the config mapping."""
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    fmt = log_cfg.get("format", "%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    log_file = log_cfg.get("file", "logs/drone.log")

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    try:
        handlers.append(logging.FileHandler(log_file))
    except OSError as exc:
        print(f"[WARNING] Could not open log file '{log_file}': {exc}", file=sys.stderr)

    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)


# ---------------------------------------------------------------------------
# Main application coroutine
# ---------------------------------------------------------------------------


async def run(config: dict, connection_override: Optional[str] = None) -> None:
    """
    Build all subsystems, connect to the drone, run the tracking loop,
    and cleanly shut down on signal or critical safety event.
    """
    log = logging.getLogger("main")

    # ── Unpack config sections ────────────────────────────────────────────────
    drone_cfg = config["drone"]
    telem_cfg = config["telemetry"]
    offboard_cfg = config["offboard"]
    camera_cfg = config["camera"]
    detect_cfg = config["detection"]
    track_cfg = config["tracking"]
    pid_cfg = track_cfg["pid"]

    address = connection_override or drone_cfg["connection_address"]

    # ── Instantiate subsystems ────────────────────────────────────────────────
    controller = DroneController(
        connection_address=address,
        connection_timeout=drone_cfg["connection_timeout"],
    )

    telemetry_monitor = TelemetryMonitor(
        drone=controller.drone,
        battery_warning=telem_cfg["battery_warning_level"],
        battery_critical=telem_cfg["battery_critical_level"],
        stale_timeout=telem_cfg["telemetry_timeout"],
    )

    offboard = OffboardController(
        drone=controller.drone,
        velocity_limit=offboard_cfg["velocity_limit"],
        yaw_rate_limit=offboard_cfg["yaw_rate_limit"],
        heartbeat_interval=offboard_cfg["heartbeat_interval"],
    )

    safety = SafetyMonitor(
        controller=controller,
        offboard=offboard,
        telemetry=telemetry_monitor,
        battery_warning_level=telem_cfg["battery_warning_level"],
        battery_critical_level=telem_cfg["battery_critical_level"],
        stale_timeout_s=telem_cfg["telemetry_timeout"],
        min_gps_fix_type=telem_cfg["gps_min_fix_type"],
    )

    detector = build_detector(
        model_path=detect_cfg["model_path"],
        confidence_threshold=detect_cfg["confidence_threshold"],
        nms_threshold=detect_cfg["nms_threshold"],
        target_class=detect_cfg["target_class"],
        use_placeholder=detect_cfg["use_placeholder"],
    )

    tracker = VisualTracker(
        pid_x_params=pid_cfg["x"],
        pid_y_params=pid_cfg["y"],
        pid_z_params=pid_cfg["z"],
        target_area_ratio=track_cfg["target_area_ratio"],
        max_yaw_rate_deg_s=track_cfg["max_yaw_rate_deg_s"],
        max_vertical_vel=track_cfg["max_vertical_vel"],
        max_forward_vel=track_cfg["max_forward_vel"],
        dead_zone_pixels=track_cfg["dead_zone_pixels"],
    )

    web_cfg = config.get("dashboard", {})
    dashboard = DashboardServer(
        host=web_cfg.get("host", "0.0.0.0"),
        port=web_cfg.get("port", 8765),
    )
    dashboard.start()

    # ── Graceful shutdown via OS signals ─────────────────────────────────────
    shutdown_event = asyncio.Event()
    main_task = asyncio.current_task()

    def _on_signal(*_: object) -> None:
        log.info("Shutdown signal received.")
        shutdown_event.set()
        if main_task is not None:
            main_task.cancel()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _on_signal)

    # ── Dashboard telemetry push — starts immediately so page shows status ───
    async def _push_telemetry() -> None:
        """Push telemetry to the dashboard at 2 Hz regardless of camera state."""
        while not shutdown_event.is_set():
            dashboard.update(telemetry_monitor.snapshot)
            await asyncio.sleep(0.5)

    telemetry_task: Optional[asyncio.Task] = None
    should_rtl = False

    try:
        telemetry_task = asyncio.create_task(_push_telemetry())

        # ── Connect, arm, take off ────────────────────────────────────────────
        await controller.connect()
        telemetry_monitor.start()
        safety.start()

        await controller.arm()
        await controller.takeoff(altitude_m=drone_cfg["takeoff_altitude"])
        should_rtl = True

        # Give the drone time to climb to the target altitude.
        log.info("Climbing to %.1f m — waiting 5 s …", drone_cfg["takeoff_altitude"])
        await asyncio.sleep(5)

        await offboard.start()
        log.info("Offboard active. Entering tracking loop.")

        # ── Camera / detection / tracking loop ───────────────────────────────
        target_class = detect_cfg["target_class"]

        async with CameraCapture(
            device_id=camera_cfg["device_id"],
            frame_width=camera_cfg["frame_width"],
            frame_height=camera_cfg["frame_height"],
            fps=camera_cfg["fps"],
        ) as camera:
            frame_w, frame_h = camera.frame_size
            log.info("Camera ready: %dx%d", frame_w, frame_h)

            async for frame, _ts in camera.frames():
                # ── Abort conditions ─────────────────────────────────────────
                if shutdown_event.is_set():
                    log.info("Shutdown requested — exiting tracking loop.")
                    break

                if safety.status.level == FailsafeLevel.CRITICAL:
                    log.critical("Critical safety condition — exiting tracking loop.")
                    break

                # ── Object detection ─────────────────────────────────────────
                detections = detector.detect(frame, target_class=target_class)

                if detections:
                    # Track the highest-confidence detection.
                    best = max(detections, key=lambda d: d.confidence)
                    cmd = tracker.compute(
                        detection=best,
                        frame_width=frame_w,
                        frame_height=frame_h,
                    )
                    log.debug(
                        "Tracking %s (conf=%.2f) | cmd: fwd=%.2f  down=%.2f  yaw=%.1f°/s",
                        best.class_name,
                        best.confidence,
                        cmd.forward_m_s,
                        cmd.down_m_s,
                        cmd.yaw_speed_deg_s,
                    )
                else:
                    # No target — hover and reset PID state.
                    tracker.reset()
                    cmd = tracker.no_target_command()

                # ── Send velocity command ─────────────────────────────────────
                await offboard.send_velocity_body(
                    forward_m_s=cmd.forward_m_s,
                    right_m_s=cmd.right_m_s,
                    down_m_s=cmd.down_m_s,
                    yaw_speed_deg_s=cmd.yaw_speed_deg_s,
                )

    except asyncio.CancelledError:
        log.info("Shutdown requested — cancelling active operation.")

    finally:
        # ── Shutdown sequence ─────────────────────────────────────────────────
        log.info("Shutting down subsystems …")

        if telemetry_task is not None:
            telemetry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await telemetry_task

        dashboard.stop()
        safety.stop()
        telemetry_monitor.stop()

        if offboard.is_active:
            await offboard.stop()

        # Only command RTL if the app got far enough to take off and no
        # critical event already handled it.
        if should_rtl and safety.status.level != FailsafeLevel.CRITICAL:
            await controller.return_to_launch()

        controller.close()
        log.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Assisted Remote Drone Controller",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--connect",
        type=str,
        default=None,
        metavar="URI",
        help=(
            "MAVLink connection string (overrides config.yaml). "
            "Examples: udpin://0.0.0.0:14540  serial:///dev/ttyUSB0:57600  tcp://192.168.1.10:5760"
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        metavar="PATH",
        help="Path to the YAML configuration file.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    setup_logging(config)

    try:
        asyncio.run(run(config, connection_override=args.connect))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logging.getLogger("main").exception("Unhandled exception: %s", exc)
        sys.exit(1)
