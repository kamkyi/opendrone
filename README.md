# AI-Assisted Remote Drone Application

An open-source, production-ready framework for remote drone operations enhanced by edge AI. This repository bridges high-level AI decision-making (computer vision, object tracking, and path-planning) with low-level flight control mechanics using **MAVSDK**, **PX4/ArduPilot**, and optionally **ROS 2**.

---

## Features

- **Asynchronous Flight Control:** Built on Python's `asyncio` and `MAVSDK-Python` for non-blocking telemetry monitoring and command execution.
- **Edge AI Integration:** Ready-to-use hooks for running lightweight object detection (YOLOv8 via Ultralytics) directly on onboard companion computers (NVIDIA Jetson, Raspberry Pi 5, etc.).
- **Autonomous Tracking:** Closed-loop vision processing that translates pixel coordinates into real-time offboard body-frame velocity + yaw-rate adjustments.
- **Safety Failsafes:** Automated fallback routines to Return-To-Launch (RTL) or Hold in the event of telemetry timeouts or critical battery levels.
- **Placeholder Detector:** Runs full tracking logic without a real ML model — ideal for SITL simulation and CI testing.

---

## System Architecture

```
+-----------------------------------------------------------------------------------+
|                               THE REMOTE DRONE                                    |
|                                                                                   |
|  +-----------------------------+                +------------------------------+  |
|  |     FLIGHT CONTROLLER       |                |      COMPANION COMPUTER      |  |
|  |     (Pixhawk Hardware)      |    MAVLink     | (NVIDIA Jetson / Pi 5 / etc) |  |
|  |                             |<-------------->|                              |  |
|  |     PX4 or ArduPilot        |  (USB/Serial)  |  Runs: MAVSDK-Python         |  |
|  |    (Handles low-level       |                |  AI Models: YOLOv8 Tracking  |  |
|  |   physics & actuation)      |                |  (Processes camera streams)  |  |
|  +-----------------------------+                +------------------------------+  |
+-----------------------------------------------------------------------------------+
                    ^
                    | 4G / 5G / Wi-Fi  (MAVLink over TCP/UDP)
                    v
         +------------------------------+
         |    GROUND CONTROL STATION    |
         |   (QGroundControl / Custom)  |
         +------------------------------+
```

### Module Layout

```
open-drone/
├── main.py                  # Entry point — orchestrates all subsystems
├── config.yaml              # All runtime parameters (connection, PID, camera, etc.)
├── src/
│   ├── drone/
│   │   ├── controller.py    # MAVSDK connection; arm/disarm/takeoff/land/RTL/hold
│   │   ├── telemetry.py     # Async telemetry streams; battery/GPS/position snapshot
│   │   └── offboard.py      # Offboard body-frame + NED velocity control + heartbeat
│   ├── vision/
│   │   ├── camera.py        # Async OpenCV camera capture pipeline
│   │   └── detector.py      # YOLOv8 detector + PlaceholderDetector factory
│   ├── tracking/
│   │   └── tracker.py       # PID controller; pixel→velocity command mapping
│   └── safety/
│       └── failsafe.py      # Safety monitor; RTL/Hold on battery/telemetry events
└── tests/                   # pytest unit tests for each subsystem
```

---

## Prerequisites & Installation

### Requirements

- Python **3.10+**
- A PX4 or ArduPilot flight controller **or** a SITL simulator

### Clone & Install With Poetry

```bash
git clone https://github.com/kamkyi/opendrone.git
cd opendrone

# Install Poetry once if you do not already have it
curl -sSL https://install.python-poetry.org | python3 -

# Install runtime and development dependencies
poetry install --with dev

# Optional: include YOLOv8 / Ultralytics support
poetry install --with dev --extras ai
```

### Download a YOLOv8 Model (optional)

```bash
mkdir -p models
# nano model — fast, runs on edge hardware
poetry run python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export()"
mv yolov8n.pt models/
```

If no model is present, the application automatically falls back to the built-in **PlaceholderDetector** (synthetic detections near the frame centre), which is sufficient for SITL testing.

---

## Quick Start — SITL Simulation

You can safely test the full AI pipeline using a Software In The Loop (SITL) simulator.

**1. Launch PX4 SITL (Gazebo):**

```bash
# In your PX4-Autopilot directory
make px4_sitl gazebo-classic
```

**2. Run the AI Pilot:**

```bash
poetry run python main.py --connect udp://:14540
```

**3. Override any config value at runtime:**

```bash
poetry run python main.py --connect udp://:14540 --config config.yaml
```

---

## Configuration

All parameters live in `config.yaml`. Key sections:

| Section          | Key                      | Description                                        |
| ---------------- | ------------------------ | -------------------------------------------------- |
| `drone`          | `connection_address`     | MAVLink URI (UDP, serial, TCP)                     |
| `drone`          | `takeoff_altitude`       | Target altitude in metres                          |
| `telemetry`      | `battery_critical_level` | Fractional level that triggers RTL (e.g. `0.15`)   |
| `detection`      | `target_class`           | COCO class name to track (e.g. `"person"`)         |
| `detection`      | `use_placeholder`        | `true` to use synthetic detections without a model |
| `tracking.pid.x` | `kp/ki/kd`               | Yaw-rate PID gains (pixels → deg/s)                |
| `tracking.pid.y` | `kp/ki/kd`               | Altitude PID gains (pixels → m/s)                  |
| `tracking.pid.z` | `kp/ki/kd`               | Forward-distance PID gains (area ratio → m/s)      |

---

## Core Safety Failsafes

Safety is paramount in autonomous aviation. This codebase enforces:

| Condition          | Threshold             | Response                                |
| ------------------ | --------------------- | --------------------------------------- |
| Telemetry stale    | > 3 s without update  | Immediate RTL                           |
| Critical battery   | < 15% remaining       | Immediate RTL                           |
| Low battery        | < 20% remaining       | Warning logged                          |
| GPS degraded       | Fix type < 3 (3D Fix) | Warning logged                          |
| Manual RC override | Mode switch on stick  | PX4 relinquishes offboard automatically |

---

## Running Tests

```bash
poetry run pytest tests/ -v
```

---

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for bugs, performance optimisations, or new model integrations.

**License:** MIT
