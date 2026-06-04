# AI-Assisted Remote Drone Application

An open-source, production-ready framework for remote drone operations enhanced by edge AI. This repository bridges high-level AI decision-making (computer vision, object tracking, and path-planning) with low-level flight control mechanics using **MAVSDK**, **PX4/ArduPilot**, and optionally **ROS 2**.

---

## Table of Contents

1. [Features](#features)
2. [System Architecture](#system-architecture)
3. [How the Pieces Connect](#how-the-pieces-connect)
4. [Installation](#installation)
5. [Option A — SITL Simulation (No Hardware)](#option-a--sitl-simulation-no-hardware)
6. [Option B — Real Drone over USB / Serial](#option-b--real-drone-over-usb--serial)
7. [Option C — Remote Control over Wi-Fi or 4G](#option-c--remote-control-over-wi-fi-or-4g)
8. [Live Browser Dashboard](#live-browser-dashboard)
9. [Connection String Reference](#connection-string-reference)
10. [Configuration](#configuration)
11. [Core Safety Failsafes](#core-safety-failsafes)
12. [Running Tests](#running-tests)
13. [Contributing](#contributing)

---

## Features

- **Asynchronous Flight Control:** Built on Python's `asyncio` and `MAVSDK-Python` for non-blocking telemetry and command execution.
- **Edge AI Integration:** Lightweight object detection (YOLOv8 via Ultralytics) on onboard companion computers (NVIDIA Jetson, Raspberry Pi 5, etc.).
- **Autonomous Tracking:** Closed-loop vision that translates pixel coordinates into real-time offboard body-frame velocity + yaw-rate commands.
- **Safety Failsafes:** Automatic RTL or Hold on telemetry timeout or critical battery.
- **Placeholder Detector:** Full tracking logic without a real ML model — ideal for SITL and CI.

---

## System Architecture

```
╔══════════════════════════════════════════════════════════════════╗
║                        DRONE AIRFRAME                           ║
║                                                                  ║
║  ┌─────────────────────┐  MAVLink  ┌──────────────────────────┐ ║
║  │  FLIGHT CONTROLLER  │◄─────────►│   COMPANION COMPUTER     │ ║
║  │  (Pixhawk / Cube)   │  UART /   │   (Raspberry Pi / Jetson)│ ║
║  │                     │   USB     │                          │ ║
║  │  PX4 or ArduPilot   │           │  ● This Python code      │ ║
║  │  • Motor mixing     │           │  ● YOLOv8 AI detection   │ ║
║  │  • Stabilisation    │           │  ● PID tracking          │ ║
║  │  • GPS hold         │           │  ● Safety failsafe       │ ║
║  └─────────────────────┘           └──────────────────────────┘ ║
╚══════════════════════════════════════════════════════════════════╝
              │
              │  MAVLink over TCP/UDP
              │  (Wi-Fi · 4G/5G · Radio telemetry)
              ▼
  ┌───────────────────────────┐      ┌──────────────────────────┐
  │   YOUR MAC (this repo)    │      │  QGroundControl / Mission│
  │   main.py (SITL mode)     │      │  Planner (monitoring)    │
  └───────────────────────────┘      └──────────────────────────┘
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

## How the Pieces Connect

### Where does `main.py` run?

| Scenario                   | Where `main.py` runs                                                       |
| -------------------------- | -------------------------------------------------------------------------- |
| **SITL (simulation)**      | Your Mac — talks to a fake PX4 drone process on the same machine           |
| **Real drone, tethered**   | Your Mac — USB cable to Pixhawk, or USB to telemetry radio                 |
| **Real drone, autonomous** | Companion computer _on the drone_ (Pi / Jetson) — no Mac needed in flight  |
| **Real drone, remote**     | Companion computer on drone + tunnelled MAVLink back to Mac for monitoring |

### What is the Flight Controller vs Companion Computer?

```
Flight Controller (Pixhawk)          Companion Computer (Pi/Jetson)
══════════════════════════           ══════════════════════════════
Runs PX4 / ArduPilot firmware        Runs Linux + this Python code
Hard real-time (microsecond loops)   Soft real-time (millisecond loops)
Controls ESCs → motors               Sends velocity commands over MAVLink
Reads IMU, barometer, GPS            Reads camera, runs AI model
Cannot run Python                    Cannot directly drive motors
```

**They communicate via MAVLink** — a lightweight binary protocol over UART, USB, or UDP.

---

## Installation

### Requirements

- Python **3.10+**
- A flight controller running PX4 / ArduPilot **or** a SITL simulator

### Clone & Install

```bash
git clone https://github.com/kamkyi/opendrone.git
cd opendrone

# Install Poetry (if not already installed)
curl -sSL https://install.python-poetry.org | python3 -

# Install runtime + dev dependencies
poetry install --with dev

# Optional: include YOLOv8 support
poetry install --with dev --extras ai
```

### Download a YOLOv8 Model (optional)

```bash
mkdir -p models
poetry run python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
mv yolov8n.pt models/
```

If no model file is present the app falls back to **PlaceholderDetector** (synthetic detections), which is enough for SITL testing.

---

## Option A — SITL Simulation (No Hardware)

SITL runs a complete virtual PX4 drone on your Mac. No hardware needed. The full AI pipeline works.

### Step 1 — Install PX4 SITL

```bash
git clone https://github.com/PX4/PX4-Autopilot.git --recursive
cd PX4-Autopilot

# macOS dependencies (once)
brew install cmake ninja ccache

# Build and launch headless SITL (no Gazebo GUI)
make px4_sitl none_iris
```

> **With Gazebo 3D visualisation:**
>
> ```bash
> make px4_sitl gz_x500          # Gazebo (modern)
> make px4_sitl gazebo-classic   # Gazebo classic
> ```

PX4 SITL automatically sends MAVLink UDP packets to `127.0.0.1:14540`.

### Step 2 — Run the AI Pilot

Open a new terminal in the `open-drone` folder:

```bash
poetry run python main.py
# uses udpin://0.0.0.0:14540 from config.yaml by default
```

### Step 3 — Monitor in QGroundControl (optional)

Download [QGroundControl](https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html) and open it — it auto-connects to SITL and shows a live map, telemetry, and attitude display. You can also take manual RC control at any time.

### What to Expect

```
[INFO]  Connecting to flight controller at udpin://0.0.0.0:14540 …
[INFO]  MAVSDK version: v3.15.0
[INFO]  Waiting to discover system on udpin://0.0.0.0:14540...
[INFO]  System discovered — health checks passing
[INFO]  Arming …
[INFO]  Taking off to 5.0 m …
[INFO]  Offboard mode active — tracking loop running
```

---

## Option B — Real Drone over USB / Serial

### Hardware you need

| Component                                                 | Example                                   |
| --------------------------------------------------------- | ----------------------------------------- |
| Flight Controller                                         | Pixhawk 6C, Cube Orange, Holybro Durandal |
| Frame + ESCs + Motors                                     | Any 450mm+ quadcopter frame               |
| Radio RC transmitter                                      | FlySky i6X, FrSky Taranis                 |
| USB cable (for bench testing)                             | USB-A to micro-USB / USB-C                |
| Telemetry radio (optional, for untethered Mac connection) | SiK 915 MHz radios (pair)                 |

### Connect Pixhawk directly to your Mac via USB

```bash
# Plug in USB cable, find the port
ls /dev/tty.usb*
# → /dev/tty.usbmodem01

poetry run python main.py --connect serial:///dev/tty.usbmodem01:57600
```

### Connect via SiK Telemetry Radios (untethered, short range ~1 km)

```
Mac ──USB──► SiK Ground Radio )))  ))) SiK Air Radio ──UART──► Pixhawk (on drone)
```

```bash
# The ground radio appears as a serial port on your Mac
ls /dev/tty.usb*
poetry run python main.py --connect serial:///dev/tty.usbserial-XXXX:57600
```

### Deploy to Companion Computer on the Drone

For fully autonomous flight the companion computer (Pi/Jetson) flies _with_ the drone:

```bash
# On the companion computer (SSH in while on the ground)
git clone https://github.com/kamkyi/opendrone.git
cd opendrone && pip install -e ".[ai]"

# Pixhawk connected to Pi via UART (/dev/ttyAMA0) or USB (/dev/ttyUSB0)
python main.py --connect serial:///dev/ttyAMA0:921600
```

---

## Option C — Remote Control over Wi-Fi or 4G

### Scenario 1 — Same Wi-Fi network (local)

Companion computer on drone connects to your home Wi-Fi. Both Mac and Pi are on the same LAN.

```
Drone (Pi — 192.168.1.50)  ──Wi-Fi──►  Your Mac (192.168.1.10)
```

**On the companion computer** — forward MAVLink to your Mac:

```bash
# mavlink-router bridges serial ↔ UDP
sudo apt install mavlink-router
mavlink-routerd -e 192.168.1.10:14550 /dev/ttyAMA0:921600
```

**On your Mac:**

```bash
poetry run python main.py --connect udpin://0.0.0.0:14550
```

### Scenario 2 — Remote over 4G/5G (anywhere in the world)

Uses a VPN or a MAVLink relay server so your Mac and the drone can reach each other across the internet.

**Option 1 — ZeroTier (simplest)**

```bash
# Install ZeroTier on both Mac and the companion Pi
# Both join the same ZeroTier network → they get private IPs
# e.g. drone Pi gets 10.147.20.5

# On Mac:
poetry run python main.py --connect udpin://0.0.0.0:14550

# On drone Pi:
mavlink-routerd -e <mac-zerotier-ip>:14550 /dev/ttyAMA0:921600
```

**Option 2 — MAVLink2Rest + cloud relay**

```bash
# Drone Pi sends telemetry to a cloud relay server
# Mac subscribes to the relay — no direct IP needed
# See: https://github.com/patrickelectric/mavlink2rest
```

### Scenario 3 — Run `main.py` on the Drone, Monitor from Mac

The most robust setup for real autonomous missions:

```
┌─────────────────────────────────┐
│  DRONE                          │
│  Pi → main.py (AI pilot)        │
│  Pi → mavlink-router            │
│       sends telemetry to Mac    │
└─────────────────────────────────┘
           │ 4G / Wi-Fi
           ▼
┌─────────────────────────────────┐
│  YOUR MAC                       │
│  QGroundControl (monitoring)    │
│  Emergency RTL button if needed │
└─────────────────────────────────┘
```

---

## Connection String Reference

| Scenario                   | Connection String                        |
| -------------------------- | ---------------------------------------- |
| SITL on same Mac           | `udpin://0.0.0.0:14540`                  |
| SITL → QGroundControl port | `udpin://0.0.0.0:14550`                  |
| Pixhawk via USB (Mac)      | `serial:///dev/tty.usbmodem01:57600`     |
| Pixhawk via USB (Linux/Pi) | `serial:///dev/ttyUSB0:57600`            |
| Pixhawk via UART (Pi GPIO) | `serial:///dev/ttyAMA0:921600`           |
| SiK 915 MHz radio (Mac)    | `serial:///dev/tty.usbserial-XXXX:57600` |
| Companion Pi over LAN      | `udpin://0.0.0.0:14550` (Mac listens)    |
| TCP from remote server     | `tcp://relay.example.com:5760`           |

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

| Condition          | Threshold             | Response                                |
| ------------------ | --------------------- | --------------------------------------- |
| Telemetry stale    | > 3 s without update  | Immediate RTL                           |
| Critical battery   | < 15% remaining       | Immediate RTL                           |
| Low battery        | < 20% remaining       | Warning logged                          |
| GPS degraded       | Fix type < 3 (3D Fix) | Warning logged                          |
| Manual RC override | Mode switch on stick  | PX4 relinquishes offboard automatically |

> **Always have a human pilot with RC transmitter ready to take manual control during testing.**

---

## Live Browser Dashboard

The app starts a built-in web dashboard automatically — no extra packages needed.

```
http://localhost:8765
```

**What it shows:**

| Panel       | Details                                                              |
| ----------- | -------------------------------------------------------------------- |
| Live map    | Drone position on OpenStreetMap, updates in real time, trail history |
| Position    | Latitude, Longitude, Altitude (AGL), Heading                         |
| Battery     | Percentage + colour bar (green → amber → red)                        |
| Flight Mode | Current PX4/ArduPilot mode (OFFBOARD, HOLD, RTL, etc.)               |
| GPS         | Fix type (3D Fix / DGPS / RTK) + satellite count                     |
| Velocity    | North / East / Down components in m/s                                |

**No configuration needed** — it starts on port `8765` by default. Change it in `config.yaml`:

```yaml
dashboard:
  host: "0.0.0.0" # 0.0.0.0 = reachable from other devices on your LAN
  port: 8765
```

**Access from another device** (e.g. phone on same Wi-Fi):

```
http://<your-mac-ip>:8765
```

---

## Running Tests

```bash
poetry run pytest tests/ -v
```

---

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for bugs, performance optimisations, or new model integrations.

**License:** MIT
