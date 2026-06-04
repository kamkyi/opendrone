#!/usr/bin/env bash
# scripts/setup_sitl.sh
# ---------------------
# Convenience script to launch a PX4 SITL + Gazebo Classic simulation and
# verify the Python environment is ready for the AI drone application.
#
# Usage:
#   chmod +x scripts/setup_sitl.sh
#   ./scripts/setup_sitl.sh [PX4_AUTOPILOT_PATH]
#
# Prerequisites:
#   - PX4-Autopilot cloned and built (https://docs.px4.io/main/en/dev_setup/dev_env.html)
#   - Python 3.10+ with open-drone dependencies installed
#   - Gazebo Classic installed

set -euo pipefail

PX4_PATH="${1:-$HOME/PX4-Autopilot}"
VENV_PYTHON="${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"
PYTHON="${VENV_PYTHON:-python3}"

print_step() { echo ""; echo "===> $*"; }

# ── 1. Validate PX4-Autopilot path ────────────────────────────────────────────
print_step "Checking PX4-Autopilot at: $PX4_PATH"
if [[ ! -d "$PX4_PATH" ]]; then
    echo "ERROR: PX4-Autopilot not found at '$PX4_PATH'."
    echo "       Clone it with: git clone https://github.com/PX4/PX4-Autopilot.git --recursive"
    echo "       Then re-run: ./scripts/setup_sitl.sh /path/to/PX4-Autopilot"
    exit 1
fi
echo "  Found: $PX4_PATH"

# ── 2. Validate Python environment ────────────────────────────────────────────
print_step "Checking Python environment"
$PYTHON --version
$PYTHON -c "import mavsdk"       && echo "  [OK] mavsdk"      || echo "  [MISSING] mavsdk — run: poetry install"
$PYTHON -c "import cv2"          && echo "  [OK] opencv"      || echo "  [MISSING] opencv — run: poetry install"
$PYTHON -c "import yaml"         && echo "  [OK] PyYAML"      || echo "  [MISSING] PyYAML — run: poetry install"
$PYTHON -c "import ultralytics"  && echo "  [OK] ultralytics" || echo "  [OPTIONAL] ultralytics not found — PlaceholderDetector will be used"

# ── 3. Ensure log and model directories exist ──────────────────────────────────
print_step "Creating runtime directories"
mkdir -p logs models
echo "  logs/ and models/ ready."

# ── 4. Launch PX4 SITL (Gazebo Classic) in the background ─────────────────────
print_step "Launching PX4 SITL (Gazebo Classic)"
echo "  This opens a new terminal window.  Close it to stop the simulation."
echo "  Waiting 15 s for Gazebo to initialise before starting the drone app …"

# Open Gazebo in a new terminal if running interactively.
if command -v gnome-terminal &>/dev/null; then
    gnome-terminal -- bash -c "cd '$PX4_PATH' && make px4_sitl gazebo-classic; exec bash"
elif command -v xterm &>/dev/null; then
    xterm -e "cd '$PX4_PATH' && make px4_sitl gazebo-classic" &
else
    echo ""
    echo "  *** Open a SEPARATE terminal and run: ***"
    echo "      cd $PX4_PATH && make px4_sitl gazebo-classic"
    echo ""
    read -r -p "  Press ENTER once Gazebo is running …"
fi

sleep 15

# ── 5. Run the AI drone application ───────────────────────────────────────────
print_step "Starting the AI Drone application"
echo "  Connecting to SITL at udpin://0.0.0.0:14540"
  echo "  Press Ctrl-C to stop."
  echo ""
$PYTHON main.py --connect udpin://0.0.0.0:14540
