# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Open Drone — Dockerfile
#
# Lightweight image for running the drone application or its test suite.
# Targets Python 3.11-slim (Debian-based) to keep the image small while
# retaining access to system V4L2 libraries for camera access.
#
# Build:
#   docker build -t opendrone .
#   docker build --target test -t opendrone-test .    # test-only image
#
# Run (SITL / UDP):
#   docker run --rm --network host opendrone --connect udp://:14540
#
# Run with camera device:
#   docker run --rm --network host --device /dev/video0 opendrone
#
# Run tests (no FC / camera needed):
#   docker run --rm opendrone-test
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: base ─────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

# Minimise image layer size and suppress pip output noise.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install only the OS libraries OpenCV needs (no GUI components).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifests first so Docker caches the install layer
# independently from source code changes.
COPY pyproject.toml requirements.txt ./

# Install core runtime dependencies.
RUN pip install -e ".[ai]"

# ── Stage 2: test ──────────────────────────────────────────────────────────────
FROM base AS test

# Install dev/test extras on top of the base layer.
RUN pip install -e ".[dev]"

COPY . .

# Default command runs the test suite.
CMD ["python", "-m", "pytest", "tests/", "-v"]

# ── Stage 3: production ────────────────────────────────────────────────────────
FROM base AS production

COPY . .

# Create runtime directories expected by the application.
RUN mkdir -p logs models

# Run as a non-root user for security.
RUN useradd --no-create-home --shell /bin/false drone
USER drone

# Default entry point — override --connect at runtime.
ENTRYPOINT ["python", "main.py"]
CMD ["--connect", "udp://:14540"]

# The final image is the production stage.
FROM production
