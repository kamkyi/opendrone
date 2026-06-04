"""
src/vision/camera.py
--------------------
Asynchronous camera frame provider backed by OpenCV VideoCapture.

Wraps cv2.VideoCapture inside an async generator so that every consumer in
the asyncio event loop can ``async for frame, ts in camera.frames()`` without
blocking the event loop — all blocking I/O runs in a thread-pool worker via
``asyncio.to_thread``.

Supports both integer device indices (webcam / V4L2) and full pipeline
strings (GStreamer, RTSP, etc.).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Type alias: a captured frame together with a monotonic timestamp.
Frame = Tuple[np.ndarray, float]


class CameraCapture:
    """
    Async frame provider backed by ``cv2.VideoCapture``.

    Parameters
    ----------
    device_id : int | str
        Camera index (``int``) or a GStreamer / V4L2 pipeline string.
    frame_width : int
        Requested capture width in pixels.
    frame_height : int
        Requested capture height in pixels.
    fps : float
        Target frame rate.  The generator yields at most this many frames
        per second; it does not insert artificial frames to *reach* this rate.

    Usage
    -----
    >>> async with CameraCapture(device_id=0) as cam:
    ...     async for frame, ts in cam.frames():
    ...         process(frame)
    """

    def __init__(
        self,
        device_id: int | str = 0,
        frame_width: int = 1280,
        frame_height: int = 720,
        fps: float = 30.0,
    ) -> None:
        self._device_id = device_id
        self._frame_width = frame_width
        self._frame_height = frame_height
        self._fps = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "CameraCapture":
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Open / close
    # ------------------------------------------------------------------

    async def open(self) -> None:
        """
        Open the camera device.

        The underlying ``cv2.VideoCapture`` constructor is blocking; it is
        executed in a thread pool to avoid stalling the event loop.

        Raises
        ------
        RuntimeError
            If the device cannot be opened (missing driver, wrong index, etc.).
        """
        logger.info("Opening camera: %s", self._device_id)

        def _do_open() -> cv2.VideoCapture:
            cap = cv2.VideoCapture(self._device_id)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._frame_height)
            cap.set(cv2.CAP_PROP_FPS, self._fps)
            return cap

        self._cap = await asyncio.to_thread(_do_open)

        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera device: {self._device_id!r}")

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            "Camera opened: %dx%d @ %.1f fps (requested %dx%d @ %.1f).",
            actual_w,
            actual_h,
            actual_fps,
            self._frame_width,
            self._frame_height,
            self._fps,
        )
        self._running = True

    def close(self) -> None:
        """Release the camera device and stop the frame generator."""
        self._running = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("Camera released.")

    # ------------------------------------------------------------------
    # Frame generator
    # ------------------------------------------------------------------

    async def frames(self) -> AsyncGenerator[Frame, None]:
        """
        Async generator that yields ``(frame, timestamp)`` tuples.

        ``frame``     — BGR ``numpy.ndarray`` of shape ``(H, W, 3)``.
        ``timestamp`` — ``time.monotonic()`` seconds at capture time.

        The ``cv2.VideoCapture.read()`` call is offloaded to a thread-pool
        worker on every iteration so the event loop stays responsive.
        Frame rate is throttled to the configured ``fps`` target.

        Raises
        ------
        RuntimeError
            If called before ``open()`` / after ``close()``.
        """
        if self._cap is None or not self._running:
            raise RuntimeError(
                "Camera is not open.  Call open() (or use async-with) first."
            )

        frame_interval = 1.0 / max(self._fps, 1.0)

        while self._running:
            loop_start = time.monotonic()

            ret, frame = await asyncio.to_thread(self._cap.read)

            if not ret or frame is None:
                logger.warning("Frame grab failed — retrying.")
                await asyncio.sleep(0.05)
                continue

            yield frame, time.monotonic()

            # Throttle to target FPS.
            elapsed = time.monotonic() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0.0:
                await asyncio.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Return the actual ``(width, height)`` from the open device."""
        if self._cap is None:
            return (self._frame_width, self._frame_height)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
