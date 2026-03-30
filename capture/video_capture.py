"""Webcam video capture — feeds VideoFrame objects into raw_video_queue."""

import logging
import time

import cv2

from utils.sync import VideoFrame, raw_video_queue, shutdown_event

logger = logging.getLogger(__name__)


class VideoCapture:
    """Captures frames from a webcam at the configured target FPS."""

    def __init__(self, config):
        self.camera_index: int = config.camera_index
        self.fps_target: int = config.video.fps_target
        self.frame_width: int = config.video.frame_width
        self.frame_height: int = config.video.frame_height
        self._interval: float = 1.0 / self.fps_target

    def run(self) -> None:
        """Run video capture loop. Blocks until shutdown_event is set."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            logger.error(f"Cannot open camera index {self.camera_index}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        cap.set(cv2.CAP_PROP_FPS, self.fps_target)
        logger.info(f"Video capture started (camera={self.camera_index}, fps={self.fps_target})")

        next_frame_time = time.monotonic()
        while not shutdown_event.is_set():
            now = time.monotonic()
            if now < next_frame_time:
                time.sleep(next_frame_time - now)
                continue

            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame — retrying")
                time.sleep(0.1)
                continue

            vf = VideoFrame(frame=frame, timestamp=time.monotonic())
            if not raw_video_queue.full():
                raw_video_queue.put_nowait(vf)
            else:
                logger.debug("raw_video_queue full — dropping frame")

            next_frame_time += self._interval

        cap.release()
        logger.info("Video capture stopped.")
