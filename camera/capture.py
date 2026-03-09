import cv2
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class CaptureConfig:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 5
    warmup_seconds: float = 2.0


class FrameCaptureService:
    def __init__(self, config: CaptureConfig):
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None

    def start(self):
        self._cap = cv2.VideoCapture(self.config.camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        time.sleep(self.config.warmup_seconds)
        if not self._cap.isOpened():
            raise RuntimeError("Failed to open camera")

    def read_frame(self):
        if self._cap is None:
            raise RuntimeError("Camera not started")
        ret, frame = self._cap.read()
        return ret, frame

    def stop(self):
        if self._cap:
            self._cap.release()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
