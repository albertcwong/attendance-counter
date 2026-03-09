import cv2
import time
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from camera.capture import FrameCaptureService, CaptureConfig
from detection.analyzer import FaceAnalyzer, AnalyzerConfig
from matching.deduplicator import DeduplicationEngine, MatchConfig

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    capture: CaptureConfig
    analyzer: AnalyzerConfig
    match: MatchConfig
    process_every_n_frames: int = 3
    display_video: bool = True
    log_interval_seconds: float = 30.0


class AttendancePipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.camera = FrameCaptureService(config.capture)
        self.analyzer = FaceAnalyzer(config.analyzer)
        self.dedup = DeduplicationEngine(config.match)
        self._running = False
        self._frame_count = 0
        self._on_count_update: Optional[Callable[[int], None]] = None

    def set_count_callback(self, callback: Callable[[int], None]):
        self._on_count_update = callback

    def process_frame(self, frame):
        """Process a single frame (detect, encode, deduplicate). For testing."""
        self._frame_count += 1
        if self._frame_count % self.config.process_every_n_frames != 0:
            return []

        detected_faces = self.analyzer.analyze_frame(frame)
        encodings = [f.encoding for f in detected_faces]
        bboxes = [f.bbox for f in detected_faces]

        new_faces = self.dedup.process_encodings(encodings)
        if new_faces > 0 and self._on_count_update:
            self._on_count_update(self.dedup.unique_count)
        return bboxes

    def run(self):
        self._running = True
        self.camera.start()
        last_log_time = time.time()
        logger.info("Pipeline started. Model loaded.")

        try:
            while self._running:
                ret, frame = self.camera.read_frame()
                if not ret:
                    logger.warning("Failed to capture frame")
                    continue

                bboxes = self.process_frame(frame)

                if self.config.display_video:
                    self._render_frame(frame, bboxes)

                now = time.time()
                if now - last_log_time >= self.config.log_interval_seconds:
                    report = self.dedup.get_confidence_report()
                    logger.info(f"Status: {report}")
                    last_log_time = now

                time.sleep(1.0 / self.config.capture.target_fps)

        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user")
        finally:
            self.stop()

    def stop(self):
        self._running = False
        self.camera.stop()
        if self.config.display_video:
            cv2.destroyAllWindows()
        logger.info(f"Pipeline stopped. Final count: {self.dedup.unique_count}")

    def _render_frame(self, frame, bboxes):
        for (x1, y1, x2, y2) in bboxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        count_text = f"Count: {self.dedup.unique_count}"
        cv2.putText(
            frame, count_text, (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3
        )
        cv2.imshow("Attendance Counter", frame)
        cv2.waitKey(1)
