import insightface
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from insightface.app import FaceAnalysis


@dataclass
class AnalyzerConfig:
    detection_size: Tuple[int, int] = (640, 640)
    det_score_threshold: float = 0.5


@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]
    encoding: np.ndarray
    det_score: float


class FaceAnalyzer:
    def __init__(self, config: AnalyzerConfig):
        self.config = config
        self._app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )
        self._app.prepare(
            ctx_id=-1,
            det_size=config.detection_size
        )

    def analyze_frame(self, frame: np.ndarray) -> List[DetectedFace]:
        faces = self._app.get(frame)
        results = []
        for face in faces:
            if face.det_score < self.config.det_score_threshold:
                continue
            bbox = tuple(int(v) for v in face.bbox)
            results.append(DetectedFace(
                bbox=bbox,
                encoding=face.embedding,
                det_score=float(face.det_score)
            ))
        return results
