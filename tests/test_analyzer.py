import os
import pytest

insightface = pytest.importorskip("insightface")
import cv2
import numpy as np
from detection.analyzer import FaceAnalyzer, AnalyzerConfig


@pytest.fixture
def fixtures_dir():
    return os.path.join(os.path.dirname(__file__), "fixtures")


def test_analyzer_returns_empty_for_no_face():
    cfg = AnalyzerConfig()
    analyzer = FaceAnalyzer(cfg)
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    faces = analyzer.analyze_frame(frame)
    assert faces == []


def test_analyzer_detects_face(fixtures_dir):
    img_path = os.path.join(fixtures_dir, "obama.jpg")
    if not os.path.exists(img_path):
        pytest.skip("Test image not found")
    frame = cv2.imread(img_path)
    if frame is None:
        pytest.skip("Could not load test image")
    analyzer = FaceAnalyzer(AnalyzerConfig())
    faces = analyzer.analyze_frame(frame)
    assert len(faces) >= 1
    f = faces[0]
    assert len(f.bbox) == 4
    assert f.encoding.shape == (512,)
    assert f.det_score >= 0.5


def test_det_score_threshold_filter(fixtures_dir):
    img_path = os.path.join(fixtures_dir, "obama.jpg")
    if not os.path.exists(img_path):
        pytest.skip("Test image not found")
    frame = cv2.imread(img_path)
    if frame is None:
        pytest.skip("Could not load test image")
    analyzer = FaceAnalyzer(AnalyzerConfig(det_score_threshold=1.0))
    faces = analyzer.analyze_frame(frame)
    assert len(faces) == 0
