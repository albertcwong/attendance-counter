import os
import pytest

insightface = pytest.importorskip("insightface")
import cv2
from camera.capture import CaptureConfig
from detection.analyzer import AnalyzerConfig
from matching.deduplicator import MatchConfig
from pipeline.processor import AttendancePipeline, PipelineConfig


@pytest.fixture
def fixtures_dir():
    return os.path.join(os.path.dirname(__file__), "fixtures")


def _make_pipeline(process_every_n_frames=1):
    cfg = PipelineConfig(
        capture=CaptureConfig(),
        analyzer=AnalyzerConfig(),
        match=MatchConfig(),
        process_every_n_frames=process_every_n_frames,
        display_video=False,
    )
    return AttendancePipeline(cfg)


def test_same_photo_many_times_counts_once(fixtures_dir):
    path = os.path.join(fixtures_dir, "obama.jpg")
    if not os.path.exists(path):
        pytest.skip("Test image not found")
    pipeline = _make_pipeline()
    frame = cv2.imread(path)
    if frame is None:
        pytest.skip("Could not load test image")
    for _ in range(100):
        pipeline.process_frame(frame)
    assert pipeline.dedup.unique_count == 1


def test_different_people_count_separately(fixtures_dir):
    obama = os.path.join(fixtures_dir, "obama.jpg")
    biden = os.path.join(fixtures_dir, "biden.jpg")
    if not os.path.exists(obama) or not os.path.exists(biden):
        pytest.skip("Test images not found")
    pipeline = _make_pipeline()
    for _ in range(2):
        pipeline.process_frame(cv2.imread(obama))
    for _ in range(2):
        pipeline.process_frame(cv2.imread(biden))
    assert pipeline.dedup.unique_count == 2


def test_same_person_multiple_times_counts_once(fixtures_dir):
    path = os.path.join(fixtures_dir, "obama.jpg")
    if not os.path.exists(path):
        pytest.skip("Test image not found")
    pipeline = _make_pipeline()
    frame = cv2.imread(path)
    if frame is None:
        pytest.skip("Could not load test image")
    for _ in range(5):
        pipeline.process_frame(frame)
    assert pipeline.dedup.unique_count == 1
