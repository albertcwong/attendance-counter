import numpy as np
import pytest
from threading import Thread
from matching.deduplicator import DeduplicationEngine, MatchConfig


def _encoding(seed=None):
    np.random.seed(seed)
    e = np.random.randn(512).astype(np.float64)
    return e / np.linalg.norm(e)


def test_same_encoding_returns_match():
    cfg = MatchConfig(match_threshold=0.35, rejection_threshold=0.2)
    engine = DeduplicationEngine(cfg)
    enc = _encoding(42)
    assert engine.process_encodings([enc]) == 1
    assert engine.process_encodings([enc]) == 0
    assert engine.unique_count == 1


def test_different_encodings_no_match():
    cfg = MatchConfig(match_threshold=0.35, rejection_threshold=0.2)
    engine = DeduplicationEngine(cfg)
    enc1, enc2 = _encoding(1), _encoding(2)
    assert engine.process_encodings([enc1]) == 1
    assert engine.process_encodings([enc2]) == 1
    assert engine.unique_count == 2


def test_cosine_similarity_boundary():
    cfg = MatchConfig(match_threshold=0.35, rejection_threshold=0.2)
    engine = DeduplicationEngine(cfg)
    base = np.zeros(512)
    base[0] = 1.0
    other = np.zeros(512)
    other[0], other[1] = 0.35, np.sqrt(1 - 0.35**2)
    other = other / np.linalg.norm(other)
    assert engine.process_encodings([base]) == 1
    assert engine.process_encodings([other]) == 0
    assert engine.unique_count == 1


def test_clearly_different_is_new_face():
    cfg = MatchConfig(match_threshold=0.35, rejection_threshold=0.2)
    engine = DeduplicationEngine(cfg)
    base = np.zeros(512)
    base[0] = 1.0
    other = np.zeros(512)
    other[1] = 1.0
    assert engine.process_encodings([base]) == 1
    assert engine.process_encodings([other]) == 1
    assert engine.unique_count == 2


def test_reset_clears_state():
    cfg = MatchConfig()
    engine = DeduplicationEngine(cfg)
    engine.process_encodings([_encoding(1)])
    engine.reset()
    assert engine.unique_count == 0
    engine.process_encodings([_encoding(1)])
    assert engine.unique_count == 1


def test_confidence_report():
    cfg = MatchConfig()
    engine = DeduplicationEngine(cfg)
    enc = _encoding(1)
    engine.process_encodings([enc, enc, enc])
    report = engine.get_confidence_report()
    assert report["confirmed_unique_faces"] == 1
    assert report["total_detections"] == 3
    assert report["avg_detections_per_person"] == 3.0
    assert report["single_detection_faces"] == 0


def test_confidence_report_empty():
    engine = DeduplicationEngine(MatchConfig())
    report = engine.get_confidence_report()
    assert report["confirmed_unique_faces"] == 0
    assert report["total_detections"] == 0
    assert report["avg_detections_per_person"] == 0


def test_thread_safety():
    cfg = MatchConfig()
    engine = DeduplicationEngine(cfg)
    encodings = [_encoding(i) for i in range(20)]

    def run(start, end):
        for i in range(start, end):
            engine.process_encodings([encodings[i]])

    threads = [
        Thread(target=run, args=(0, 5)),
        Thread(target=run, args=(5, 10)),
        Thread(target=run, args=(10, 15)),
        Thread(target=run, args=(15, 20)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert engine.unique_count == 20
