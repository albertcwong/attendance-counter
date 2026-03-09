import json
import os
import numpy as np
from typing import List, Optional
from dataclasses import dataclass, field
from threading import Lock
import time
import logging

logger = logging.getLogger(__name__)

# #region agent log
def _dbg(msg: str, data: dict):
    path = os.environ.get("DEBUG_DEDUP_LOG")
    if not path:
        return
    try:
        with open(path, "a") as f:
            f.write(json.dumps({"message": msg, "data": data, "timestamp": int(time.time() * 1000)}) + "\n")
    except Exception:
        pass
# #endregion


@dataclass
class MatchConfig:
    match_threshold: float = 0.35
    rejection_threshold: float = 0.20
    provisional_ttl_seconds: float = 10.0
    provisional_min_detections: int = 3
    encoding_dim: int = 512


@dataclass
class KnownFace:
    encoding: np.ndarray
    raw_encodings: List[np.ndarray] = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    detection_count: int = 0

    def update(self, new_encoding: np.ndarray, timestamp: float):
        self.raw_encodings.append(new_encoding)
        self.last_seen = timestamp
        self.detection_count += 1
        avg = np.mean(self.raw_encodings, axis=0)
        self.encoding = avg / np.linalg.norm(avg)
        if len(self.raw_encodings) > 50:
            self.raw_encodings = self.raw_encodings[-50:]


@dataclass
class ProvisionalFace:
    encoding: np.ndarray
    raw_encodings: List[np.ndarray] = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    detection_count: int = 0


class DeduplicationEngine:
    def __init__(self, config: MatchConfig):
        self.config = config
        self._known_faces: List[KnownFace] = []
        self._provisional_faces: List[ProvisionalFace] = []
        self._lock = Lock()

    def process_encodings(self, encodings: List[np.ndarray]) -> int:
        new_count = 0
        current_time = time.time()

        with self._lock:
            self._expire_provisionals(current_time)

            for encoding in encodings:
                encoding = self._normalize(encoding)
                result = self._classify(encoding, current_time)

                if result == "matched_known":
                    pass
                elif result == "matched_provisional":
                    promoted = self._try_promote_provisional(current_time)
                    if promoted:
                        # #region agent log
                        _dbg("promoted_provisional", {"known_count_after": len(self._known_faces)})
                        # #endregion
                        new_count += 1
                elif result == "new":
                    # #region agent log
                    _dbg("added_new_direct", {"known_count_before": len(self._known_faces), "total_after": len(self._known_faces) + 1})
                    # #endregion
                    self._known_faces.append(KnownFace(
                        encoding=encoding,
                        raw_encodings=[encoding.copy()],
                        first_seen=current_time,
                        last_seen=current_time,
                        detection_count=1
                    ))
                    new_count += 1
                elif result == "uncertain":
                    self._provisional_faces.append(ProvisionalFace(
                        encoding=encoding.copy(),
                        raw_encodings=[encoding.copy()],
                        first_seen=current_time,
                        last_seen=current_time,
                        detection_count=1
                    ))

        if new_count > 0:
            logger.info(f"Added {new_count} new face(s). Total: {len(self._known_faces)}")
        return new_count

    def _classify(self, encoding: np.ndarray, current_time: float) -> str:
        best_known_sim, best_known_idx = self._best_match(
            encoding, [kf.encoding for kf in self._known_faces]
        )
        if best_known_sim is not None and best_known_sim >= self.config.match_threshold:
            # #region agent log
            _dbg("matched_known", {"best_sim": round(best_known_sim, 4), "known_count": len(self._known_faces), "prov_count": len(self._provisional_faces)})
            # #endregion
            self._known_faces[best_known_idx].update(encoding, current_time)
            return "matched_known"

        best_prov_sim, best_prov_idx = self._best_match(
            encoding, [pf.encoding for pf in self._provisional_faces]
        )
        if best_prov_sim is not None and best_prov_sim >= self.config.match_threshold:
            # #region agent log
            _dbg("matched_provisional", {"best_sim": round(best_prov_sim, 4), "known_count": len(self._known_faces), "prov_count": len(self._provisional_faces)})
            # #endregion
            pf = self._provisional_faces[best_prov_idx]
            pf.raw_encodings.append(encoding)
            pf.last_seen = current_time
            pf.detection_count += 1
            avg = np.mean(pf.raw_encodings, axis=0)
            pf.encoding = avg / np.linalg.norm(avg)
            return "matched_provisional"

        highest_sim = max(
            s for s in [best_known_sim, best_prov_sim] if s is not None
        ) if any(s is not None for s in [best_known_sim, best_prov_sim]) else None

        if highest_sim is None:
            # #region agent log
            _dbg("new_no_prior", {"known_count": 0, "prov_count": 0})
            # #endregion
            return "new"
        if highest_sim < self.config.rejection_threshold:
            # #region agent log
            _dbg("new_below_reject", {"best_known_sim": round(best_known_sim, 4) if best_known_sim is not None else None, "best_prov_sim": round(best_prov_sim, 4) if best_prov_sim is not None else None, "highest_sim": round(highest_sim, 4), "reject_thresh": self.config.rejection_threshold})
            # #endregion
            return "new"
        # #region agent log
        _dbg("uncertain", {"best_known_sim": round(best_known_sim, 4) if best_known_sim is not None else None, "best_prov_sim": round(best_prov_sim, 4) if best_prov_sim is not None else None, "highest_sim": round(highest_sim, 4), "match_thresh": self.config.match_threshold, "reject_thresh": self.config.rejection_threshold})
        # #endregion
        logger.debug(
            f"Uncertain face. Best similarity: {highest_sim:.4f} "
            f"(match={self.config.match_threshold}, reject={self.config.rejection_threshold})"
        )
        return "uncertain"

    def _try_promote_provisional(self, current_time: float) -> bool:
        for i in range(len(self._provisional_faces) - 1, -1, -1):
            pf = self._provisional_faces[i]
            if pf.detection_count >= self.config.provisional_min_detections:
                self._known_faces.append(KnownFace(
                    encoding=pf.encoding.copy(),
                    raw_encodings=pf.raw_encodings.copy(),
                    first_seen=pf.first_seen,
                    last_seen=current_time,
                    detection_count=pf.detection_count
                ))
                self._provisional_faces.pop(i)
                logger.info(
                    f"Promoted provisional to confirmed (seen {pf.detection_count} times)"
                )
                return True
        return False

    def _expire_provisionals(self, current_time: float):
        self._provisional_faces = [
            pf for pf in self._provisional_faces
            if (current_time - pf.last_seen) < self.config.provisional_ttl_seconds
        ]

    def _best_match(
        self, encoding: np.ndarray, candidates: List[np.ndarray]
    ) -> tuple:
        if not candidates:
            return None, None
        candidate_matrix = np.array(candidates)
        similarities = np.dot(candidate_matrix, encoding)
        best_idx = int(np.argmax(similarities))
        return float(similarities[best_idx]), best_idx

    @staticmethod
    def _normalize(encoding: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(encoding)
        if norm < 1e-10:
            return encoding
        return encoding / norm

    @property
    def unique_count(self) -> int:
        with self._lock:
            return len(self._known_faces)

    @property
    def provisional_count(self) -> int:
        with self._lock:
            return len(self._provisional_faces)

    def get_confidence_report(self) -> dict:
        with self._lock:
            counts = [kf.detection_count for kf in self._known_faces]
            return {
                "confirmed_unique_faces": len(self._known_faces),
                "provisional_faces": len(self._provisional_faces),
                "total_detections": sum(counts),
                "avg_detections_per_person": (
                    sum(counts) / len(counts) if counts else 0
                ),
                "single_detection_faces": sum(1 for c in counts if c == 1),
                "high_confidence_faces": sum(1 for c in counts if c >= 5),
            }

    def reset(self):
        with self._lock:
            self._known_faces.clear()
            self._provisional_faces.clear()
