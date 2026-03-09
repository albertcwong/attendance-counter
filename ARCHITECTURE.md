# Church Attendance Counter — Architecture

## 1. System Overview

The system counts unique individuals entering a church service using face detection. A camera captures video at the entrance; faces are detected and converted to 512-dimensional embeddings. The deduplication engine tracks which faces have been seen and increments the count only when a previously unseen person is detected.

**Privacy:** No face images or encodings are persisted. Only aggregate counts and session metadata (date, service name, start/end time) are stored. All biometric data is held in memory and discarded when the session ends.

**Session lifecycle:** Start session → capture frames → detect and deduplicate faces → update count → Stop session → persist final count to SQLite → discard all face data.

## 2. Architecture Diagram

```mermaid
flowchart LR
    subgraph capture [Capture]
        Camera[Camera]
        FrameCapture[Frame Capture]
    end
    subgraph process [Processing]
        FaceAnalyzer[Face Analyzer]
        Dedup[Deduplication Engine]
    end
    subgraph persist [Persistence]
        CountMgr[Count Manager]
        SQLite[(SQLite)]
    end
    subgraph ui [UI]
        Dashboard[Dashboard]
    end
    Camera --> FrameCapture --> FaceAnalyzer --> Dedup
    Dedup --> CountMgr --> SQLite
    CountMgr --> Dashboard
    Dashboard -->|Start/Stop| CountMgr
    Dashboard -->|Poll /api/count every 2s| CountMgr
```

## 3. Component Breakdown

| Component | File | Responsibility |
|-----------|------|----------------|
| Frame Capture | [camera/capture.py](camera/capture.py) | OpenCV VideoCapture; configurable FPS (5), resolution (1280x720), warmup |
| Face Analyzer | [detection/analyzer.py](detection/analyzer.py) | Insightface buffalo_l model; detects faces, produces 512-d L2-normalized embeddings |
| Deduplication Engine | [matching/deduplicator.py](matching/deduplicator.py) | Cosine similarity matching; running average per face; provisional buffer |
| Pipeline | [pipeline/processor.py](pipeline/processor.py) | Orchestrates capture → analyze → deduplicate; throttles via process_every_n_frames |
| Storage | [storage/database.py](storage/database.py) | SQLite sessions table; start_session, update_count, end_session |
| Web | [web/app.py](web/app.py) | Flask; Start/Stop session; /api/count polled every 2s |

## 4. Deduplication Logic (Core)

The deduplication engine classifies each face encoding into one of four outcomes:

| Outcome | Condition | Action |
|---------|-----------|--------|
| **matched_known** | Cosine similarity ≥ match_threshold (0.35) to a confirmed face | Update running average; no count change |
| **matched_provisional** | Cosine similarity ≥ match_threshold to a provisional face | Update provisional; promote to confirmed if seen ≥ 3 times |
| **new** | No known/provisional faces, or similarity < rejection_threshold (0.20) | Add directly to known; count +1 |
| **uncertain** | Similarity between rejection_threshold and match_threshold | Add to provisional buffer; expires after 10s unseen |

```mermaid
flowchart TD
    Encoding[New Encoding] --> BestKnown[Best match vs known faces]
    BestKnown -->|sim >= 0.35| MatchedKnown[matched_known]
    MatchedKnown --> UpdateKnown[Update running average]
    BestKnown -->|sim < 0.35| BestProv[Best match vs provisional]
    BestProv -->|sim >= 0.35| MatchedProv[matched_provisional]
    MatchedProv --> UpdateProv[Update provisional]
    UpdateProv --> Promote{detections >= 3?}
    Promote -->|yes| CountPlus[Count +1]
    Promote -->|no| NoChange[No count change]
    BestProv -->|sim < 0.35| Highest[Highest sim overall]
    Highest -->|sim < 0.20 or none| New[new]
    New --> CountPlus
    Highest -->|0.20 <= sim < 0.35| Uncertain[uncertain]
    Uncertain --> Provisional[Add to provisional buffer]
```

## 5. Running Average

Each confirmed face (`KnownFace`) maintains a running average of all encodings observed for that person:

- **raw_encodings**: List of all embeddings seen for this face
- **encoding**: L2-normalized mean of raw_encodings
- Capped at 50 encodings to limit memory growth

This improves stability across angle, lighting, and expression variation. A face captured at an odd angle on first detection will still match when seen from a better angle, because the stored representation converges toward a robust average.

## 6. Configuration Reference

From [config/default.yaml](config/default.yaml):

| Section | Key | Default | Notes |
|---------|-----|---------|------|
| camera | camera_index | 0 | 0 = default device; use 1, 2, etc. for USB cameras |
| camera | frame_width, frame_height | 1280, 720 | Resolution for capture |
| camera | target_fps | 5 | Frames per second; 5 is sufficient for walking speed |
| camera | warmup_seconds | 2.0 | Allows auto-exposure to stabilize |
| analyzer | detection_size | [640, 640] | Input size for face detection |
| analyzer | det_score_threshold | 0.5 | Minimum detection confidence to include a face |
| matching | match_threshold | 0.35 | Cosine sim ≥ this = same person |
| matching | rejection_threshold | 0.20 | Cosine sim < this = definitely new |
| matching | provisional_ttl_seconds | 10.0 | Uncertain faces expire after this many seconds unseen |
| matching | provisional_min_detections | 3 | Must be seen this many times to be promoted from provisional |
| pipeline | process_every_n_frames | 3 | Skip frames for CPU; at 5 FPS, process ~every 0.6s |
| pipeline | display_video | true | OpenCV window (standalone only; false in web mode) |

## 7. Modes and Entry Points

**Web mode** (`uv run python main.py --mode web`):
- Flask dashboard serves the UI
- Start Session launches the pipeline in a background thread
- `display_video=False` — cv2.imshow requires the main thread; web runs the pipeline in a worker
- Dashboard polls `/api/count` every 2 seconds for live count

**Standalone mode** (`uv run python main.py --mode standalone`):
- Pipeline runs in the foreground
- `display_video` from config; OpenCV window shows live feed with bounding boxes
- Session starts immediately; Ctrl+C or stop ends it

**macOS camera:** `OPENCV_AVFOUNDATION_SKIP_AUTH=1` is set at startup so the camera can open from worker threads. Grant camera permission in System Settings → Privacy & Security → Camera before starting a session.

## 8. Data Flow Summary

Each frame flows through: **Camera** → **Frame Capture** (OpenCV) → **Face Analyzer** (Insightface buffalo_l: detect faces, extract 512-d L2-normalized embeddings) → **Deduplication Engine** (classify as known/provisional/new/uncertain via cosine similarity; update running averages; promote provisionals when seen 3+ times) → **Count Manager** (unique_count = len(known_faces)) → **SQLite** (update_count on change; end_session with final count on stop). The dashboard polls the count and displays it; no face data leaves the process.
