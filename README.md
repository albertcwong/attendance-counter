# Church Attendance Counter

Face-based attendance counting for church services. Detects and deduplicates faces entering the service, records unique count per session, and discards all biometric data when the session ends.

## Installation

```bash
uv sync
```

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`). Uses insightface + ONNX Runtime—no compilation, works on Python 3.10+ including 3.14.

**macOS camera**: Grant camera permission in System Settings → Privacy & Security → Camera for the app that runs the script (Cursor, Terminal, or iTerm). If the built-in camera is not found from Cursor's terminal, try running `list-cameras` from the system Terminal app. Use `--verbose` to see OpenCV errors per index.

## Usage

**List cameras** (discover device indices and names):
```bash
uv run python main.py list-cameras
```

**Web dashboard** (default):
```bash
uv run python main.py run --mode web
```
On macOS, port 5000 may be in use by AirPlay; set `web.port: 5001` in config if needed.

**Standalone** (display window):
```bash
uv run python main.py run --mode standalone --service-name "9:00 AM Service"
```

**Camera selection** (overrides config):
```bash
uv run python main.py run --camera-index 1 --mode web
uv run python main.py run --camera-name "Logitech" --mode standalone
```

## Configuration

Edit `config/default.yaml` for camera, analyzer, and matching parameters. See [docs/architecture.md](docs/architecture.md) for full configuration reference.

## Documentation

- [Architecture](docs/architecture.md) — Components, deduplication logic, data flow
- [Debugging](docs/debugging.md) — Duplicate counts, camera issues, tuning Set `camera.camera_name` (e.g. `"Logitech"`) to match by name instead of index. Matching uses cosine similarity: `match_threshold` (default 0.35) = same person, `rejection_threshold` (default 0.20) = definitely new. Run with `LOG_LEVEL=DEBUG` to tune thresholds.

## Testing

```bash
uv run pytest tests/ -v
```
Deduplicator and database tests run without insightface. Analyzer and pipeline integration tests require insightface (downloads models on first run).

## Privacy

- No face images saved to disk
- Face encodings held only in memory, cleared when session ends
- SQLite stores only counts and timestamps
