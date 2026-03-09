import yaml
from pathlib import Path
from flask import Flask, render_template, jsonify, request
from storage.database import AttendanceDatabase
from threading import Thread

app = Flask(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"


def load_config():
    if app.config.get("APP_CONFIG"):
        return app.config["APP_CONFIG"]
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def make_pipeline_config(cfg):
    from camera.capture import CaptureConfig
    from detection.analyzer import AnalyzerConfig
    from matching.deduplicator import MatchConfig
    from pipeline.processor import PipelineConfig
    det_size = cfg["analyzer"]["detection_size"]
    cam_cfg = cfg["camera"].copy()
    cam_cfg["camera_index"] = app.config.get("CAMERA_INDEX", cam_cfg.get("camera_index", 0))
    cam_cfg.pop("camera_name", None)
    return PipelineConfig(
        capture=CaptureConfig(**cam_cfg),
        analyzer=AnalyzerConfig(
            detection_size=tuple(det_size),
            det_score_threshold=cfg["analyzer"]["det_score_threshold"],
        ),
        match=MatchConfig(
            match_threshold=cfg["matching"]["match_threshold"],
            rejection_threshold=cfg["matching"]["rejection_threshold"],
            provisional_ttl_seconds=cfg["matching"]["provisional_ttl_seconds"],
            provisional_min_detections=cfg["matching"]["provisional_min_detections"],
        ),
        process_every_n_frames=cfg["pipeline"]["process_every_n_frames"],
        display_video=False,  # cv2.imshow requires main thread; web runs pipeline in worker
        log_interval_seconds=cfg["pipeline"]["log_interval_seconds"],
    )


active_pipeline = None
active_session_id = None


@app.route("/")
def index():
    db = AttendanceDatabase(load_config()["storage"]["db_path"])
    sessions = db.get_all_sessions()
    sessions_data = [{
        "date": s.session_date.isoformat(),
        "service": s.service_name,
        "count": s.unique_count,
        "start": s.start_time.isoformat(),
        "end": s.end_time.isoformat() if s.end_time else None,
    } for s in sessions]
    return render_template("index.html", sessions=sessions_data)


@app.route("/api/start", methods=["POST"])
def start_session():
    global active_pipeline, active_session_id

    if active_pipeline is not None:
        return jsonify({"error": "Session already running"}), 400

    cfg = load_config()
    db = AttendanceDatabase(cfg["storage"]["db_path"])
    service_name = request.json.get("service_name", "Sunday Service") if request.json else "Sunday Service"
    active_session_id = db.start_session(service_name)

    from pipeline.processor import AttendancePipeline
    pipeline_config = make_pipeline_config(cfg)
    active_pipeline = AttendancePipeline(pipeline_config)
    active_pipeline.set_count_callback(
        lambda count: db.update_count(active_session_id, count)
    )

    thread = Thread(target=active_pipeline.run, daemon=True)
    thread.start()

    return jsonify({"session_id": active_session_id, "status": "started"})


@app.route("/api/stop", methods=["POST"])
def stop_session():
    global active_pipeline, active_session_id

    if active_pipeline is None:
        return jsonify({"error": "No active session"}), 400

    cfg = load_config()
    db = AttendanceDatabase(cfg["storage"]["db_path"])
    active_pipeline.stop()
    final_count = active_pipeline.dedup.unique_count
    report = active_pipeline.dedup.get_confidence_report()

    db.end_session(active_session_id, final_count, notes=str(report))

    active_pipeline = None
    active_session_id = None

    return jsonify({"final_count": final_count, "report": report})


@app.route("/api/count")
def get_current_count():
    if active_pipeline is None:
        return jsonify({"count": None, "active": False})
    return jsonify({
        "count": active_pipeline.dedup.unique_count,
        "active": True,
        "report": active_pipeline.dedup.get_confidence_report(),
    })


@app.route("/api/history")
def get_history():
    cfg = load_config()
    db = AttendanceDatabase(cfg["storage"]["db_path"])
    sessions = db.get_all_sessions()
    return jsonify([{
        "id": s.id,
        "date": s.session_date.isoformat(),
        "service": s.service_name,
        "count": s.unique_count,
        "start": s.start_time.isoformat(),
        "end": s.end_time.isoformat() if s.end_time else None,
    } for s in sessions])
