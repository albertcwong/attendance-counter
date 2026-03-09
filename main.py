import os
import argparse
import yaml
import logging
from typing import Optional

# Skip in-app auth prompt; use system permission (grant in System Settings → Camera).
# Required for camera to open from background threads (web mode).
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_camera_index(cfg: dict, camera_index_arg: Optional[int], camera_name_arg: Optional[str]) -> int:
    """Priority: --camera-index > --camera-name > config camera_name > config camera_index."""
    from camera.discovery import find_camera_by_name

    if camera_index_arg is not None:
        return camera_index_arg
    if camera_name_arg is not None:
        idx = find_camera_by_name(camera_name_arg)
        if idx is None:
            raise ValueError(f"No camera found matching '{camera_name_arg}'. Run 'list-cameras' to see devices.")
        logger.info(f"Resolved camera name '{camera_name_arg}' to index {idx}")
        return idx
    cam_cfg = cfg.get("camera", {})
    if cam_cfg.get("camera_name"):
        idx = find_camera_by_name(cam_cfg["camera_name"])
        if idx is None:
            raise ValueError(f"No camera found matching '{cam_cfg['camera_name']}' from config.")
        logger.info(f"Resolved config camera_name '{cam_cfg['camera_name']}' to index {idx}")
        return idx
    return cam_cfg.get("camera_index", 0)


def cmd_list_cameras(args):
    from camera.discovery import discover_cameras

    cameras = discover_cameras(max_index=args.max_index, verbose=args.verbose)
    if not cameras:
        print("No cameras detected.")
        return
    print(f"\nFound {len(cameras)} camera(s):\n")
    print(f"  {'Index':<8} {'Name':<40} {'Resolution':<15} {'Backend'}")
    print(f"  {'-'*8} {'-'*40} {'-'*15} {'-'*10}")
    for cam in cameras:
        res = f"{cam.frame_width}x{cam.frame_height}"
        print(f"  {cam.index:<8} {cam.name:<40} {res:<15} {cam.backend}")
    print("\nUse the index in config under camera.camera_index, or --camera-name to match by substring.")


def cmd_run(args):
    from camera.capture import CaptureConfig
    from detection.analyzer import AnalyzerConfig
    from matching.deduplicator import MatchConfig
    from pipeline.processor import PipelineConfig, AttendancePipeline
    from storage.database import AttendanceDatabase
    from web.app import app

    cfg = load_config(args.config)
    try:
        camera_index = resolve_camera_index(cfg, args.camera_index, args.camera_name)
    except ValueError as e:
        logger.error(str(e))
        return

    cam_cfg = cfg["camera"].copy()
    cam_cfg["camera_index"] = camera_index
    cam_cfg.pop("camera_name", None)

    if args.mode == "web":
        app.config["CAMERA_INDEX"] = camera_index
        app.config["APP_CONFIG"] = cfg
        app.run(host=cfg["web"]["host"], port=cfg["web"]["port"], debug=False)
        return

    det_size = cfg["analyzer"]["detection_size"]
    pipeline_config = PipelineConfig(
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
        display_video=cfg["pipeline"]["display_video"],
        log_interval_seconds=cfg["pipeline"]["log_interval_seconds"],
    )

    db = AttendanceDatabase(cfg["storage"]["db_path"])
    session_id = db.start_session(args.service_name)

    pipeline = AttendancePipeline(pipeline_config)
    pipeline.set_count_callback(lambda count: db.update_count(session_id, count))

    try:
        pipeline.run()
    finally:
        final_count = pipeline.dedup.unique_count
        report = pipeline.dedup.get_confidence_report()
        db.end_session(session_id, final_count, notes=str(report))
        print(f"\nFinal attendance count: {final_count}")
        print(f"Report: {report}")


def main():
    parser = argparse.ArgumentParser(description="Church Attendance Counter")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    list_parser = subparsers.add_parser("list-cameras", help="Discover and list available cameras")
    list_parser.add_argument("--max-index", type=int, default=10, help="Max device index to probe")
    list_parser.add_argument("--verbose", action="store_true", help="Show OpenCV errors per index (for debugging)")
    list_parser.set_defaults(func=cmd_list_cameras)

    run_parser = subparsers.add_parser("run", help="Start the attendance counter")
    run_parser.add_argument(
        "--mode", choices=["standalone", "web"], default="web",
        help="standalone=display window, web=Flask dashboard"
    )
    run_parser.add_argument("--config", default="config/default.yaml", help="Config file path")
    run_parser.add_argument("--service-name", default="Sunday Service", help="Session name")
    camera_group = run_parser.add_mutually_exclusive_group()
    camera_group.add_argument("--camera-index", type=int, default=None, help="Camera device index")
    camera_group.add_argument("--camera-name", type=str, default=None, help="Match camera by name substring")
    run_parser.set_defaults(func=cmd_run)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
