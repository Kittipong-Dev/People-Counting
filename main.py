"""CLI entry point for people counting in a video."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from src.counter import CountEvent, GateName, PeopleCounter
from src.drawing import draw_annotations, draw_status_panel
from src.video_utils import VideoMetadata, create_video_writer, open_video, read_video_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count people moving through an outside-hall ROI corridor using YOLO tracking."
    )
    parser.add_argument("--video", required=True, help="Path to the input video file.")
    parser.add_argument(
        "--output",
        default="outputs/result.mp4",
        help="Path where the annotated output video will be saved.",
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Ultralytics YOLO model path or name. Use yolov8n.pt for faster/lighter runs.",
    )
    parser.add_argument(
        "--tracker",
        default="botsort.yaml",
        help=(
            "Tracker config name or YAML path. Use botsort.yaml, bytetrack.yaml, "
            "or a custom YAML containing tracker_type: botsort or tracker_type: bytetrack."
        ),
    )
    parser.add_argument("--conf", type=float, default=0.15, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.70, help="NMS IoU threshold for crowded/overlapping people.")
    parser.add_argument(
        "--roi",
        nargs="+",
        type=int,
        default=None,
        metavar="XY",
        help="Polygon ROI as a flat list: x1 y1 x2 y2 x3 y3 ...",
    )
    parser.add_argument("--init-frames", type=int, default=30, help="Frames where ROI-middle tracks may be initialized.")
    parser.add_argument("--max-missing-frames", type=int, default=60, help="Maximum frames to keep a LOST logical track.")
    parser.add_argument(
        "--base-reattach-distance",
        "--reattach-distance",
        dest="base_reattach_distance",
        type=float,
        default=120.0,
        help="Base distance to Kalman prediction for reattachment.",
    )
    parser.add_argument(
        "--max-reattach-distance",
        type=float,
        default=300.0,
        help="Maximum dynamic reattachment distance.",
    )
    parser.add_argument(
        "--reattach-growth-per-frame",
        type=float,
        default=8.0,
        help="Pixels added to reattachment distance per missing frame.",
    )
    parser.add_argument("--cooldown-frames", type=int, default=30, help="Duplicate suppression window in frames.")
    parser.add_argument("--cooldown-distance", type=float, default=100.0, help="Duplicate suppression radius in pixels.")
    parser.add_argument(
        "--gate-exit-wait",
        type=int,
        default=15,
        help="Frames to wait before inferring a lost near-gate track has exited.",
    )
    parser.add_argument(
        "--gate-margin-distance",
        type=float,
        default=100.0,
        help="Distance from a gate polygon considered near enough for pending gate exit.",
    )
    parser.add_argument(
        "--gate-reattach-distance",
        type=float,
        default=250.0,
        help="Relaxed matching distance when a detection or prediction is near a gate.",
    )
    parser.add_argument(
        "--gate-exit-bonus",
        type=float,
        default=50.0,
        help="Matching cost reduction for detections at a plausible exit gate.",
    )
    parser.add_argument(
        "--spawn-cooldown-frames",
        type=int,
        default=5,
        help="Short local duplicate-spawn suppression window in frames.",
    )
    parser.add_argument(
        "--spawn-cooldown-distance",
        type=float,
        default=50.0,
        help="Short local duplicate-spawn suppression radius in pixels.",
    )
    parser.add_argument(
        "--new-track-lock-frames",
        type=int,
        default=8,
        help="Frames after creation where a new logical track only accepts nearby detections.",
    )
    parser.add_argument(
        "--new-track-lock-distance",
        type=float,
        default=100.0,
        help="Maximum match distance during the new-track lock window.",
    )
    parser.add_argument(
        "--use-reid",
        action="store_true",
        help="Enable optional appearance/ReID-assisted matching as supporting evidence.",
    )
    parser.add_argument(
        "--reid-weight",
        type=float,
        default=30.0,
        help="Weight applied to appearance distance in matching cost.",
    )
    parser.add_argument(
        "--reid-threshold",
        type=float,
        default=0.45,
        help="Maximum accepted appearance distance when ReID is available.",
    )
    parser.add_argument(
        "--allow-same-gate",
        action="store_true",
        help="Allow strict same-gate return/U-turn events such as A->A, B->B, or C->C.",
    )
    parser.add_argument(
        "--min-same-gate-frames",
        type=int,
        default=60,
        help="Minimum logical track age before a same-gate return can be counted.",
    )
    parser.add_argument(
        "--min-same-gate-distance",
        type=float,
        default=250.0,
        help="Minimum maximum distance from the entry gate center for same-gate returns.",
    )
    parser.add_argument(
        "--min-outside-entry-gate-frames",
        type=int,
        default=30,
        help="Frames a track must spend outside its entry gate before same-gate return counting.",
    )
    parser.add_argument("--min-displacement", type=float, default=0.0, help="Optional minimum entry-to-exit distance.")
    parser.add_argument(
        "--bbox-area-ratio-min",
        type=float,
        default=0.4,
        help="Minimum detection/track bbox area ratio for reattachment.",
    )
    parser.add_argument(
        "--bbox-area-ratio-max",
        type=float,
        default=2.5,
        help="Maximum detection/track bbox area ratio for reattachment.",
    )
    parser.add_argument(
        "--max-instant-reverse-speed",
        type=float,
        default=20.0,
        help="Speed above which instant reversal gets a matching penalty.",
    )
    parser.add_argument(
        "--direction-penalty-weight",
        type=float,
        default=50.0,
        help="Cost penalty for high-speed instant reversal during matching.",
    )
    parser.add_argument(
        "--gate-a",
        nargs="+",
        type=int,
        required=True,
        metavar="XY",
        help="Gate A polygon as a flat list: x1 y1 x2 y2 x3 y3 ...",
    )
    parser.add_argument(
        "--gate-b",
        nargs="+",
        type=int,
        required=True,
        metavar="XY",
        help="Gate B polygon as a flat list: x1 y1 x2 y2 x3 y3 ...",
    )
    parser.add_argument(
        "--gate-c",
        nargs="+",
        type=int,
        default=None,
        metavar="XY",
        help="Optional gate C polygon as a flat list: x1 y1 x2 y2 x3 y3 ...",
    )
    parser.add_argument(
        "--show",
        "--display",
        action="store_true",
        dest="show",
        help="Display the annotated video while processing. Press q to quit early.",
    )
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="Save counted movement events as a CSV next to the output video.",
    )
    return parser.parse_args()


def parse_roi_polygon(roi_values: list[int] | None, metadata: VideoMetadata) -> list[tuple[int, int]]:
    if roi_values is None:
        print(
            "WARNING: --roi was not provided. Using a default lower-frame corridor. "
            "For best accuracy, calibrate --roi for the outside-hall passage area."
        )
        width, height = metadata.width, metadata.height
        return [
            (int(width * 0.12), int(height * 0.45)),
            (int(width * 0.88), int(height * 0.45)),
            (int(width * 0.96), int(height * 0.95)),
            (int(width * 0.04), int(height * 0.95)),
        ]

    return parse_polygon_values(roi_values, "--roi")


def parse_optional_polygon(values: list[int] | None, name: str) -> list[tuple[int, int]] | None:
    if values is None:
        return None
    return parse_polygon_values(values, name)


def parse_polygon_values(values: list[int], name: str) -> list[tuple[int, int]]:
    if len(values) < 6:
        raise ValueError(f"{name} must contain at least three x y point pairs.")
    if len(values) % 2 != 0:
        raise ValueError(f"{name} must contain an even number of values: x1 y1 x2 y2 ...")
    return [(values[index], values[index + 1]) for index in range(0, len(values), 2)]


def parse_gates(args: argparse.Namespace) -> dict[GateName, list[tuple[int, int]]]:
    gates: dict[GateName, list[tuple[int, int]]] = {
        "A": parse_polygon_values(args.gate_a, "--gate-a"),
        "B": parse_polygon_values(args.gate_b, "--gate-b"),
    }
    gate_c = parse_optional_polygon(args.gate_c, "--gate-c")
    if gate_c is not None:
        gates["C"] = gate_c
    return gates


def validate_tracker_config(tracker: str) -> str:
    """Validate custom tracker YAML files while allowing Ultralytics built-in names."""
    built_in_trackers = {"botsort.yaml", "bytetrack.yaml"}
    if tracker in built_in_trackers:
        return tracker

    tracker_path = Path(tracker)
    if not tracker_path.exists():
        raise FileNotFoundError(f"Tracker config not found: {tracker_path}")
    if tracker_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Custom tracker config must be a .yaml or .yml file.")

    tracker_type = read_tracker_type(tracker_path)
    if tracker_type not in {"botsort", "bytetrack"}:
        raise ValueError(
            "Custom tracker YAML must contain exactly one of these valid tracker types: "
            "'tracker_type: botsort' or 'tracker_type: bytetrack'. "
            f"Found {tracker_type!r} in {tracker_path}."
        )

    return str(tracker_path)


def read_tracker_type(tracker_path: Path) -> str | None:
    for raw_line in tracker_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue

        key, value = line.split(":", 1)
        if key.strip() == "tracker_type":
            return value.strip().strip("'\"").lower() or None
    return None


def load_yolo_model(model_name: str):
    from ultralytics import YOLO

    try:
        return YOLO(model_name)
    except Exception:
        fallback = Path("yolov8n.pt")
        if model_name == "yolov8s.pt" and fallback.exists():
            print("WARNING: Could not load yolov8s.pt. Falling back to local yolov8n.pt.")
            return YOLO(str(fallback))
        raise


def save_debug_events(output_path: Path, events: list[CountEvent]) -> Path:
    debug_path = output_path.with_suffix(".events.csv")
    with debug_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["frame_index", "logical_id", "raw_track_id", "x", "y", "from_gate", "to_gate", "transition", "dx", "dy", "inferred"])
        for event in events:
            writer.writerow(
                [
                    event.frame_index,
                    event.logical_id,
                    event.raw_track_id,
                    event.position[0],
                    event.position[1],
                    event.from_gate,
                    event.to_gate,
                    event.transition,
                    event.displacement[0],
                    event.displacement[1],
                    event.inferred,
                ]
            )
    return debug_path


def main() -> None:
    args = parse_args()

    input_path = Path(args.video)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = open_video(input_path)
    metadata = read_video_metadata(capture)
    writer = create_video_writer(output_path, metadata)

    roi_polygon = parse_roi_polygon(args.roi, metadata)
    gates = parse_gates(args)

    tracker_config = validate_tracker_config(args.tracker)
    model = load_yolo_model(args.model)
    counter = PeopleCounter(
        roi_polygon=roi_polygon,
        gates=gates,
        init_frames=args.init_frames,
        max_missing_frames=args.max_missing_frames,
        base_reattach_distance=args.base_reattach_distance,
        max_reattach_distance=args.max_reattach_distance,
        reattach_growth_per_frame=args.reattach_growth_per_frame,
        cooldown_frames=args.cooldown_frames,
        cooldown_distance=args.cooldown_distance,
        gate_exit_wait=args.gate_exit_wait,
        gate_margin_distance=args.gate_margin_distance,
        gate_reattach_distance=args.gate_reattach_distance,
        gate_exit_bonus=args.gate_exit_bonus,
        spawn_cooldown_frames=args.spawn_cooldown_frames,
        spawn_cooldown_distance=args.spawn_cooldown_distance,
        new_track_lock_frames=args.new_track_lock_frames,
        new_track_lock_distance=args.new_track_lock_distance,
        use_reid=args.use_reid,
        reid_weight=args.reid_weight,
        reid_threshold=args.reid_threshold,
        allow_same_gate=args.allow_same_gate,
        min_same_gate_frames=args.min_same_gate_frames,
        min_same_gate_distance=args.min_same_gate_distance,
        min_outside_entry_gate_frames=args.min_outside_entry_gate_frames,
        bbox_area_ratio_min=args.bbox_area_ratio_min,
        bbox_area_ratio_max=args.bbox_area_ratio_max,
        max_instant_reverse_speed=args.max_instant_reverse_speed,
        direction_penalty_weight=args.direction_penalty_weight,
        min_displacement=args.min_displacement,
        debug=args.save_debug,
    )

    processed_frames = 0
    all_count_events: list[CountEvent] = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            processed_frames += 1
            frame_started_at = time.perf_counter()
            results = model.track(
                frame,
                persist=True,
                tracker=tracker_config,
                classes=[0],
                conf=args.conf,
                iou=args.iou,
                verbose=False,
            )

            raw_tracks = counter.extract_tracks(results)
            update = counter.update(raw_tracks, processed_frames, frame=frame)
            all_count_events.extend(update.count_events)

            elapsed = max(time.perf_counter() - frame_started_at, 1e-9)
            current_fps = 1.0 / elapsed

            annotated = frame.copy()
            draw_annotations(annotated, update.active_tracks, counter)
            draw_status_panel(
                annotated,
                people_in_roi=update.people_in_roi,
                total_count=counter.total_count,
                fps=current_fps,
                roi_polygon=roi_polygon,
                gates=gates,
                conf=args.conf,
                iou=args.iou,
                tracker=Path(tracker_config).name,
                reattached_tracks=update.reattached_tracks,
                transition_counts=update.transition_counts,
            )

            writer.write(annotated)

            if args.show:
                cv2.imshow("People Counting", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Processed frames: {processed_frames}")
    print(f"Final people count: {counter.total_count}")
    print(f"Annotated video saved to: {output_path}")

    if args.save_debug:
        debug_path = save_debug_events(output_path, all_count_events)
        print(f"Debug count events saved to: {debug_path}")


if __name__ == "__main__":
    main()
