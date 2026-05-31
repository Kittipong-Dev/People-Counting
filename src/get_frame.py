"""Extract a video frame and optionally click ROI polygon coordinates.

Examples:
    python src/get_frame.py --video src/input.mov --frame 100 --output outputs/frame_100.jpg
    python src/get_frame.py --video src/input.mov --frame 100 --pick-roi
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save a video frame and optionally collect ROI polygon coordinates.")
    parser.add_argument(
        "--video",
        default="src/input.mov",
        help="Input video path. Defaults to src/input.mov from the project root.",
    )
    parser.add_argument("--output", default="outputs/frame.jpg", help="Output image path.")
    parser.add_argument("--frame", type=int, default=100, help="Frame number to extract.")
    parser.add_argument(
        "--pick-roi",
        action="store_true",
        help="Open the extracted frame and click polygon points. Press Enter/Space to finish, r to reset, q/Esc to quit.",
    )
    return parser.parse_args()


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def save_frame_from_video(video_path: Path, output_path: Path, frame_number: int) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}\n"
            f"Tip: run with --video src/input.mov, or pass the full path to your .mov/.mp4 file."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Could not read frame count from: {video_path}")

    if frame_number < 0 or frame_number >= total_frames:
        cap.release()
        raise ValueError(f"--frame must be between 0 and {total_frames - 1}, got {frame_number}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError(f"Failed to read frame {frame_number} from {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), frame):
        raise RuntimeError(f"Failed to write frame image: {output_path}")

    print(f"Saved frame {frame_number} to: {output_path}")
    print(f"Video size: {frame.shape[1]}x{frame.shape[0]}")
    return output_path


def pick_roi(image_path: Path) -> list[tuple[int, int]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot open saved frame image: {image_path}")

    points: list[tuple[int, int]] = []
    window_name = "Click ROI points - Enter/Space finish, r reset, q/Esc quit"

    def redraw() -> None:
        canvas = image.copy()
        for point in points:
            cv2.circle(canvas, point, 5, (0, 120, 255), -1)

        if len(points) >= 2:
            for start, end in zip(points[:-1], points[1:]):
                cv2.line(canvas, start, end, (0, 255, 255), 2)
        if len(points) >= 3:
            cv2.line(canvas, points[-1], points[0], (0, 255, 255), 2)

        help_lines = [
            "Left click: add point",
            "Enter/Space: finish | r: reset | q/Esc: quit",
        ]
        for index, text in enumerate(help_lines):
            y = 28 + index * 26
            cv2.putText(canvas, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(window_name, canvas)

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            redraw()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):
            break
        if key in (ord("r"), ord("R")):
            points.clear()
            redraw()
        if key in (27, ord("q"), ord("Q")):
            points.clear()
            break

    cv2.destroyWindow(window_name)

    if len(points) < 3:
        print("ROI not completed. Need at least 3 points.")
        return []

    flat = " ".join(f"{x} {y}" for x, y in points)
    print("\nROI points:")
    print(points)
    print("\nUse with main.py:")
    print(f"--roi {flat}")
    return points


def main() -> None:
    args = parse_args()
    video_path = resolve_path(args.video)
    output_path = resolve_path(args.output)

    saved_frame = save_frame_from_video(video_path, output_path, args.frame)
    if args.pick_roi:
        pick_roi(saved_frame)


if __name__ == "__main__":
    main()
