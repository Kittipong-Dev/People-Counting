"""Drawing helpers for annotated people-counting videos."""

from __future__ import annotations

import cv2
import numpy as np

from src.counter import ActiveTrack, GateName, LogicalTrack, PeopleCounter


BOX_COLOR = (40, 220, 90)
REATTACHED_COLOR = (255, 190, 60)
LOST_COLOR = (80, 80, 255)
PENDING_GATE_EXIT_COLOR = (60, 180, 255)
POINT_COLOR = (40, 120, 255)
PREDICTED_COLOR = (255, 255, 80)
TEXT_COLOR = (255, 255, 255)
PANEL_COLOR = (20, 20, 20)
ROI_COLOR = (220, 120, 40)
GATE_COLORS: dict[GateName, tuple[int, int, int]] = {
    "A": (80, 210, 255),
    "B": (80, 120, 255),
    "C": (190, 90, 255),
}
TRAJECTORY_COLOR = (255, 220, 80)
MATCH_LINE_COLOR = (120, 255, 255)
GATE_RELAXED_LINE_COLOR = (255, 180, 80)


def draw_annotations(frame: np.ndarray, tracks: list[ActiveTrack], counter: PeopleCounter) -> None:
    active_logical_ids = set()
    for track in tracks:
        active_logical_ids.add(track.logical_id)
        x1, y1, x2, y2 = track.xyxy
        foot_x, foot_y = track.foot_point
        pred_x, pred_y = track.predicted_position
        color = REATTACHED_COLOR if track.reattached else BOX_COLOR

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (foot_x, foot_y), 5, POINT_COLOR, -1)
        cv2.drawMarker(frame, (pred_x, pred_y), PREDICTED_COLOR, cv2.MARKER_CROSS, 14, 2)
        if track.match_anchor is not None:
            line_color = GATE_RELAXED_LINE_COLOR if track.match_mode == "gate-relaxed" else MATCH_LINE_COLOR
            cv2.line(frame, track.match_anchor, track.foot_point, line_color, 2, cv2.LINE_AA)
        _draw_trajectory(frame, counter.get_history(track.logical_id))

        raw_text = "None" if track.raw_track_id is None else str(track.raw_track_id)
        gate_text = f" gate {track.current_gate}" if track.current_gate else ""
        reattach_text = " reattached" if track.reattached else ""
        match_text = f" {track.match_mode}" if track.match_mode != "new" else ""
        logical_state = counter.tracks.get(track.logical_id)
        return_text = _format_same_gate_state(logical_state)
        label = (
            f"raw {raw_text} -> L{track.logical_id} {track.status}"
            f"{gate_text} | {track.confidence:.2f}{reattach_text}{match_text}{return_text}"
        )
        _draw_label(frame, label, (x1, max(0, y1 - 8)), color)

    for logical_track in counter.drawable_tracks():
        if logical_track.logical_id in active_logical_ids or logical_track.status not in {"LOST", "PENDING_GATE_EXIT"}:
            continue
        _draw_predicted_track(frame, logical_track)


def draw_status_panel(
    frame: np.ndarray,
    people_in_roi: int,
    total_count: int,
    fps: float,
    roi_polygon: list[tuple[int, int]],
    gates: dict[GateName, list[tuple[int, int]]],
    conf: float,
    iou: float,
    tracker: str,
    reattached_tracks: int,
    transition_counts: dict[str, int],
) -> None:
    draw_polygon(frame, roi_polygon, ROI_COLOR, alpha=0.14, label="ROI")
    for gate_name, gate_polygon in gates.items():
        draw_polygon(frame, gate_polygon, GATE_COLORS[gate_name], alpha=0.18, label=f"Gate {gate_name}")

    height, width = frame.shape[:2]
    panel_w = min(640, width - 20)
    panel_h = min(242, height - 20)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), PANEL_COLOR, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    transitions_text = _format_transition_counts(transition_counts)
    lines = [
        f"People in ROI: {people_in_roi}",
        f"Gate transition count: {total_count}",
        f"Transitions: {transitions_text}",
        f"Reattached this frame: {reattached_tracks}",
        f"conf={conf:.2f}  iou={iou:.2f}  FPS={fps:.1f}",
        f"Tracker: {tracker}",
    ]
    for index, text in enumerate(lines):
        y = 38 + index * 30
        cv2.putText(frame, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT_COLOR, 2, cv2.LINE_AA)


def draw_polygon(
    frame: np.ndarray,
    polygon: list[tuple[int, int]],
    color: tuple[int, int, int],
    alpha: float,
    label: str,
) -> None:
    polygon_np = np.array(polygon, dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon_np], color)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    cv2.polylines(frame, [polygon_np], isClosed=True, color=color, thickness=2)

    anchor = tuple(np.mean(polygon_np, axis=0).astype(int))
    _draw_label(frame, label, anchor, color)


def _draw_predicted_track(frame: np.ndarray, logical_track: LogicalTrack) -> None:
    x, y = logical_track.predicted_position
    color = PENDING_GATE_EXIT_COLOR if logical_track.status == "PENDING_GATE_EXIT" else LOST_COLOR
    cv2.drawMarker(frame, (x, y), color, cv2.MARKER_TILTED_CROSS, 18, 2)
    _draw_trajectory(frame, list(logical_track.trajectory))
    label = (
        f"L{logical_track.logical_id} {logical_track.status} miss={logical_track.missing_frames}"
        f"{_format_same_gate_state(logical_track)}"
    )
    _draw_label(frame, label, (x + 8, y - 8), color)


def _format_transition_counts(transition_counts: dict[str, int]) -> str:
    ordered = ["A->A", "A->B", "B->A", "B->B", "A->C", "C->A", "B->C", "C->B", "C->C"]
    parts = [f"{transition}:{transition_counts.get(transition, 0)}" for transition in ordered]
    return "  ".join(parts)


def _format_same_gate_state(logical_track: LogicalTrack | None) -> str:
    if logical_track is None or logical_track.entry_gate is None:
        return ""
    left_text = "Y" if logical_track.has_left_entry_gate else "N"
    return f" | left:{left_text} maxD:{logical_track.max_distance_from_entry_gate:.0f}"


def _draw_trajectory(frame: np.ndarray, points: list[tuple[int, int]]) -> None:
    if len(points) < 2:
        return

    for start, end in zip(points[:-1], points[1:]):
        cv2.line(frame, start, end, TRAJECTORY_COLOR, 2)


def _draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    y = max(text_h + baseline + 4, y)
    cv2.rectangle(frame, (x, y - text_h - baseline - 6), (x + text_w + 8, y + baseline), color, -1)
    cv2.putText(frame, text, (x + 4, y - 4), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
