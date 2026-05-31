"""Gate-constrained logical tracking with Kalman-based reattachment."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Literal

import cv2
import numpy as np

from src.appearance import compute_appearance_embedding, cosine_distance, update_embedding_ema
from src.kalman import FootPointKalman


GateName = Literal["A", "B", "C"]
TrackStatus = Literal["ACTIVE", "LOST", "PENDING_GATE_EXIT", "EXITED", "EXPIRED"]


@dataclass(frozen=True)
class RawTrack:
    """One YOLO person detection, with optional Ultralytics tracker ID."""

    raw_track_id: int | None
    xyxy: tuple[int, int, int, int]
    confidence: float
    foot_point: tuple[int, int]
    appearance_embedding: np.ndarray | None = None

    @property
    def bbox_area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return float(max(1, x2 - x1) * max(1, y2 - y1))


@dataclass(frozen=True)
class ActiveTrack:
    """A current-frame detection assigned to a logical track."""

    raw_track_id: int | None
    logical_id: int
    xyxy: tuple[int, int, int, int]
    confidence: float
    foot_point: tuple[int, int]
    predicted_position: tuple[int, int]
    status: TrackStatus
    current_gate: GateName | None = None
    reattached: bool = False
    match_anchor: tuple[int, int] | None = None
    match_mode: str = "new"


@dataclass(frozen=True)
class CountEvent:
    """A completed gate-to-gate walking event."""

    frame_index: int
    logical_id: int
    raw_track_id: int | None
    position: tuple[int, int]
    from_gate: GateName
    to_gate: GateName
    displacement: tuple[int, int]
    inferred: bool = False

    @property
    def transition(self) -> str:
        return f"{self.from_gate}->{self.to_gate}"


@dataclass(frozen=True)
class CounterUpdate:
    """Summary returned after processing one frame."""

    people_in_roi: int
    active_tracks: list[ActiveTrack]
    count_events: list[CountEvent]
    duplicate_skips: int
    reattached_tracks: int
    transition_counts: dict[str, int]


@dataclass(frozen=True)
class MatchCandidate:
    """One possible detection-to-logical-track assignment."""

    cost: float
    detection_index: int
    logical_id: int
    mode: str
    allowed_distance: float
    distance: float
    gate_relaxed: bool
    gate_exit_bonus_applied: bool
    gate_exit_gate: GateName | None
    appearance_distance: float | None = None


@dataclass(frozen=True)
class MatchAssignment:
    """Final detection assignment with the debug metadata needed for drawing."""

    logical_id: int
    mode: str
    anchor: tuple[int, int]
    allowed_distance: float
    distance: float
    gate_relaxed: bool


@dataclass(frozen=True)
class SpawnEvent:
    """Recent logical-track creation used for short local duplicate suppression."""

    frame_index: int
    position: tuple[int, int]
    gate: GateName | None


@dataclass
class LogicalTrack:
    """Logical person/event track independent from raw YOLO tracker IDs."""

    logical_id: int
    entry_gate: GateName | None
    entry_gate_center: tuple[int, int] | None
    current_gate: GateName | None
    last_gate: GateName | None
    status: TrackStatus
    last_position: tuple[int, int]
    predicted_position: tuple[int, int]
    last_bbox: tuple[int, int, int, int]
    last_seen_frame: int
    last_prediction_frame: int
    creation_frame: int
    missing_frames: int
    trajectory: Deque[tuple[int, int]]
    start_position: tuple[int, int]
    track_age_frames: int = 1
    frames_outside_entry_gate: int = 0
    has_left_entry_gate: bool = False
    max_distance_from_entry_gate: float = 0.0
    max_displacement_from_start: float = 0.0
    same_gate_counted: bool = False
    pending_gate_exit_frame: int | None = None
    pending_gate: GateName | None = None
    raw_tracker_ids_seen: set[int] = field(default_factory=set)
    counted: bool = False
    kalman: FootPointKalman | None = None
    last_velocity: tuple[float, float] = (0.0, 0.0)
    appearance_embedding: np.ndarray | None = None
    appearance_updates: int = 0

    @property
    def bbox_area(self) -> float:
        x1, y1, x2, y2 = self.last_bbox
        return float(max(1, x2 - x1) * max(1, y2 - y1))


class PeopleCounter:
    """Counts gate-to-gate events using logical tracks and Kalman reattachment."""

    def __init__(
        self,
        roi_polygon: list[tuple[int, int]],
        gates: dict[GateName, list[tuple[int, int]]],
        init_frames: int = 30,
        max_missing_frames: int = 60,
        base_reattach_distance: float = 120.0,
        max_reattach_distance: float = 300.0,
        reattach_growth_per_frame: float = 8.0,
        bbox_area_ratio_min: float = 0.4,
        bbox_area_ratio_max: float = 2.5,
        max_instant_reverse_speed: float = 20.0,
        direction_penalty_weight: float = 50.0,
        cooldown_frames: int = 30,
        cooldown_distance: float = 100.0,
        gate_exit_wait: int = 15,
        gate_margin_distance: float = 100.0,
        gate_reattach_distance: float = 250.0,
        gate_exit_bonus: float = 50.0,
        spawn_cooldown_frames: int = 5,
        spawn_cooldown_distance: float = 50.0,
        new_track_lock_frames: int = 8,
        new_track_lock_distance: float = 100.0,
        use_reid: bool = False,
        reid_weight: float = 30.0,
        reid_threshold: float = 0.45,
        allow_same_gate: bool = False,
        min_same_gate_frames: int = 60,
        min_same_gate_distance: float = 250.0,
        min_outside_entry_gate_frames: int = 30,
        min_displacement: float = 0.0,
        history_length: int = 60,
        roi_tolerance: float = 35.0,
        debug: bool = False,
    ) -> None:
        if len(roi_polygon) < 3:
            raise ValueError("ROI polygon must contain at least three points.")
        if "A" not in gates or "B" not in gates:
            raise ValueError("At least gate A and gate B are required.")

        self.roi_polygon = roi_polygon
        self.gates = gates
        self.init_frames = int(init_frames)
        self.max_missing_frames = int(max_missing_frames)
        self.base_reattach_distance = float(base_reattach_distance)
        self.max_reattach_distance = float(max_reattach_distance)
        self.reattach_growth_per_frame = float(reattach_growth_per_frame)
        self.bbox_area_ratio_min = float(bbox_area_ratio_min)
        self.bbox_area_ratio_max = float(bbox_area_ratio_max)
        self.max_instant_reverse_speed = float(max_instant_reverse_speed)
        self.direction_penalty_weight = float(direction_penalty_weight)
        self.cooldown_frames = int(cooldown_frames)
        self.cooldown_distance = float(cooldown_distance)
        self.gate_exit_wait = int(gate_exit_wait)
        self.gate_margin_distance = float(gate_margin_distance)
        self.gate_reattach_distance = float(gate_reattach_distance)
        self.gate_exit_bonus = float(gate_exit_bonus)
        self.spawn_cooldown_frames = int(spawn_cooldown_frames)
        self.spawn_cooldown_distance = float(spawn_cooldown_distance)
        self.new_track_lock_frames = int(new_track_lock_frames)
        self.new_track_lock_distance = float(new_track_lock_distance)
        self.use_reid = bool(use_reid)
        self.reid_weight = float(reid_weight)
        self.reid_threshold = float(reid_threshold)
        self.allow_same_gate = bool(allow_same_gate)
        self.min_same_gate_frames = int(min_same_gate_frames)
        self.min_same_gate_distance = float(min_same_gate_distance)
        self.min_outside_entry_gate_frames = int(min_outside_entry_gate_frames)
        self.min_displacement = float(min_displacement)
        self.history_length = int(history_length)
        self.roi_tolerance = float(roi_tolerance)
        self.debug = debug

        self.tracks: dict[int, LogicalTrack] = {}
        self.raw_to_logical: dict[int, int] = {}
        self.recent_count_events: list[CountEvent] = []
        self.recent_spawn_events: list[SpawnEvent] = []
        self._reid_frame_warning_logged = False
        self.transition_counts: Counter[str] = Counter()
        self.total_count = 0
        self.next_logical_id = 1

        self._roi_np = np.array(self.roi_polygon, dtype=np.int32)
        self._gate_polygons = {
            gate_name: np.array(points, dtype=np.int32) for gate_name, points in self.gates.items()
        }

    def extract_tracks(self, results: list) -> list[RawTrack]:
        """Convert Ultralytics output into person detections with optional raw IDs."""
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        xyxy_values = boxes.xyxy.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(xyxy_values))
        if boxes.id is not None:
            raw_ids: list[int | None] = [int(value) for value in boxes.id.cpu().numpy().astype(int)]
        else:
            raw_ids = [None] * len(xyxy_values)

        detections: list[RawTrack] = []
        for xyxy, raw_track_id, confidence in zip(xyxy_values, raw_ids, confidences):
            x1, y1, x2, y2 = map(int, xyxy)
            foot_point = (int((x1 + x2) / 2), y2)
            detections.append(
                RawTrack(
                    raw_track_id=raw_track_id,
                    xyxy=(x1, y1, x2, y2),
                    confidence=float(confidence),
                    foot_point=foot_point,
                )
            )
        return detections

    def _attach_appearance_embeddings(
        self,
        detections: Iterable[RawTrack],
        frame: np.ndarray | None,
    ) -> list[RawTrack]:
        detections_list = list(detections)
        if not self.use_reid:
            return detections_list
        if frame is None:
            if not self._reid_frame_warning_logged:
                self._log("ReID is enabled, but no frame was provided. Continuing without appearance embeddings.")
                self._reid_frame_warning_logged = True
            return detections_list

        enriched: list[RawTrack] = []
        for detection in detections_list:
            embedding = detection.appearance_embedding
            if embedding is None:
                embedding = compute_appearance_embedding(frame, detection.xyxy)
            enriched.append(
                RawTrack(
                    raw_track_id=detection.raw_track_id,
                    xyxy=detection.xyxy,
                    confidence=detection.confidence,
                    foot_point=detection.foot_point,
                    appearance_embedding=embedding,
                )
            )
        return enriched

    def update(
        self,
        detections: Iterable[RawTrack],
        frame_index: int,
        frame: np.ndarray | None = None,
    ) -> CounterUpdate:
        """Predict logical tracks, attach detections, and count completed gate transitions."""
        self._predict_tracks(frame_index)

        detections_with_appearance = self._attach_appearance_embeddings(detections, frame)
        valid_detections = [
            detection
            for detection in detections_with_appearance
            if self._point_inside_or_near_roi(detection.foot_point, self.roi_tolerance)
        ]
        people_in_roi = sum(1 for detection in valid_detections if self.is_inside_roi(detection.foot_point))
        gate_spawn_context = self._build_gate_spawn_context(valid_detections)

        assignments = self._match_detections(valid_detections, frame_index)
        matched_detection_indices = set(assignments)
        matched_logical_ids = {assignment.logical_id for assignment in assignments.values()}

        active_tracks: list[ActiveTrack] = []
        count_events: list[CountEvent] = []
        duplicate_skips = 0
        reattached_tracks = 0

        for detection_index, assignment in assignments.items():
            detection = valid_detections[detection_index]
            logical_id = assignment.logical_id
            track = self.tracks[logical_id]
            previous_status = track.status
            was_lost = previous_status in {"LOST", "PENDING_GATE_EXIT"}
            active_track = self._correct_track(track, detection, frame_index, was_lost, assignment)
            active_tracks.append(active_track)

            gate = self._gate_for_point(detection.foot_point)
            gate_text = f" at Gate {gate}" if gate is not None else ""
            if was_lost:
                reattached_tracks += 1
                self._log(
                    f"frame {frame_index}: reattached {previous_status} L{logical_id} to raw "
                    f"{detection.raw_track_id}{gate_text} using {assignment.mode}"
                )
            else:
                self._log(
                    f"frame {frame_index}: matched detection raw {detection.raw_track_id} to "
                    f"L{logical_id}{gate_text} using {assignment.mode}"
                )

            event = self._maybe_count_gate_transition(track, detection, frame_index)
            if event is None:
                continue

            if self._is_duplicate_event(event):
                duplicate_skips += 1
                self._log(f"frame {frame_index}: duplicate count rejected for L{logical_id} {event.transition}")
                self._finish_track(track, "EXITED")
                continue

            self.total_count += 1
            self.transition_counts[event.transition] += 1
            self.recent_count_events.append(event)
            count_events.append(event)
            self._log(f"frame {frame_index}: count L{logical_id} {event.transition} total={self.total_count}")
            self._finish_track(track, "EXITED")

        for detection_index, detection in enumerate(valid_detections):
            if detection_index in matched_detection_indices:
                continue
            created_track = self._maybe_create_track(
                detection,
                frame_index,
                matched_logical_ids,
                gate_spawn_context,
            )
            if created_track is not None:
                active_tracks.append(created_track)
                matched_logical_ids.add(created_track.logical_id)

        inferred_events, inferred_duplicate_skips = self._mark_unmatched_tracks(frame_index, matched_logical_ids)
        count_events.extend(inferred_events)
        duplicate_skips += inferred_duplicate_skips
        self._drop_old_count_events(frame_index)
        self._drop_old_spawn_events(frame_index)

        return CounterUpdate(
            people_in_roi=people_in_roi,
            active_tracks=active_tracks,
            count_events=count_events,
            duplicate_skips=duplicate_skips,
            reattached_tracks=reattached_tracks,
            transition_counts=dict(self.transition_counts),
        )

    def is_inside_roi(self, point: tuple[int, int]) -> bool:
        return self._point_in_polygon(point, self._roi_np)

    def get_history(self, logical_id: int) -> list[tuple[int, int]]:
        track = self.tracks.get(logical_id)
        if track is None:
            return []
        return list(track.trajectory)

    def drawable_tracks(self) -> list[LogicalTrack]:
        return [track for track in self.tracks.values() if track.status in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"}]

    def _predict_tracks(self, frame_index: int) -> None:
        for track in self.tracks.values():
            if track.status not in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"} or track.kalman is None:
                continue
            dt = max(1, frame_index - track.last_prediction_frame)
            track.predicted_position = track.kalman.predict(dt=dt)
            track.last_prediction_frame = frame_index

    def _match_detections(self, detections: list[RawTrack], frame_index: int) -> dict[int, MatchAssignment]:
        stages: list[tuple[str, str]] = [
            ("strict-active", "ACTIVE"),
            ("relaxed-lost", "LOST"),
            ("relaxed-pending", "PENDING_GATE_EXIT"),
            ("gate-exit", "ANY"),
        ]
        assignments: dict[int, MatchAssignment] = {}
        used_tracks: set[int] = set()

        for mode, status in stages:
            candidates = self._collect_match_candidates(detections, mode, status, assignments, used_tracks, frame_index)
            for candidate in sorted(candidates, key=lambda item: item.cost):
                if candidate.detection_index in assignments or candidate.logical_id in used_tracks:
                    continue
                track = self.tracks[candidate.logical_id]
                assignments[candidate.detection_index] = MatchAssignment(
                    logical_id=candidate.logical_id,
                    mode=candidate.mode,
                    anchor=track.predicted_position,
                    allowed_distance=candidate.allowed_distance,
                    distance=candidate.distance,
                    gate_relaxed=candidate.gate_relaxed,
                )
                used_tracks.add(candidate.logical_id)
        return assignments

    def _collect_match_candidates(
        self,
        detections: list[RawTrack],
        mode: str,
        status: str,
        assignments: dict[int, MatchAssignment],
        used_tracks: set[int],
        frame_index: int,
    ) -> list[MatchCandidate]:
        candidates: list[MatchCandidate] = []
        for detection_index, detection in enumerate(detections):
            if detection_index in assignments:
                continue
            near_gate = self._near_gate_for_point(detection.foot_point, self.gate_margin_distance)
            should_log_table = self.debug and near_gate is not None
            for logical_id, track in self.tracks.items():
                if logical_id in used_tracks or track.status not in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"}:
                    continue
                if status != "ANY" and track.status != status:
                    continue

                candidate = self._matching_cost(frame_index, detection_index, detection, track, mode)
                if should_log_table:
                    self._log_match_cost(frame_index, detection_index, detection, track, mode, candidate)
                if candidate is not None:
                    candidates.append(candidate)
        return candidates

    def _matching_cost(
        self,
        frame_index: int,
        detection_index: int,
        detection: RawTrack,
        track: LogicalTrack,
        mode: str,
    ) -> MatchCandidate | None:
        detection_gate = self._gate_for_point(detection.foot_point)
        if mode == "gate-exit" and (detection_gate is None or detection_gate == track.entry_gate):
            return None

        distance = self._point_distance(detection.foot_point, track.predicted_position)
        if self._new_track_lock_rejects(track, detection, frame_index, distance):
            self._log(
                f"frame {frame_index}: rejected match raw {detection.raw_track_id} -> L{track.logical_id} "
                f"by new-track lock dist={distance:.1f}/{self.new_track_lock_distance:.1f}"
            )
            return None

        allowed_distance, gate_relaxed = self._allowed_match_distance(detection, track, mode)
        if distance > allowed_distance:
            return None

        area_ratio = detection.bbox_area / track.bbox_area
        if area_ratio < self.bbox_area_ratio_min or area_ratio > self.bbox_area_ratio_max:
            return None

        bbox_size_penalty = abs(1.0 - area_ratio) * 30.0
        direction_penalty = self._direction_penalty(detection, track)
        appearance_distance = self._appearance_distance(detection, track)
        if appearance_distance is not None and appearance_distance > self.reid_threshold:
            return None
        appearance_penalty = self.reid_weight * appearance_distance if appearance_distance is not None else 0.0
        raw_id_bonus = -25.0 if detection.raw_track_id is not None and detection.raw_track_id in track.raw_tracker_ids_seen else 0.0
        lost_penalty = 20.0 if track.status in {"LOST", "PENDING_GATE_EXIT"} else 0.0
        gate_exit_bonus = self._gate_exit_bonus(detection, track)
        cost = distance + bbox_size_penalty + direction_penalty + appearance_penalty + lost_penalty + raw_id_bonus - gate_exit_bonus
        return MatchCandidate(
            cost=cost,
            detection_index=detection_index,
            logical_id=track.logical_id,
            mode=mode,
            allowed_distance=allowed_distance,
            distance=distance,
            gate_relaxed=gate_relaxed,
            gate_exit_bonus_applied=gate_exit_bonus > 0,
            gate_exit_gate=detection_gate,
            appearance_distance=appearance_distance,
        )

    def _appearance_distance(self, detection: RawTrack, track: LogicalTrack) -> float | None:
        if not self.use_reid:
            return None
        return cosine_distance(detection.appearance_embedding, track.appearance_embedding)

    def _new_track_lock_rejects(
        self,
        track: LogicalTrack,
        detection: RawTrack,
        frame_index: int,
        distance: float,
    ) -> bool:
        if self.new_track_lock_frames <= 0:
            return False
        if detection.raw_track_id is not None and detection.raw_track_id in track.raw_tracker_ids_seen:
            return False
        if frame_index - track.creation_frame > self.new_track_lock_frames:
            return False
        detection_gate = self._gate_for_point(detection.foot_point)
        if detection_gate is not None and track.entry_gate is not None and detection_gate != track.entry_gate:
            return False
        if (
            detection_gate is not None
            and detection_gate == track.entry_gate
            and not self._point_in_gate(track.predicted_position, track.entry_gate)
            and not self._point_in_gate(track.last_position, track.entry_gate)
        ):
            return True
        return distance > self.new_track_lock_distance

    def _allowed_match_distance(self, detection: RawTrack, track: LogicalTrack, mode: str) -> tuple[float, bool]:
        if mode == "strict-active":
            return self.base_reattach_distance, False

        gate_relaxed = self._is_gate_relaxed_context(detection, track)
        if gate_relaxed:
            return self.gate_reattach_distance, True
        return self._allowed_reattach_distance(track), False

    def _is_gate_relaxed_context(self, detection: RawTrack, track: LogicalTrack) -> bool:
        detection_near_gate = self._near_gate_for_point(detection.foot_point, self.gate_margin_distance) is not None
        prediction_near_gate = self._near_gate_for_point(track.predicted_position, self.gate_margin_distance) is not None
        return detection_near_gate or prediction_near_gate

    def _gate_exit_bonus(self, detection: RawTrack, track: LogicalTrack) -> float:
        detection_gate = self._gate_for_point(detection.foot_point)
        if detection_gate is not None and track.entry_gate is not None and detection_gate != track.entry_gate:
            return self.gate_exit_bonus
        return 0.0

    def _log_match_cost(
        self,
        frame_index: int,
        detection_index: int,
        detection: RawTrack,
        track: LogicalTrack,
        mode: str,
        candidate: MatchCandidate | None,
    ) -> None:
        if not self.debug:
            return

        distance = self._point_distance(detection.foot_point, track.predicted_position)
        allowed_distance, gate_relaxed = self._allowed_match_distance(detection, track, mode)
        detection_gate = self._gate_for_point(detection.foot_point)
        if candidate is None:
            result = "reject"
            cost_text = "-"
            appearance_text = "-"
        else:
            result = "accept"
            cost_text = f"{candidate.cost:.1f}"
            appearance_text = "-" if candidate.appearance_distance is None else f"{candidate.appearance_distance:.2f}"
        self._log(
            f"frame {frame_index}: match table det#{detection_index} raw {detection.raw_track_id} "
            f"gate={detection_gate} vs L{track.logical_id} {track.status} mode={mode} "
            f"dist={distance:.1f}/{allowed_distance:.1f} relaxed={gate_relaxed} "
            f"reid={appearance_text} cost={cost_text} {result}"
        )

    def _allowed_reattach_distance(self, track: LogicalTrack) -> float:
        return min(
            self.max_reattach_distance,
            self.base_reattach_distance + track.missing_frames * self.reattach_growth_per_frame,
        )

    def _direction_penalty(self, detection: RawTrack, track: LogicalTrack) -> float:
        vx, vy = track.last_velocity
        speed = float(np.hypot(vx, vy))
        if speed <= self.max_instant_reverse_speed:
            return 0.0

        observed_dx = detection.foot_point[0] - track.last_position[0]
        observed_dy = detection.foot_point[1] - track.last_position[1]
        observed_norm = float(np.hypot(observed_dx, observed_dy))
        if observed_norm < 1.0:
            return 0.0

        dot = vx * observed_dx + vy * observed_dy
        if dot < 0:
            return self.direction_penalty_weight
        return 0.0

    def _correct_track(
        self,
        track: LogicalTrack,
        detection: RawTrack,
        frame_index: int,
        was_lost: bool,
        assignment: MatchAssignment,
    ) -> ActiveTrack:
        if track.kalman is not None:
            corrected = track.kalman.correct(detection.foot_point)
            track.last_velocity = track.kalman.velocity
            track.predicted_position = corrected

        track.status = "ACTIVE"
        track.last_position = detection.foot_point
        track.last_bbox = detection.xyxy
        track.last_seen_frame = frame_index
        track.missing_frames = 0
        track.trajectory.append(detection.foot_point)
        self._update_same_gate_metrics(track, detection.foot_point)
        if self._should_update_appearance(track, detection, assignment):
            track.appearance_embedding = update_embedding_ema(track.appearance_embedding, detection.appearance_embedding)
            track.appearance_updates += 1
            self._log(f"frame {frame_index}: updated appearance for L{track.logical_id}")
        if detection.raw_track_id is not None:
            track.raw_tracker_ids_seen.add(detection.raw_track_id)
            self.raw_to_logical[detection.raw_track_id] = track.logical_id

        current_gate = self._gate_for_point(detection.foot_point)
        track.current_gate = current_gate
        if current_gate is not None:
            track.last_gate = current_gate

        track.pending_gate_exit_frame = None
        track.pending_gate = None

        return ActiveTrack(
            raw_track_id=detection.raw_track_id,
            logical_id=track.logical_id,
            xyxy=detection.xyxy,
            confidence=detection.confidence,
            foot_point=detection.foot_point,
            predicted_position=track.predicted_position,
            status=track.status,
            current_gate=current_gate,
            reattached=was_lost,
            match_anchor=assignment.anchor,
            match_mode="gate-relaxed" if assignment.gate_relaxed else assignment.mode,
        )

    def _should_update_appearance(
        self,
        track: LogicalTrack,
        detection: RawTrack,
        assignment: MatchAssignment,
    ) -> bool:
        if not self.use_reid or detection.appearance_embedding is None:
            return False
        if track.appearance_embedding is None:
            return True
        if detection.raw_track_id is not None and detection.raw_track_id in track.raw_tracker_ids_seen:
            return True
        return (
            assignment.mode == "strict-active"
            and not assignment.gate_relaxed
            and assignment.distance <= self.base_reattach_distance
        )

    def _maybe_create_track(
        self,
        detection: RawTrack,
        frame_index: int,
        matched_logical_ids: set[int],
        gate_spawn_context: dict[GateName, dict[str, int]],
    ) -> ActiveTrack | None:
        gate = self._gate_for_point(detection.foot_point)
        near_gate = gate or self._near_gate_for_point(detection.foot_point, self.gate_margin_distance)
        inside_roi = self.is_inside_roi(detection.foot_point)
        if gate is None and not (frame_index <= self.init_frames and inside_roi):
            self._log(f"frame {frame_index}: ignored middle-ROI detection raw {detection.raw_track_id}")
            return None

        blocking_track = self._plausible_existing_track_for_spawn(detection, frame_index, matched_logical_ids)
        if blocking_track is not None:
            self._log(
                f"frame {frame_index}: blocked new ID for raw {detection.raw_track_id} at Gate {gate}; "
                f"L{blocking_track.logical_id} can explain it"
            )
            return None

        if self._spawn_cooldown_blocks(detection, near_gate, frame_index):
            if near_gate is not None and self._has_multi_person_gate_exception(near_gate, gate_spawn_context):
                self._log(
                    f"frame {frame_index}: allowed new ID at Gate {near_gate} by multi-person exception "
                    f"raw {detection.raw_track_id}"
                )
            elif self._is_clearly_separated_from_existing_tracks(detection):
                self._log(
                    f"frame {frame_index}: allowed new ID for raw {detection.raw_track_id}; "
                    "detection is separated from existing tracks"
                )
            else:
                self._log(
                    f"frame {frame_index}: blocked new ID for raw {detection.raw_track_id} at Gate {near_gate} "
                    "by local spawn cooldown"
                )
                return None

        logical_id = self.next_logical_id
        self.next_logical_id += 1
        kalman = FootPointKalman(detection.foot_point)
        predicted = kalman.predict()
        raw_ids = {detection.raw_track_id} if detection.raw_track_id is not None else set()
        track = LogicalTrack(
            logical_id=logical_id,
            entry_gate=gate,
            entry_gate_center=self._gate_center(gate),
            current_gate=gate,
            last_gate=gate,
            status="ACTIVE",
            last_position=detection.foot_point,
            predicted_position=predicted,
            last_bbox=detection.xyxy,
            last_seen_frame=frame_index,
            last_prediction_frame=frame_index,
            creation_frame=frame_index,
            missing_frames=0,
            pending_gate_exit_frame=None,
            pending_gate=None,
            trajectory=deque([detection.foot_point], maxlen=self.history_length),
            start_position=detection.foot_point,
            raw_tracker_ids_seen=raw_ids,
            kalman=kalman,
            last_velocity=kalman.velocity,
            appearance_embedding=detection.appearance_embedding.copy() if detection.appearance_embedding is not None else None,
            appearance_updates=1 if detection.appearance_embedding is not None else 0,
        )
        self._initialize_same_gate_metrics(track, detection.foot_point)
        self.tracks[logical_id] = track
        if detection.raw_track_id is not None:
            self.raw_to_logical[detection.raw_track_id] = logical_id
        self.recent_spawn_events.append(SpawnEvent(frame_index=frame_index, position=detection.foot_point, gate=near_gate))

        origin = gate if gate is not None else "INIT"
        self._log(
            f"frame {frame_index}: created L{logical_id} from {origin} raw {detection.raw_track_id}; "
            f"locked for {self.new_track_lock_frames} frames within {self.new_track_lock_distance:.0f}px"
        )
        return ActiveTrack(
            raw_track_id=detection.raw_track_id,
            logical_id=logical_id,
            xyxy=detection.xyxy,
            confidence=detection.confidence,
            foot_point=detection.foot_point,
            predicted_position=track.predicted_position,
            status=track.status,
            current_gate=gate,
            match_mode="new",
        )

    def _plausible_existing_track_for_spawn(
        self,
        detection: RawTrack,
        frame_index: int,
        matched_logical_ids: set[int],
    ) -> LogicalTrack | None:
        if self._near_gate_for_point(detection.foot_point, self.gate_margin_distance) is None:
            return None

        best_track: LogicalTrack | None = None
        best_cost = float("inf")
        for track in self.tracks.values():
            if track.logical_id in matched_logical_ids or track.status not in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"}:
                continue
            candidate = self._matching_cost(frame_index, -1, detection, track, "gate-exit")
            if candidate is None:
                candidate = self._matching_cost(frame_index, -1, detection, track, "relaxed-pending")
            if candidate is not None and candidate.cost < best_cost:
                best_track = track
                best_cost = candidate.cost
        return best_track

    def _build_gate_spawn_context(self, detections: list[RawTrack]) -> dict[GateName, dict[str, int]]:
        context: dict[GateName, dict[str, int]] = {
            gate: {"detections": 0, "tracks": 0} for gate in self._gate_polygons
        }
        for detection in detections:
            gate = self._near_gate_for_point(detection.foot_point, self.gate_margin_distance)
            if gate is not None:
                context.setdefault(gate, {"detections": 0, "tracks": 0})["detections"] += 1

        for track in self.tracks.values():
            if track.status not in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"}:
                continue
            gate = self._near_gate_for_point(track.predicted_position, self.gate_margin_distance)
            if gate is None:
                gate = self._near_gate_for_point(track.last_position, self.gate_margin_distance)
            if gate is not None:
                context.setdefault(gate, {"detections": 0, "tracks": 0})["tracks"] += 1
        return context

    def _has_multi_person_gate_exception(
        self,
        gate: GateName,
        gate_spawn_context: dict[GateName, dict[str, int]],
    ) -> bool:
        counts = gate_spawn_context.get(gate)
        if counts is None:
            return False
        return counts["detections"] > counts["tracks"]

    def _spawn_cooldown_blocks(
        self,
        detection: RawTrack,
        gate: GateName | None,
        frame_index: int,
    ) -> bool:
        if gate is None or self.spawn_cooldown_frames <= 0:
            return False
        for event in self.recent_spawn_events:
            if event.gate != gate:
                continue
            if frame_index - event.frame_index > self.spawn_cooldown_frames:
                continue
            if self._point_distance(detection.foot_point, event.position) <= self.spawn_cooldown_distance:
                return True
        return False

    def _is_clearly_separated_from_existing_tracks(self, detection: RawTrack) -> bool:
        for track in self.tracks.values():
            if track.status not in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"}:
                continue
            if self._point_distance(detection.foot_point, track.predicted_position) <= self.spawn_cooldown_distance:
                return False
        return True

    def _maybe_count_gate_transition(
        self, track: LogicalTrack, detection: RawTrack, frame_index: int
    ) -> CountEvent | None:
        current_gate = self._gate_for_point(detection.foot_point)
        if current_gate is None:
            return None

        if track.entry_gate is None:
            track.entry_gate = current_gate
            track.current_gate = current_gate
            track.last_gate = current_gate
            return None

        if current_gate == track.entry_gate:
            return self._maybe_count_same_gate_transition(track, detection, frame_index, current_gate)

        if track.counted:
            return None

        dx = detection.foot_point[0] - track.trajectory[0][0]
        dy = detection.foot_point[1] - track.trajectory[0][1]
        if self.min_displacement > 0 and self._point_distance(detection.foot_point, track.trajectory[0]) < self.min_displacement:
            return None

        track.counted = True
        return CountEvent(
            frame_index=frame_index,
            logical_id=track.logical_id,
            raw_track_id=detection.raw_track_id,
            position=detection.foot_point,
            from_gate=track.entry_gate,
            to_gate=current_gate,
            displacement=(dx, dy),
        )

    def _mark_unmatched_tracks(
        self, frame_index: int, matched_logical_ids: set[int]
    ) -> tuple[list[CountEvent], int]:
        inferred_events: list[CountEvent] = []
        duplicate_skips = 0

        for logical_id, track in list(self.tracks.items()):
            if track.status not in {"ACTIVE", "LOST", "PENDING_GATE_EXIT"} or logical_id in matched_logical_ids:
                continue

            track.missing_frames += 1

            pending_gate = self._pending_gate_for_track(track)
            if pending_gate is not None and track.status != "PENDING_GATE_EXIT":
                track.status = "PENDING_GATE_EXIT"
                track.pending_gate_exit_frame = frame_index
                track.pending_gate = pending_gate
                track.current_gate = pending_gate
                track.last_gate = pending_gate
                self._log(f"frame {frame_index}: L{logical_id} pending gate exit at Gate {pending_gate}")

            if track.status == "PENDING_GATE_EXIT":
                waited = frame_index - (track.pending_gate_exit_frame or frame_index)
                if waited < self.gate_exit_wait:
                    track.last_position = track.predicted_position
                    track.trajectory.append(track.predicted_position)
                    self._update_same_gate_metrics(track, track.predicted_position)
                    continue

                event = self._build_inferred_gate_exit_event(track, frame_index)
                if event is None:
                    self._finish_track(track, "EXPIRED")
                    self._log(f"frame {frame_index}: expired L{logical_id} at same/unknown gate")
                    continue

                if self._is_duplicate_event(event):
                    duplicate_skips += 1
                    self._finish_track(track, "EXITED")
                    self._log(f"frame {frame_index}: duplicate inferred count rejected for L{logical_id} {event.transition}")
                    continue

                track.counted = True
                self.total_count += 1
                self.transition_counts[event.transition] += 1
                self.recent_count_events.append(event)
                inferred_events.append(event)
                self._finish_track(track, "EXITED")
                self._log(f"frame {frame_index}: inferred gate exit count L{logical_id} {event.transition} total={self.total_count}")
                continue

            track.last_position = track.predicted_position
            track.trajectory.append(track.predicted_position)
            self._update_same_gate_metrics(track, track.predicted_position)

            if track.missing_frames > self.max_missing_frames:
                self._finish_track(track, "EXPIRED")
                self._log(f"frame {frame_index}: expired L{logical_id}")
                continue

            if track.status == "ACTIVE":
                track.status = "LOST"
                self._log(f"frame {frame_index}: L{logical_id} became LOST")

        return inferred_events, duplicate_skips

    def _pending_gate_for_track(self, track: LogicalTrack) -> GateName | None:
        last_position_gate = self._near_gate_for_point(track.last_position, self.gate_margin_distance)
        if last_position_gate is not None:
            return last_position_gate
        return self._near_gate_for_point(track.predicted_position, self.gate_margin_distance)

    def _build_inferred_gate_exit_event(self, track: LogicalTrack, frame_index: int) -> CountEvent | None:
        exit_gate = track.pending_gate or track.last_gate
        if track.entry_gate is None or exit_gate is None or track.counted:
            return None

        start_position = track.trajectory[0]
        dx = track.predicted_position[0] - start_position[0]
        dy = track.predicted_position[1] - start_position[1]
        if self.min_displacement > 0 and self._point_distance(track.predicted_position, start_position) < self.min_displacement:
            return None

        if exit_gate == track.entry_gate:
            if not self._same_gate_conditions_met(track):
                return None
            track.same_gate_counted = True

        return CountEvent(
            frame_index=frame_index,
            logical_id=track.logical_id,
            raw_track_id=None,
            position=track.predicted_position,
            from_gate=track.entry_gate,
            to_gate=exit_gate,
            displacement=(dx, dy),
            inferred=True,
        )

    def _maybe_count_same_gate_transition(
        self,
        track: LogicalTrack,
        detection: RawTrack,
        frame_index: int,
        current_gate: GateName,
    ) -> CountEvent | None:
        if track.counted or track.same_gate_counted:
            return None
        if not self._same_gate_conditions_met(track):
            return None

        dx = detection.foot_point[0] - track.start_position[0]
        dy = detection.foot_point[1] - track.start_position[1]
        track.same_gate_counted = True
        track.counted = True
        return CountEvent(
            frame_index=frame_index,
            logical_id=track.logical_id,
            raw_track_id=detection.raw_track_id,
            position=detection.foot_point,
            from_gate=current_gate,
            to_gate=current_gate,
            displacement=(dx, dy),
        )

    def _same_gate_conditions_met(self, track: LogicalTrack) -> bool:
        if not self.allow_same_gate:
            return False
        if track.entry_gate is None or track.entry_gate_center is None:
            return False
        if track.current_gate != track.entry_gate and track.pending_gate != track.entry_gate:
            return False
        return (
            track.has_left_entry_gate
            and track.track_age_frames >= self.min_same_gate_frames
            and track.max_distance_from_entry_gate >= self.min_same_gate_distance
            and not track.same_gate_counted
        )

    def _initialize_same_gate_metrics(self, track: LogicalTrack, point: tuple[int, int]) -> None:
        track.track_age_frames = 1
        track.frames_outside_entry_gate = 0
        track.has_left_entry_gate = False
        track.max_distance_from_entry_gate = 0.0
        track.max_displacement_from_start = 0.0
        if track.entry_gate_center is not None:
            track.max_distance_from_entry_gate = self._point_distance(point, track.entry_gate_center)
        track.max_displacement_from_start = self._point_distance(point, track.start_position)

    def _update_same_gate_metrics(self, track: LogicalTrack, point: tuple[int, int]) -> None:
        track.track_age_frames += 1
        track.max_displacement_from_start = max(
            track.max_displacement_from_start,
            self._point_distance(point, track.start_position),
        )

        if track.entry_gate is None or track.entry_gate_center is None:
            return

        track.max_distance_from_entry_gate = max(
            track.max_distance_from_entry_gate,
            self._point_distance(point, track.entry_gate_center),
        )
        if not self._point_in_gate(point, track.entry_gate):
            track.frames_outside_entry_gate += 1
            if track.frames_outside_entry_gate >= self.min_outside_entry_gate_frames:
                track.has_left_entry_gate = True

    def _finish_track(self, track: LogicalTrack, status: TrackStatus) -> None:
        track.status = status
        for raw_id in list(track.raw_tracker_ids_seen):
            if self.raw_to_logical.get(raw_id) == track.logical_id:
                self.raw_to_logical.pop(raw_id, None)

    def _is_duplicate_event(self, event: CountEvent) -> bool:
        for previous in self.recent_count_events:
            frame_delta = event.frame_index - previous.frame_index
            if frame_delta < 0 or frame_delta > self.cooldown_frames:
                continue
            if event.transition != previous.transition:
                continue
            if self._point_distance(event.position, previous.position) <= self.cooldown_distance:
                return True
        return False

    def _drop_old_count_events(self, frame_index: int) -> None:
        self.recent_count_events = [
            event for event in self.recent_count_events if frame_index - event.frame_index <= self.cooldown_frames
        ]

    def _drop_old_spawn_events(self, frame_index: int) -> None:
        self.recent_spawn_events = [
            event for event in self.recent_spawn_events if frame_index - event.frame_index <= self.spawn_cooldown_frames
        ]

    def _gate_for_point(self, point: tuple[int, int]) -> GateName | None:
        for gate_name in ("A", "B", "C"):
            polygon = self._gate_polygons.get(gate_name)
            if polygon is not None and self._point_in_polygon(point, polygon):
                return gate_name
        return None

    def _point_in_gate(self, point: tuple[int, int], gate_name: GateName) -> bool:
        polygon = self._gate_polygons.get(gate_name)
        return polygon is not None and self._point_in_polygon(point, polygon)

    def _gate_center(self, gate_name: GateName | None) -> tuple[int, int] | None:
        if gate_name is None:
            return None
        polygon = self._gate_polygons.get(gate_name)
        if polygon is None:
            return None
        center = np.mean(polygon, axis=0)
        return (int(center[0]), int(center[1]))

    def _near_gate_for_point(self, point: tuple[int, int], margin: float) -> GateName | None:
        best_gate: GateName | None = None
        best_distance = -float("inf")
        for gate_name in ("A", "B", "C"):
            polygon = self._gate_polygons.get(gate_name)
            if polygon is None:
                continue

            signed_distance = cv2.pointPolygonTest(polygon, point, True)
            if signed_distance >= 0:
                return gate_name
            if abs(signed_distance) <= margin and signed_distance > best_distance:
                best_distance = signed_distance
                best_gate = gate_name
        return best_gate

    def _point_inside_or_near_roi(self, point: tuple[int, int], tolerance: float) -> bool:
        distance = cv2.pointPolygonTest(self._roi_np, point, True)
        return distance >= 0 or abs(distance) <= tolerance

    @staticmethod
    def _point_in_polygon(point: tuple[int, int], polygon: np.ndarray) -> bool:
        return cv2.pointPolygonTest(polygon, point, False) >= 0

    @staticmethod
    def _point_distance(first: tuple[int, int], second: tuple[int, int]) -> float:
        return float(np.linalg.norm(np.array(first, dtype=np.float32) - np.array(second, dtype=np.float32)))

    def _log(self, message: str) -> None:
        if self.debug:
            print(message)


def motion_score(previous_frame: np.ndarray, current_frame: np.ndarray) -> float:
    """Future extension: estimate frame-to-frame motion magnitude for stabilization decisions."""
    previous_gray = np.mean(previous_frame, axis=2).astype(np.float32)
    current_gray = np.mean(current_frame, axis=2).astype(np.float32)
    return float(np.mean(np.abs(current_gray - previous_gray)))
