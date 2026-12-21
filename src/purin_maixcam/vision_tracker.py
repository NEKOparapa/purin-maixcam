"""YOLOv8-Pose room presence span and keyframe selection state machine."""

from __future__ import annotations

import math
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from purin_maixcam.config import VisionConfig

AmbientAudioKind = Literal["quiet", "speech", "music"]


@dataclass(frozen=True, slots=True)
class PersonPose:
    """Normalized [0..1] person bounding box and optional 17 COCO pose keypoints."""

    score: float
    bbox: tuple[float, float, float, float]  # (x, y, w, h) in [0..1]
    keypoints: tuple[tuple[float, float, float], ...] = ()  # ((x, y, conf), ...)


@dataclass(frozen=True, slots=True)
class CapturedKeyframe:
    occurred_at: datetime
    trigger: str
    jpeg_bytes: bytes


@dataclass(frozen=True, slots=True)
class CompletedCameraSpan:
    event_id: str
    scene: str
    device_name: str | None
    started_at: datetime
    ended_at: datetime
    duration_seconds: float
    motion_events: int
    ambient_audio: AmbientAudioKind
    frames: tuple[CapturedKeyframe, ...]


def _bbox_center_and_area(bbox: tuple[float, float, float, float]) -> tuple[float, float, float]:
    x, y, w, h = bbox
    return x + 0.5 * w, y + 0.5 * h, max(w * h, 1e-6)


def _normalized_pose_vector(person: PersonPose) -> list[tuple[int, float, float]]:
    """Body-centered keypoint coordinates normalized by person scale to measure posture shifts."""
    if not person.keypoints:
        return []
    cx, cy, _ = _bbox_center_and_area(person.bbox)
    scale = max(person.bbox[2], person.bbox[3], 0.1)
    # Focus on head, shoulders, elbows, wrists, hips (COCO indices 0, 5..12)
    focus_indices = (0, 5, 6, 7, 8, 9, 10, 11, 12)
    points: list[tuple[int, float, float]] = []
    for idx in focus_indices:
        if idx >= len(person.keypoints):
            continue
        kx, ky, conf = person.keypoints[idx]
        if conf >= 0.35 and 0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0:
            points.append((idx, (kx - cx) / scale, (ky - cy) / scale))
    return points


def compare_person_state(
    reference: PersonPose,
    current: PersonPose,
    cfg: VisionConfig,
) -> str | None:
    """Return '位置移动' or '姿态变化' if displacement or posture changed significantly."""
    rcx, rcy, rarea = _bbox_center_and_area(reference.bbox)
    ccx, ccy, carea = _bbox_center_and_area(current.bbox)

    center_shift = math.hypot(ccx - rcx, ccy - rcy)
    scale_shift = abs(carea - rarea) / max(rarea, 1e-4)
    if center_shift >= cfg.bbox_shift_threshold or scale_shift >= cfg.bbox_scale_threshold:
        return "位置移动"

    ref_pts = {idx: (nx, ny) for idx, nx, ny in _normalized_pose_vector(reference)}
    cur_pts = {idx: (nx, ny) for idx, nx, ny in _normalized_pose_vector(current)}
    shared = ref_pts.keys() & cur_pts.keys()
    if len(shared) >= 3:
        disps = sorted(
            math.hypot(cur_pts[i][0] - ref_pts[i][0], cur_pts[i][1] - ref_pts[i][1]) for i in shared
        )
        # Require at least two body keypoints to shift significantly (resists single-point jitter)
        if disps[-2] >= cfg.pose_shift_threshold:
            return "姿态变化"
    return None


def _append_representative_frame(
    frames: list[CapturedKeyframe],
    new_frame: CapturedKeyframe,
    max_frames: int,
) -> None:
    """Append a keyframe and evenly thin the densest intermediate frame if over budget."""
    budget = max(1, max_frames)
    if budget == 1:
        frames[:] = [new_frame]
        return
    frames.append(new_frame)
    while len(frames) > budget:
        if len(frames) <= 2:
            frames.pop(0)
            continue
        drop_idx = min(
            range(1, len(frames) - 1),
            key=lambda i: (
                frames[i + 1].occurred_at - frames[i - 1].occurred_at
            ).total_seconds(),
        )
        frames.pop(drop_idx)


@dataclass
class _ActiveSpan:
    span_id: str
    started_at: datetime
    started_mono: float
    last_seen_at: datetime
    last_seen_mono: float
    anchor_pose: PersonPose
    last_motion_pose: PersonPose
    last_motion_mono: float
    last_keyframe_mono: float
    motion_events: int = 0
    frames: list[CapturedKeyframe] = field(default_factory=list)


class PresenceTracker:
    """Convert per-frame person pose detections into bounded camera.presence_span batches."""

    def __init__(
        self,
        config: VisionConfig,
        *,
        device_name: str | None = None,
    ) -> None:
        self.config = config
        self.device_name = device_name
        self._lock = threading.Lock()
        self._last_person_mono: float | None = None
        self._first_observation: float | None = None
        self._candidate_start_mono: float | None = None
        self._candidate_start_at: datetime | None = None
        self._candidate_last_mono: float | None = None
        self._active: _ActiveSpan | None = None

    def seconds_since_person_seen(self, now_mono: float) -> float | None:
        """Thread-safe query used by local audio detector for empty-room suppression."""
        with self._lock:
            reference = self._last_person_mono
            if reference is None:
                reference = self._first_observation
            return None if reference is None else max(0.0, now_mono - reference)

    @property
    def is_person_present(self) -> bool:
        with self._lock:
            return self._active is not None

    def _select_primary_person(self, detections: Sequence[PersonPose]) -> PersonPose | None:
        eligible = [d for d in detections if d.score >= self.config.person_conf_threshold]
        if not eligible:
            return None
        return max(eligible, key=lambda d: d.score * max(d.bbox[2] * d.bbox[3], 0.01))

    def observe(
        self,
        detections: Sequence[PersonPose],
        *,
        now_mono: float,
        now_at: datetime,
        encode_jpeg: Callable[[], bytes],
        ambient_audio: AmbientAudioKind = "quiet",
    ) -> CompletedCameraSpan | None:
        if now_at.tzinfo is None:
            raise ValueError("now_at must be timezone-aware")

        person = self._select_primary_person(detections)
        with self._lock:
            if self._first_observation is None:
                self._first_observation = now_mono
            if person is not None:
                self._last_person_mono = now_mono

            if self._active is None:
                return self._observe_idle(person, now_mono, now_at, encode_jpeg)
            return self._observe_active(person, now_mono, now_at, encode_jpeg, ambient_audio)

    def _observe_idle(
        self,
        person: PersonPose | None,
        now_mono: float,
        now_at: datetime,
        encode_jpeg: Callable[[], bytes],
    ) -> CompletedCameraSpan | None:
        max_candidate_gap = max(2.5, self.config.enter_confirm_seconds + 1.0)
        if person is None:
            if self._candidate_last_mono is not None and now_mono - self._candidate_last_mono > 1.5:
                self._candidate_start_mono = None
                self._candidate_start_at = None
                self._candidate_last_mono = None
            return None

        if (
            self._candidate_start_mono is None
            or self._candidate_last_mono is None
            or now_mono - self._candidate_last_mono > max_candidate_gap
        ):
            self._candidate_start_mono = now_mono
            self._candidate_start_at = now_at
            self._candidate_last_mono = now_mono
        else:
            self._candidate_last_mono = now_mono

        assert self._candidate_start_mono is not None and self._candidate_start_at is not None
        if now_mono - self._candidate_start_mono < self.config.enter_confirm_seconds:
            return None

        frame_time = max(now_at, self._candidate_start_at)
        first_frame = CapturedKeyframe(
            occurred_at=frame_time,
            trigger="进场",
            jpeg_bytes=encode_jpeg(),
        )
        self._active = _ActiveSpan(
            span_id=f"camspan-{uuid.uuid4().hex[:20]}",
            started_at=self._candidate_start_at,
            started_mono=self._candidate_start_mono,
            last_seen_at=frame_time,
            last_seen_mono=now_mono,
            anchor_pose=person,
            last_motion_pose=person,
            last_motion_mono=now_mono,
            last_keyframe_mono=now_mono,
            frames=[first_frame],
        )
        self._candidate_start_mono = None
        self._candidate_start_at = None
        self._candidate_last_mono = None
        return None

    def _observe_active(
        self,
        person: PersonPose | None,
        now_mono: float,
        now_at: datetime,
        encode_jpeg: Callable[[], bytes],
        ambient_audio: AmbientAudioKind,
    ) -> CompletedCameraSpan | None:
        active = self._active
        assert active is not None

        if person is None:
            if now_mono - active.last_seen_mono >= self.config.leave_timeout_seconds:
                self._active = None
                return self._finalize(active, ended_at=active.last_seen_at, ambient=ambient_audio)
            return None

        # Enforce strictly monotonic timestamps even across minor NTP adjustments
        clamped_at = max(now_at, active.last_seen_at, active.frames[-1].occurred_at)
        active.last_seen_at = clamped_at
        active.last_seen_mono = now_mono

        # Count motion events with a 3-second debounce
        instant_change = compare_person_state(active.last_motion_pose, person, self.config)
        if instant_change is not None and now_mono - active.last_motion_mono >= 3.0:
            active.motion_events += 1
            active.last_motion_pose = person
            active.last_motion_mono = now_mono

        # Roll over ONLY when the full span duration (default 2h) expires, never on frame count
        span_elapsed = now_mono - active.started_mono
        if span_elapsed >= self.config.max_span_seconds:
            finished = self._finalize(active, ended_at=clamped_at, ambient=ambient_audio)
            rollover_trigger = (
                compare_person_state(active.anchor_pose, person, self.config)
                if now_mono - active.last_keyframe_mono >= self.config.motion_cooldown_seconds
                else None
            ) or "定时观察"
            rollover_frame = CapturedKeyframe(
                occurred_at=clamped_at,
                trigger=rollover_trigger,
                jpeg_bytes=encode_jpeg(),
            )
            self._active = _ActiveSpan(
                span_id=f"camspan-{uuid.uuid4().hex[:20]}",
                started_at=clamped_at,
                started_mono=now_mono,
                last_seen_at=clamped_at,
                last_seen_mono=now_mono,
                anchor_pose=person,
                last_motion_pose=person,
                last_motion_mono=now_mono,
                last_keyframe_mono=now_mono,
                frames=[rollover_frame],
            )
            return finished

        trigger: str | None = None
        if now_mono - active.last_keyframe_mono >= self.config.motion_cooldown_seconds:
            trigger = compare_person_state(active.anchor_pose, person, self.config)
        if (
            trigger is None
            and now_mono - active.last_keyframe_mono >= self.config.heartbeat_interval_seconds
        ):
            trigger = "定时观察"

        if trigger is not None:
            _append_representative_frame(
                active.frames,
                CapturedKeyframe(
                    occurred_at=clamped_at,
                    trigger=trigger,
                    jpeg_bytes=encode_jpeg(),
                ),
                self.config.max_frames_per_span,
            )
            active.anchor_pose = person
            active.last_keyframe_mono = now_mono

        return None

    def flush(
        self,
        *,
        now_at: datetime | None = None,
        ambient_audio: AmbientAudioKind = "quiet",
    ) -> CompletedCameraSpan | None:
        with self._lock:
            if self._active is None:
                return None
            active = self._active
            self._active = None
            end = max(now_at or active.last_seen_at, active.last_seen_at)
            return self._finalize(active, ended_at=end, ambient=ambient_audio)

    def _finalize(
        self,
        active: _ActiveSpan,
        *,
        ended_at: datetime,
        ambient: AmbientAudioKind,
    ) -> CompletedCameraSpan:
        last_frame_at = active.frames[-1].occurred_at
        if ended_at < last_frame_at:
            ended_at = last_frame_at
        if ended_at <= active.started_at:
            ended_at = active.started_at + timedelta(seconds=1)
        duration = round((ended_at - active.started_at).total_seconds(), 3)
        return CompletedCameraSpan(
            event_id=active.span_id,
            scene=self.config.scene,
            device_name=self.device_name,
            started_at=active.started_at,
            ended_at=ended_at,
            duration_seconds=max(1.0, duration),
            motion_events=active.motion_events,
            ambient_audio=ambient,
            frames=tuple(active.frames),
        )
