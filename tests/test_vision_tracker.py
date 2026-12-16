from __future__ import annotations

from datetime import UTC, datetime, timedelta

from purin_maixcam.config import VisionConfig
from purin_maixcam.vision_tracker import PersonPose, PresenceTracker


def test_empty_since_first_successful_observation() -> None:
    tracker = PresenceTracker(VisionConfig())
    assert tracker.seconds_since_person_seen(0) is None
    now = datetime.now(UTC)
    tracker.observe([], now_mono=0, now_at=now, encode_jpeg=lambda: b"")
    assert tracker.seconds_since_person_seen(600) == 600
    tracker.observe([_pose()], now_mono=601, now_at=now, encode_jpeg=lambda: b"")
    assert tracker.seconds_since_person_seen(601) == 0


def _pose(
    cx: float = 0.5,
    cy: float = 0.5,
    w: float = 0.3,
    h: float = 0.5,
    wrist_y: float = 0.55,
) -> PersonPose:
    kps = [(cx, cy - 0.18, 0.9)] + [(0.0, 0.0, 0.0)] * 4
    # COCO 5..12: shoulders, elbows, wrists, hips
    kps.extend(
        [
            (cx - 0.08, cy - 0.08, 0.9),
            (cx + 0.08, cy - 0.08, 0.9),
            (cx - 0.10, cy + 0.02, 0.9),
            (cx + 0.10, cy + 0.02, 0.9),
            (cx - 0.09, wrist_y, 0.9),
            (cx + 0.09, wrist_y, 0.9),
            (cx - 0.07, cy + 0.18, 0.9),
            (cx + 0.07, cy + 0.18, 0.9),
        ]
    )
    return PersonPose(score=0.88, bbox=(cx - w / 2, cy - h / 2, w, h), keypoints=tuple(kps))


def test_presence_tracker_keyframes_and_departure() -> None:
    cfg = VisionConfig(
        scene="书房桌面",
        enter_confirm_seconds=1.5,
        leave_timeout_seconds=20.0,
        motion_cooldown_seconds=15.0,
        heartbeat_interval_seconds=120.0,
        max_span_seconds=300.0,
    )
    tracker = PresenceTracker(cfg, device_name="书房 MaixCAM")
    t0 = datetime(2026, 12, 16, 14, 0, 0, tzinfo=UTC)
    jpeg_calls = 0

    def fake_jpeg() -> bytes:
        nonlocal jpeg_calls
        jpeg_calls += 1
        return f"jpeg-{jpeg_calls}".encode()

    # Brief 0.5s false positive flicker should not start a span
    assert tracker.observe([_pose()], now_mono=0.0, now_at=t0, encode_jpeg=fake_jpeg) is None
    assert (
        tracker.observe([], now_mono=2.0, now_at=t0 + timedelta(seconds=2), encode_jpeg=fake_jpeg)
        is None
    )
    assert not tracker.is_person_present
    assert jpeg_calls == 0

    # Sustained entry >= 1.5s opens span and captures "进场"
    tracker.observe(
        [_pose()], now_mono=10.0, now_at=t0 + timedelta(seconds=10), encode_jpeg=fake_jpeg
    )
    tracker.observe(
        [_pose()], now_mono=11.6, now_at=t0 + timedelta(seconds=11.6), encode_jpeg=fake_jpeg
    )
    assert tracker.is_person_present
    assert jpeg_calls == 1

    # Posture change after cooldown captures "姿态变化"
    tracker.observe(
        [_pose(wrist_y=0.20)],
        now_mono=30.0,
        now_at=t0 + timedelta(seconds=30),
        encode_jpeg=fake_jpeg,
        ambient_audio="music",
    )
    assert jpeg_calls == 2

    # Heartbeat after 120s of stillness captures "定时观察"
    tracker.observe(
        [_pose(wrist_y=0.20)],
        now_mono=155.0,
        now_at=t0 + timedelta(seconds=155),
        encode_jpeg=fake_jpeg,
        ambient_audio="music",
    )
    assert jpeg_calls == 3

    # Person leaves for >= 20s -> closes and emits span
    assert (
        tracker.observe(
            [],
            now_mono=165.0,
            now_at=t0 + timedelta(seconds=165),
            encode_jpeg=fake_jpeg,
            ambient_audio="music",
        )
        is None
    )
    span = tracker.observe(
        [],
        now_mono=176.0,
        now_at=t0 + timedelta(seconds=176),
        encode_jpeg=fake_jpeg,
        ambient_audio="music",
    )
    assert span is not None
    assert not tracker.is_person_present
    assert span.scene == "书房桌面"
    assert span.ambient_audio == "music"
    assert span.motion_events >= 1
    assert [f.trigger for f in span.frames] == ["进场", "姿态变化", "定时观察"]
    assert (
        span.started_at
        <= span.frames[0].occurred_at
        <= span.frames[-1].occurred_at
        <= span.ended_at
    )
