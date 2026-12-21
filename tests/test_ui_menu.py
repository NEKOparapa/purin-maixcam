"""Tests for the 3-icon home menu, subpages, config persistence, and sensor lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from purin_maixcam.config import (
    RuntimeConfig,
    delete_credentials,
    load_credentials,
    load_runtime_config,
    save_credentials,
    save_runtime_preferences,
)
from purin_maixcam.live import LiveCapture
from purin_maixcam.pairing import generate_pending_credentials
from purin_maixcam.runtime import MaixPerceptionRuntime
from purin_maixcam.ui import (
    AppUiState,
    MaixCanvasRenderer,
    Rect,
    build_collection_layout,
    build_connectors_layout,
    build_home_layout,
    build_pairing_layout,
    resolve_tap,
)
from purin_maixcam.uploader import SpoolUploader
from purin_maixcam.vision_tracker import PersonPose


def _center(rect: Rect) -> tuple[int, int]:
    return rect.x + rect.w // 2, rect.y + rect.h // 2


class _FakeSize:
    def __init__(self, w: int, h: int = 18) -> None:
        self._w = w
        self._h = h

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h


class _FakeCanvas:
    def __init__(self, w: int, h: int) -> None:
        self._w = w
        self._h = h
        self.strings: list[str] = []

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h

    def copy(self) -> _FakeCanvas:
        return _FakeCanvas(self._w, self._h)

    def resize(self, w: int, h: int) -> _FakeCanvas:
        return _FakeCanvas(w, h)

    def draw_rect(self, *args: Any, **kwargs: Any) -> None:
        return None

    def draw_line(self, *args: Any, **kwargs: Any) -> None:
        return None

    def draw_circle(self, *args: Any, **kwargs: Any) -> None:
        return None

    def draw_string(self, _x: int, _y: int, text: str, _color: Any) -> None:
        self.strings.append(text)


class _FakeImageModule:
    class Color:
        @staticmethod
        def from_rgb(r: int, g: int, b: int) -> tuple[int, int, int]:
            return (r, g, b)

    Image = _FakeCanvas

    @staticmethod
    def load_font(*args: Any, **kwargs: Any) -> None:
        return None

    @staticmethod
    def set_default_font(*args: Any, **kwargs: Any) -> None:
        return None

    @staticmethod
    def string_size(text: str) -> _FakeSize:
        return _FakeSize(len(text) * 12, 18)


def test_home_menu_three_icons_and_hit_testing() -> None:
    w, h = 640, 480
    state = AppUiState(screen="home", paired=True, server_url="https://1.15.72.192")
    home = build_home_layout(w, h)

    assert resolve_tap(state, w, h, *_center(home.nav_btn), now_mono=1.0) == "exit_app"
    assert resolve_tap(state, w, h, *_center(home.pairing_card), now_mono=1.0) == "open_pairing"
    assert (
        resolve_tap(state, w, h, *_center(home.connectors_card), now_mono=1.0) == "open_connectors"
    )
    assert (
        resolve_tap(state, w, h, *_center(home.collection_card), now_mono=1.0) == "open_collection"
    )

    renderer = MaixCanvasRenderer(_FakeImageModule)
    canvas = renderer.render(state, w, h)
    joined = " | ".join(canvas.strings)
    assert "设备配对" in joined
    assert "连接器" in joined
    assert "信息采集" in joined


def test_subpages_hit_testing_and_rendering() -> None:
    w, h = 640, 480
    renderer = MaixCanvasRenderer(_FakeImageModule)

    # 1. Pairing two-step unpair protection
    state = AppUiState(
        screen="pairing",
        paired=True,
        server_url="https://1.15.72.192",
        device_id="maixcam-" + "a" * 24,
    )
    p_layout = build_pairing_layout(w, h, paired=True)
    assert p_layout.unpair_btn is not None
    assert resolve_tap(state, w, h, *_center(p_layout.unpair_btn), now_mono=10.0) == "unpair_arm"
    state.unpair_confirm_until = 14.0
    assert (
        resolve_tap(state, w, h, *_center(p_layout.unpair_btn), now_mono=12.0) == "unpair_confirm"
    )
    assert resolve_tap(state, w, h, *_center(p_layout.unpair_btn), now_mono=15.0) == "unpair_arm"
    assert "设备配对" in " ".join(renderer.render(state, w, h).strings)

    # 2. QR scanner screen
    state.screen = "pairing_qr"
    frame = _FakeCanvas(640, 480)
    assert "扫码配对" in " ".join(renderer.render(state, w, h, frame).strings)

    # 3. Connectors screen
    state.screen = "connectors"
    state.connector_active = True
    c_layout = build_connectors_layout(w, h)
    assert (
        resolve_tap(state, w, h, *_center(c_layout.snapshot_card), now_mono=1.0)
        == "toggle_snapshot"
    )
    assert resolve_tap(state, w, h, *_center(c_layout.listen_card), now_mono=1.0) == "toggle_listen"
    assert resolve_tap(state, w, h, *_center(c_layout.bottom_btn), now_mono=1.0) == "screen_off"
    conn_texts = " ".join(renderer.render(state, w, h).strings)
    assert "主动拍照" in conn_texts and "短时收音" in conn_texts

    # 4. Collection screen (paired with poses, without mutating raw frame)
    state.screen = "collection"
    state.poses = (PersonPose(score=0.9, bbox=(0.1, 0.2, 0.3, 0.5), keypoints=((0.2, 0.3, 0.8),)),)
    coll_layout = build_collection_layout(w, h)
    v_tap = resolve_tap(state, w, h, *_center(coll_layout.vision_btn), now_mono=1.0)
    assert v_tap == "toggle_vision"
    assert resolve_tap(state, w, h, *_center(coll_layout.audio_btn), now_mono=1.0) == "toggle_audio"
    assert resolve_tap(state, w, h, *_center(coll_layout.pause_btn), now_mono=1.0) == "toggle_pause"
    assert (
        resolve_tap(state, w, h, *_center(coll_layout.screen_off_btn), now_mono=1.0) == "screen_off"
    )
    raw_frame = _FakeCanvas(640, 480)
    coll_canvas = renderer.render(state, w, h, raw_frame)
    assert not raw_frame.strings
    coll_texts = " ".join(coll_canvas.strings)
    assert "视觉驻留: 开启" in coll_texts and "环境语音: 开启" in coll_texts


def test_runtime_preferences_preserve_custom_fields_and_strict_booleans(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    sample = {"device_name": "客厅 MaixCAM", "vision": {"scene": "客厅"}}
    cfg_file.write_text(
        json.dumps(sample, ensure_ascii=False),
        encoding="utf-8",
    )
    cfg = load_runtime_config(tmp_path)
    assert cfg.collect_vision is True and cfg.collect_audio is True
    cfg.allow_snapshot = True
    cfg.collect_audio = False
    save_runtime_preferences(cfg)

    reloaded = load_runtime_config(tmp_path)
    assert reloaded.device_name == "客厅 MaixCAM"
    assert reloaded.vision.scene == "客厅"
    assert reloaded.allow_snapshot is True
    assert reloaded.allow_listen is False
    assert reloaded.collect_vision is True
    assert reloaded.collect_audio is False

    cfg_file.write_text('{"collect_vision": "false"}', encoding="utf-8")
    with pytest.raises(ValueError, match="collect_vision must be a boolean"):
        load_runtime_config(tmp_path)

    creds = generate_pending_credentials("https://test.invalid")
    save_credentials(reloaded.credentials_path, creds)
    assert load_credentials(reloaded.credentials_path) is not None
    delete_credentials(reloaded.credentials_path)
    assert load_credentials(reloaded.credentials_path) is None


def test_live_capture_expected_sensors_state(tmp_path: Path) -> None:
    cfg = RuntimeConfig(data_dir=tmp_path)
    creds = generate_pending_credentials("https://test.invalid")
    live = LiveCapture(cfg, SpoolUploader(cfg.spool_dir, creds, cfg.upload))
    live.uploader.audio_disabled.clear()

    # Audio-only collection (camera intentionally off) must not report vision_error
    live.set_expected_sensors(vision=False, audio=True)
    live.audio_available = True
    assert live._state() == "active"

    # Both sensors intentionally off -> paused
    live.set_expected_sensors(vision=False, audio=False)
    assert live._state() == "paused"


def test_home_screen_does_not_open_camera_or_microphone(tmp_path: Path) -> None:
    cfg = RuntimeConfig(data_dir=tmp_path)
    runtime = MaixPerceptionRuntime(cfg)
    home = build_home_layout(640, 480)

    fake_hud = Mock()
    fake_hud.width = 640
    fake_hud.height = 480
    # Simulate user looking at home menu for one frame, then tapping '< 退出'
    fake_hud.read_tap.side_effect = [None, _center(home.nav_btn)]

    fake_vision = Mock()
    fake_vision.camera_open = False

    with (
        patch("purin_maixcam.runtime.is_maixpy_available", return_value=True),
        patch("purin_maixcam.runtime.MaixTouchHud", return_value=fake_hud),
        patch("purin_maixcam.runtime.MaixVisionHardware", return_value=fake_vision) as v_cls,
        patch("purin_maixcam.runtime.MaixAudioCapture") as audio_cls,
    ):
        assert runtime.run() == 0
        v_cls.assert_called_once_with(cfg.vision, open_camera=False, load_detector=False)
        fake_vision.open.assert_not_called()
        fake_vision.ensure_detector.assert_not_called()
        audio_cls.assert_not_called()


def test_camera_close_resets_display_in_mmf_safe_order() -> None:
    from purin_maixcam.config import VisionConfig
    from purin_maixcam.hardware import MaixVisionHardware

    events: list[str] = []
    vhw = MaixVisionHardware(VisionConfig(), open_camera=False, load_detector=False)
    fake_hud = Mock()
    fake_hud.prepare_mmf_reset.side_effect = lambda: events.append("hud_prepare")
    fake_hud.restore_after_mmf_reset.side_effect = lambda: events.append("hud_restore")

    # When camera was never opened, closing must be a no-op without flickering Display
    vhw.close(fake_hud)
    assert events == []

    # When camera is open, Display must close BEFORE Camera.close() and restore AFTER
    fake_cam = Mock()
    fake_cam.close.side_effect = lambda: events.append("cam_close")
    vhw._cam = fake_cam
    vhw.close(fake_hud)
    assert events == ["hud_prepare", "cam_close", "hud_restore"]
    assert not vhw.camera_open

