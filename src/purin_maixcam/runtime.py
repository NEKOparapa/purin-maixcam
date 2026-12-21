"""Main multi-screen touchscreen & perception coordinator for MaixCAM Pro."""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from purin_maixcam.audio_detector import MusicAwareSpeechSlicer, build_default_classifier
from purin_maixcam.config import (
    DeviceCredentials,
    RuntimeConfig,
    delete_credentials,
    load_credentials,
    save_credentials,
    save_runtime_preferences,
)
from purin_maixcam.hardware import (
    HudStatus,
    MaixAudioCapture,
    MaixTouchHud,
    MaixVisionHardware,
    is_maixpy_available,
)
from purin_maixcam.live import SNAPSHOT, LiveCapture
from purin_maixcam.pairing import PairingError, parse_pairing_url, redeem_pairing
from purin_maixcam.ui import AppUiState, HudMetrics, resolve_tap
from purin_maixcam.uploader import SpoolUploader
from purin_maixcam.vision_tracker import PersonPose, PresenceTracker

logger = logging.getLogger(__name__)


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _maix_need_exit() -> bool:
    if not is_maixpy_available():
        return False
    try:
        from maix import app

        return bool(app.need_exit())
    except Exception:
        return False


def _make_jpeg_encoder(frame: Any, quality: int) -> Callable[[], bytes]:
    def _encode() -> bytes:
        return bytes(frame.to_jpeg(quality=quality).to_bytes())

    return _encode


def _request_maix_exit() -> None:
    if not is_maixpy_available():
        return
    try:
        from maix import app

        if hasattr(app, "set_exit_flag"):
            app.set_exit_flag(True)
    except Exception:
        pass


class MaixPerceptionRuntime:
    """Coordinate 3-icon home launcher, QR pairing, MCP connectors, and room perception."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._stop = threading.Event()
        self.status = HudStatus()
        self.live: LiveCapture | None = None
        self._audio_stop = threading.Event()
        self._passive_audio_enabled = True

    def request_stop(self) -> None:
        self._stop.set()

    def should_stop(self) -> bool:
        return self._stop.is_set() or _maix_need_exit()

    def _load_saved_credentials(self) -> DeviceCredentials | None:
        try:
            return load_credentials(self.config.credentials_path)
        except Exception as exc:
            logger.warning("Failed to read credentials.json: %s", exc)
            return None

    def _pending_spool_for(self, creds: DeviceCredentials | None) -> int:
        if creds is None:
            return 0
        folder = self.config.spool_dir / creds.spool_owner
        if not folder.is_dir():
            return 0
        return sum(1 for _ in folder.glob("*.meta.json"))

    def _sync_ui_from_config(
        self, ui: AppUiState, creds: DeviceCredentials | None
    ) -> None:
        ui.paired = creds is not None
        ui.device_name = creds.device_name if creds else self.config.device_name
        ui.server_url = creds.server_url if creds else ""
        ui.device_id = creds.device_id if creds else ""
        ui.allow_snapshot = self.config.allow_snapshot is True
        ui.allow_listen = self.config.allow_listen is True
        ui.collect_vision = self.config.collect_vision is True
        ui.collect_audio = self.config.collect_audio is True
        ui.audio_hw_enabled = self.config.audio.enabled is True

    def _persist_prefs(self, ui: AppUiState) -> None:
        try:
            save_runtime_preferences(self.config)
        except OSError as exc:
            logger.warning("Failed to save config.json: %s", exc)
            ui.feedback = f"保存设置失败: {type(exc).__name__}"
            ui.feedback_error = True

    def run(self) -> int:
        if not is_maixpy_available():
            logger.error(
                "MaixPy runtime ('maix' package) not detected on this host. "
                "Deploy to MaixCAM Pro or use 'purin-maixcam pair <url>' / 'doctor'."
            )
            return 2

        # Open touchscreen display first; keep camera and microphone closed on Home Menu.
        hud = MaixTouchHud(self.config.display)
        vision_hw = MaixVisionHardware(
            self.config.vision, open_camera=False, load_detector=False
        )
        credentials = self._load_saved_credentials()
        ui = AppUiState(screen="home")
        self._sync_ui_from_config(ui, credentials)
        ui.metrics.pending_uploads = self._pending_spool_for(credentials)

        try:
            while not self.should_stop():
                if ui.screen == "home":
                    # Guarantee sensors remain off while browsing the 3-icon home menu.
                    vision_hw.close(hud)
                    self._sync_ui_from_config(ui, credentials)
                    ui.metrics.pending_uploads = self._pending_spool_for(credentials)
                    self._run_home_screen(ui, hud)
                elif ui.screen == "pairing":
                    vision_hw.close(hud)
                    credentials = self._run_pairing_info_screen(ui, hud, credentials)
                elif ui.screen == "pairing_qr":
                    credentials = self._run_pairing_qr_screen(ui, vision_hw, hud, credentials)
                elif ui.screen == "connectors":
                    self._run_connectors_screen(ui, vision_hw, hud, credentials)
                elif ui.screen == "collection":
                    self._run_collection_screen(ui, vision_hw, hud, credentials)
                else:
                    ui.screen = "home"
            return 0
        finally:
            vision_hw.close_all()
            hud.close()

    def _run_home_screen(self, ui: AppUiState, hud: MaixTouchHud) -> None:
        hud.wake_screen()
        while not self.should_stop() and ui.screen == "home":
            tap = hud.read_tap(allow_auto_dim=False)
            if tap is not None:
                action = resolve_tap(
                    ui, hud.width, hud.height, tap[0], tap[1], now_mono=time.monotonic()
                )
                if action == "exit_app":
                    _request_maix_exit()
                    self.request_stop()
                    return
                if action == "open_pairing":
                    ui.feedback = ""
                    ui.feedback_error = False
                    ui.unpair_confirm_until = 0.0
                    ui.screen = "pairing"
                    return
                if action == "open_connectors":
                    ui.screen = "connectors"
                    return
                if action == "open_collection":
                    ui.screen = "collection"
                    return
            hud.render_ui(ui)
            time.sleep(0.035)

    def _run_pairing_info_screen(
        self,
        ui: AppUiState,
        hud: MaixTouchHud,
        credentials: DeviceCredentials | None,
    ) -> DeviceCredentials | None:
        hud.wake_screen()
        self._sync_ui_from_config(ui, credentials)
        while not self.should_stop() and ui.screen == "pairing":
            now = time.monotonic()
            if ui.unpair_confirm_until > 0 and now >= ui.unpair_confirm_until:
                ui.unpair_confirm_until = 0.0

            tap = hud.read_tap(allow_auto_dim=False)
            if tap is not None:
                action = resolve_tap(ui, hud.width, hud.height, tap[0], tap[1], now_mono=now)
                if action == "go_home":
                    ui.unpair_confirm_until = 0.0
                    ui.screen = "home"
                    return credentials
                if action == "open_pairing_qr":
                    ui.unpair_confirm_until = 0.0
                    ui.qr_hint = "请将 Purin 管理后台「添加设备」二维码对准取景框"
                    ui.screen = "pairing_qr"
                    return credentials
                if action == "unpair_arm":
                    ui.unpair_confirm_until = now + 4.0
                    ui.feedback = "请在 4 秒内再次点击右侧红色按钮确认解除配对"
                    ui.feedback_error = False
                elif action == "unpair_confirm":
                    delete_credentials(self.config.credentials_path)
                    credentials = None
                    ui.unpair_confirm_until = 0.0
                    self._sync_ui_from_config(ui, None)
                    ui.feedback = "已解除设备配对，原有待传队列已隔离"
                    ui.feedback_error = False

            hud.render_ui(ui)
            time.sleep(0.035)
        return credentials

    def _run_pairing_qr_screen(
        self,
        ui: AppUiState,
        vision_hw: MaixVisionHardware,
        hud: MaixTouchHud,
        credentials: DeviceCredentials | None,
    ) -> DeviceCredentials | None:
        hud.wake_screen()
        last_attempt_qr = ""
        last_attempt_mono = 0.0
        try:
            vision_hw.open()
        except Exception as exc:
            logger.warning("Failed to open camera for QR pairing: %s", exc)
            ui.feedback = f"相机打开失败: {exc}"
            ui.feedback_error = True
            ui.screen = "pairing"
            return credentials

        try:
            while not self.should_stop() and ui.screen == "pairing_qr":
                tap = hud.read_tap(allow_auto_dim=False)
                if tap is not None:
                    action = resolve_tap(
                        ui, hud.width, hud.height, tap[0], tap[1], now_mono=time.monotonic()
                    )
                    if action in ("open_pairing", "go_home"):
                        ui.screen = "pairing"
                        return credentials

                frame = vision_hw.read_raw_frame()
                qr_text = vision_hw.scan_qrcode(frame)
                now = time.monotonic()
                if qr_text and (qr_text != last_attempt_qr or now - last_attempt_mono >= 5.0):
                    last_attempt_qr = qr_text
                    last_attempt_mono = now
                    try:
                        invite = parse_pairing_url(qr_text)
                        ui.qr_hint = f"正在配对 {invite.server_url} …"
                        hud.render_ui(ui, frame, force_wake=True)
                        creds = redeem_pairing(invite, device_name=self.config.device_name)
                        save_credentials(self.config.credentials_path, creds)
                        logger.info("Paired successfully as %s", creds.device_id)
                        credentials = creds
                        self._sync_ui_from_config(ui, creds)
                        ui.feedback = f"配对成功：{creds.device_id}"
                        ui.feedback_error = False
                        ui.screen = "pairing"
                        return credentials
                    except PairingError as exc:
                        ui.qr_hint = f"配对失败: {exc}"
                        logger.warning("QR pairing failed: %s", exc)

                hud.render_ui(ui, frame)
                time.sleep(0.04)
            return credentials
        finally:
            vision_hw.close(hud if not self.should_stop() else None)

    def _run_connectors_screen(
        self,
        ui: AppUiState,
        vision_hw: MaixVisionHardware,
        hud: MaixTouchHud,
        credentials: DeviceCredentials | None,
    ) -> None:
        """Manage MCP tool toggles and serve on-demand snapshot/listen without passive capture."""
        hud.wake_screen()
        self._sync_ui_from_config(ui, credentials)
        self._passive_audio_enabled = False
        slicer = MusicAwareSpeechSlicer(
            self.config.audio,
            build_default_classifier(self.config.resolve_yamnet_path()),
        )

        uploader: SpoolUploader | None = None
        live: LiveCapture | None = None
        audio_thread: threading.Thread | None = None

        def stop_standby(*, restore_hud: bool = True) -> None:
            nonlocal uploader, live, audio_thread
            self._audio_stop.set()
            if live is not None:
                live.stop()
                live = None
            self.live = None
            if audio_thread is not None:
                audio_thread.join(timeout=1.5)
                audio_thread = None
            if uploader is not None:
                uploader.stop(timeout=2.0)
                uploader = None
            vision_hw.close(hud if restore_hud and not self.should_stop() else None)

        try:
            while not self.should_stop() and ui.screen == "connectors":
                want_snap = self.config.allow_snapshot is True
                want_listen = (
                    self.config.allow_listen is True and self.config.audio.enabled is True
                )
                standby_wanted = credentials is not None and (want_snap or want_listen)

                tap = hud.read_tap(allow_auto_dim=standby_wanted)
                if tap is not None:
                    action = resolve_tap(
                        ui, hud.width, hud.height, tap[0], tap[1], now_mono=time.monotonic()
                    )
                    if action == "go_home":
                        ui.screen = "home"
                        return
                    if action == "open_pairing_qr":
                        ui.qr_hint = "请将 Purin 管理后台「添加设备」二维码对准取景框"
                        ui.screen = "pairing_qr"
                        return
                    if action == "toggle_snapshot":
                        self.config.allow_snapshot = not self.config.allow_snapshot
                        self._sync_ui_from_config(ui, credentials)
                        self._persist_prefs(ui)
                        if live is not None:
                            live.notify_changed()
                        continue
                    if action == "toggle_listen" and self.config.audio.enabled:
                        self.config.allow_listen = not self.config.allow_listen
                        self._sync_ui_from_config(ui, credentials)
                        self._persist_prefs(ui)
                        if live is not None:
                            live.notify_changed()
                        continue
                    if action == "screen_off":
                        hud.sleep_screen()

                if not standby_wanted:
                    stop_standby()
                    ui.connector_active = False
                    ui.connector_status = ""
                    hud.render_ui(ui)
                    time.sleep(0.04)
                    continue

                assert credentials is not None
                if uploader is None or live is None:
                    uploader = SpoolUploader(
                        self.config.spool_dir,
                        credentials,
                        self.config.upload,
                        opus_bitrate=self.config.audio.opus_bitrate,
                    )
                    live = self.live = LiveCapture(self.config, uploader)
                    uploader.start()
                    live.start()

                live.set_expected_sensors(vision=True, audio=want_listen)
                if not vision_hw.camera_open:
                    vision_hw.open()
                det_ok = vision_hw.ensure_detector() if want_listen else True

                frame = vision_hw.read_raw_frame()
                live.vision_state(frame is not None, det_ok)
                if frame is not None and live.requested == SNAPSHOT:
                    live.offer_image(_make_jpeg_encoder(frame, self.config.vision.jpeg_quality))

                audio_blocked = uploader.audio_disabled.is_set() or uploader.auth_failed.is_set()
                if not want_listen or audio_blocked:
                    self._audio_stop.set()
                elif not (audio_thread and audio_thread.is_alive()):
                    self._audio_stop.clear()
                    audio_thread = threading.Thread(
                        target=self._audio_worker,
                        args=(MaixAudioCapture(self.config.audio), slicer, uploader),
                        name="purin-maixcam-conn-audio",
                        daemon=True,
                    )
                    audio_thread.start()

                ui.connector_active = True
                if live.notice:
                    ui.connector_status = f"主 Agent 正在调用: {live.notice}"
                    hud.wake_screen()
                elif uploader.auth_failed.is_set():
                    ui.connector_status = "设备凭证失效，请前往「设备配对」重新扫码"
                elif want_listen and uploader.audio_disabled.is_set():
                    ui.connector_status = (
                        "主动拍照已待命 · 服务端未开启语音感知，短时收音暂不可用"
                        if want_snap
                        else "服务端未开启语音感知 (events.perception.audio)，短时收音待激活"
                    )
                else:
                    ready_names = []
                    if want_snap:
                        ready_names.append("主动拍照")
                    if want_listen:
                        ready_names.append("短时收音")
                    ui.connector_status = f"在线待命中 · 已就绪: {' + '.join(ready_names)}"

                del frame
                hud.render_ui(ui)
                time.sleep(0.08)
        finally:
            stop_standby(restore_hud=not self.should_stop())
            ui.connector_active = False
            ui.connector_status = ""

    def _run_collection_screen(
        self,
        ui: AppUiState,
        vision_hw: MaixVisionHardware,
        hud: MaixTouchHud,
        credentials: DeviceCredentials | None,
    ) -> None:
        """Run interactive room vision & speech perception screen with live toggles."""
        hud.wake_screen()
        self._sync_ui_from_config(ui, credentials)

        if credentials is None:
            while not self.should_stop() and ui.screen == "collection":
                tap = hud.read_tap(allow_auto_dim=False)
                if tap is not None:
                    action = resolve_tap(
                        ui, hud.width, hud.height, tap[0], tap[1], now_mono=time.monotonic()
                    )
                    if action == "go_home":
                        ui.screen = "home"
                        return
                    if action == "open_pairing_qr":
                        ui.qr_hint = "请将 Purin 管理后台「添加设备」二维码对准取景框"
                        ui.screen = "pairing_qr"
                        return
                hud.render_ui(ui)
                time.sleep(0.04)
            return

        metrics = HudMetrics()
        ui.metrics = metrics
        ui.poses = ()
        tracker = PresenceTracker(self.config.vision, device_name=credentials.device_name)
        uploader = SpoolUploader(
            self.config.spool_dir,
            credentials,
            self.config.upload,
            opus_bitrate=self.config.audio.opus_bitrate,
        )
        classifier = build_default_classifier(self.config.resolve_yamnet_path())
        slicer = MusicAwareSpeechSlicer(
            self.config.audio,
            classifier,
            person_absent_seconds_fn=lambda: (
                tracker.seconds_since_person_seen(time.monotonic())
                if self.config.collect_vision
                else None
            ),
        )
        logger.info("Collection started; audio classifier: %s", type(classifier).__name__)
        live = self.live = LiveCapture(self.config, uploader)
        self._passive_audio_enabled = (
            self.config.collect_audio is True and self.config.audio.enabled is True
        )
        uploader.start()
        live.start()

        audio_thread: threading.Thread | None = None
        frame_interval = 1.0 / max(0.5, self.config.vision.detect_fps)
        was_paused = False

        try:
            while not self.should_stop() and ui.screen == "collection":
                loop_start = time.monotonic()
                if metrics.pausing:
                    metrics.pausing = bool(audio_thread and audio_thread.is_alive())

                allow_dim = not metrics.paused and (
                    self.config.collect_vision
                    or self.config.collect_audio
                    or self.config.allow_snapshot
                    or self.config.allow_listen
                )
                tap = None if metrics.pausing else hud.read_tap(allow_auto_dim=allow_dim)
                if tap is not None:
                    action = resolve_tap(
                        ui, hud.width, hud.height, tap[0], tap[1], now_mono=loop_start
                    )
                    if action == "go_home":
                        ui.screen = "home"
                        break
                    if action == "toggle_vision":
                        self.config.collect_vision = not self.config.collect_vision
                        self._sync_ui_from_config(ui, credentials)
                        self._persist_prefs(ui)
                        if not self.config.collect_vision:
                            # Reset incomplete presence span when turning vision off
                            tracker = PresenceTracker(
                                self.config.vision, device_name=credentials.device_name
                            )
                            ui.poses = ()
                            metrics.person_present = False
                        live.notify_changed()
                    elif action == "toggle_audio" and self.config.audio.enabled:
                        self.config.collect_audio = not self.config.collect_audio
                        self._passive_audio_enabled = self.config.collect_audio is True
                        self._sync_ui_from_config(ui, credentials)
                        self._persist_prefs(ui)
                        if not self.config.collect_audio:
                            slicer.discard()
                            metrics.recording_speech = False
                        live.notify_changed()
                    elif action == "toggle_pause":
                        metrics.paused = not metrics.paused
                    elif action == "screen_off":
                        hud.sleep_screen()

                if metrics.paused:
                    if not was_paused:
                        self._audio_stop.set()
                        uploader.paused.set()
                        live.pause(True)
                        vision_hw.close(hud)
                        tracker = PresenceTracker(
                            self.config.vision, device_name=credentials.device_name
                        )
                        ui.poses = ()
                        metrics.pausing = bool(audio_thread and audio_thread.is_alive())
                        was_paused = True
                    metrics.person_present = False
                    metrics.recording_speech = False
                    metrics.live_capture = ""
                    self._sync_metrics(metrics, uploader, live)
                    hud.render_ui(ui, None)
                    time.sleep(0.05)
                    continue

                if was_paused:
                    uploader.paused.clear()
                    live.pause(False)
                    was_paused = False

                want_listen = (
                    self.config.allow_listen is True and self.config.audio.enabled is True
                )
                want_cam = (
                    self.config.collect_vision
                    or self.config.allow_snapshot
                    or want_listen
                )
                want_det = self.config.collect_vision or want_listen
                want_mic = self.config.audio.enabled and (
                    self.config.collect_audio or want_listen
                )
                self._passive_audio_enabled = (
                    self.config.collect_audio is True and self.config.audio.enabled is True
                )
                live.set_expected_sensors(vision=want_cam, audio=want_mic)

                frame: Any = None
                poses: list[PersonPose] = []
                if want_cam:
                    if not vision_hw.camera_open:
                        vision_hw.open()
                    det_ready = vision_hw.ensure_detector() if want_det else True
                    snapshot = live.requested == SNAPSHOT
                    frame = vision_hw.read_raw_frame()
                    live.vision_state(frame is not None, det_ready)

                    if frame is not None:
                        if self.config.collect_vision:
                            poses, encode_jpeg = vision_hw.detect_persons(frame)
                            ui.poses = tuple(poses)
                        else:
                            ui.poses = ()
                            encode_jpeg = _make_jpeg_encoder(
                                frame, self.config.vision.jpeg_quality
                            )
                        if snapshot:
                            live.offer_image(encode_jpeg)

                    if frame is None or (want_det and not det_ready):
                        metrics.sensor_error = "相机或 NPU 不可用，音频已暂停"
                        self._audio_stop.set()
                        metrics.person_present = False
                        ui.poses = ()
                    else:
                        metrics.sensor_error = None
                        if self.config.collect_vision:
                            ambient = slicer.recent_ambient_state()
                            completed_span = (
                                None
                                if snapshot
                                else tracker.observe(
                                    poses,
                                    now_mono=time.monotonic(),
                                    now_at=_local_now(),
                                    encode_jpeg=encode_jpeg,
                                    ambient_audio=ambient,
                                )
                            )
                            if completed_span is not None:
                                uploader.enqueue_camera_span(completed_span)
                            metrics.person_present = tracker.is_person_present
                            metrics.ambient_audio = ambient
                        else:
                            metrics.person_present = False
                        del encode_jpeg
                else:
                    if vision_hw.camera_open:
                        vision_hw.close(hud)
                    live.vision_state(False, vision_hw.detector_ready)
                    metrics.sensor_error = None
                    metrics.person_present = False
                    ui.poses = ()

                can_run_mic = (
                    want_mic
                    and metrics.sensor_error is None
                    and not uploader.audio_disabled.is_set()
                    and not uploader.auth_failed.is_set()
                )
                if not can_run_mic:
                    self._audio_stop.set()
                elif not (audio_thread and audio_thread.is_alive()):
                    self._audio_stop.clear()
                    audio_thread = threading.Thread(
                        target=self._audio_worker,
                        args=(MaixAudioCapture(self.config.audio), slicer, uploader),
                        name="purin-maixcam-audio",
                        daemon=True,
                    )
                    audio_thread.start()

                metrics.music_suppressed = slicer.music_suppression_active
                metrics.recording_speech = slicer.recording and self._passive_audio_enabled
                metrics.live_capture = live.notice
                self._sync_metrics(metrics, uploader, live)
                hud.render_ui(ui, frame, force_wake=bool(metrics.live_capture))

                del poses, frame
                elapsed = time.monotonic() - loop_start
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
        finally:
            self._audio_stop.set()
            live.stop()
            self.live = None
            if audio_thread is not None:
                audio_thread.join(timeout=2.0)
            if not metrics.paused and self.config.collect_vision:
                final_span = tracker.flush(
                    now_at=_local_now(), ambient_audio=slicer.recent_ambient_state()
                )
                if final_span is not None:
                    uploader.enqueue_camera_span(final_span)
            uploader.stop(timeout=3.0)
            vision_hw.close(hud if not self.should_stop() else None)
            ui.poses = ()
            metrics.paused = False
            metrics.pausing = False

    def _audio_worker(
        self,
        capture: MaixAudioCapture,
        slicer: MusicAwareSpeechSlicer,
        uploader: SpoolUploader,
    ) -> None:
        def interrupted() -> bool:
            return self.status.paused or self._audio_stop.is_set()

        def done() -> bool:
            return interrupted() or self.should_stop()

        try:
            while not done():
                try:
                    in_live_audio = False
                    for pcm_20ms in capture.frames(done):
                        if done():
                            break
                        if self.live is not None and self.live.offer_audio(pcm_20ms):
                            if not in_live_audio:
                                slicer.discard()
                                self.status.recording_speech = False
                                in_live_audio = True
                            continue
                        in_live_audio = False
                        if not self._passive_audio_enabled:
                            continue
                        seg = slicer.push_frame(pcm_20ms, now_at=_local_now())
                        self.status.recording_speech = slicer.recording
                        if seg is not None and not interrupted():
                            uploader.enqueue_speech_segment(seg)
                except Exception as exc:
                    if not done():
                        logger.warning("Audio stream interrupted: %s", exc)
                if not done():
                    if self.live is not None:
                        self.live.audio_stopped()
                    slicer.discard()
                    self._audio_stop.wait(2)
            if not interrupted() and self._passive_audio_enabled:
                final = slicer.flush(now_at=_local_now())
                if final is not None:
                    uploader.enqueue_speech_segment(final)
        finally:
            if self.live is not None:
                self.live.audio_stopped()
            self.status.recording_speech = False
            slicer.discard()
            capture.close()

    def _sync_metrics(
        self,
        metrics: HudMetrics,
        uploader: SpoolUploader,
        live: LiveCapture | None,
    ) -> None:
        metrics.pending_uploads = uploader.pending_count()
        metrics.sent_spans = uploader.stats.sent_camera_spans
        metrics.sent_audio = uploader.stats.sent_audio_segments
        if uploader.auth_failed.is_set():
            metrics.last_error = "凭证失效，请检查配对"
        elif (
            uploader.audio_disabled.is_set()
            and self.config.audio.enabled
            and (self.config.collect_audio or self.config.allow_listen)
        ):
            metrics.last_error = "服务端未开启语音感知"
        elif live is not None and live.vision_enabled is False and self.config.collect_vision:
            metrics.last_error = "关键帧已暂存；服务端视觉识别未开启"
        else:
            metrics.last_error = uploader.stats.last_error


def run_daemon(config: RuntimeConfig) -> int:
    runtime = MaixPerceptionRuntime(config)

    def _handle_signal(_signum: int, _frame: object) -> None:
        runtime.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)
    return runtime.run()
