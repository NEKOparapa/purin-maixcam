"""Main multi-threaded perception coordinator for MaixCAM Pro."""

from __future__ import annotations

import logging
import signal
import threading
import time
from datetime import datetime

from purin_maixcam.audio_detector import MusicAwareSpeechSlicer, build_default_classifier
from purin_maixcam.config import (
    DeviceCredentials,
    RuntimeConfig,
    load_credentials,
    save_credentials,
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
from purin_maixcam.uploader import SpoolUploader
from purin_maixcam.vision_tracker import PresenceTracker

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


class MaixPerceptionRuntime:
    """Coordinate QR pairing, NPU pose tracking, music-resistant speech VAD, and spool upload."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._stop = threading.Event()
        self.status = HudStatus()
        self.live: LiveCapture | None = None
        self._audio_stop = threading.Event()

    def request_stop(self) -> None:
        self._stop.set()

    def should_stop(self) -> bool:
        return self._stop.is_set() or _maix_need_exit()

    def run(self) -> int:
        if not is_maixpy_available():
            logger.error(
                "MaixPy runtime ('maix' package) not detected on this host. "
                "Deploy to MaixCAM Pro or use 'purin-maixcam pair <url>' / 'doctor'."
            )
            return 2

        vision_hw = MaixVisionHardware(self.config.vision)
        hud = MaixTouchHud(self.config.display)
        try:
            credentials = load_credentials(self.config.credentials_path)
            if credentials is None:
                credentials = self._interactive_qr_pairing(vision_hw, hud)
                if credentials is None:
                    return 0

            self.status.paired = True
            self.status.server_url = credentials.server_url
            self.status.device_id = credentials.device_id
            logger.info(
                "Purin MaixCAM online as %s -> %s",
                credentials.device_id,
                credentials.server_url,
            )

            return self._run_sensing_loops(credentials, vision_hw, hud)
        finally:
            hud.close()
            vision_hw.close()

    def _interactive_qr_pairing(
        self,
        vision_hw: MaixVisionHardware,
        hud: MaixTouchHud,
    ) -> DeviceCredentials | None:
        logger.info("No saved credentials found; entering camera QR pairing mode")
        hint = "Scan Purin Admin 'Add Device' QR code"
        last_attempt_qr = ""
        last_attempt_mono = 0.0

        while not self.should_stop():
            frame = vision_hw.read_raw_frame()
            qr_text = vision_hw.scan_qrcode(frame)
            now = time.monotonic()
            if qr_text and (qr_text != last_attempt_qr or now - last_attempt_mono >= 5.0):
                last_attempt_qr = qr_text
                last_attempt_mono = now
                try:
                    invite = parse_pairing_url(qr_text)
                    hud.render_pairing(frame, f"Pairing with {invite.server_url}...")
                    creds = redeem_pairing(invite, device_name=self.config.device_name)
                    save_credentials(self.config.credentials_path, creds)
                    logger.info("Paired successfully as %s", creds.device_id)
                    return creds
                except PairingError as exc:
                    hint = str(exc)
                    logger.warning("QR pairing failed: %s", exc)

            hud.render_pairing(frame, hint)
            time.sleep(0.05)
        return None

    def _run_sensing_loops(
        self,
        credentials: DeviceCredentials,
        vision_hw: MaixVisionHardware,
        hud: MaixTouchHud,
    ) -> int:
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
            person_absent_seconds_fn=lambda: tracker.seconds_since_person_seen(time.monotonic()),
        )

        logger.info("Audio classifier: %s", type(classifier).__name__)
        live = self.live = LiveCapture(self.config, uploader)
        uploader.start()
        live.start()
        audio_thread: threading.Thread | None = None
        frame_interval = 1.0 / max(0.5, self.config.vision.detect_fps)
        was_paused = False
        try:
            while not self.should_stop():
                loop_start = time.monotonic()
                if self.status.pausing:
                    self.status.pausing = bool(audio_thread and audio_thread.is_alive())
                if not self.status.pausing:
                    hud.poll_touch(self.status)
                if self.status.paused:
                    if not was_paused:
                        self._audio_stop.set()
                        uploader.paused.set()
                        live.pause(True)
                        vision_hw.close()
                        # Drop partial captures instead of uploading them on pause.
                        tracker = PresenceTracker(
                            self.config.vision, device_name=credentials.device_name
                        )
                        self.status.pausing = bool(audio_thread and audio_thread.is_alive())
                        was_paused = True
                    self.status.person_present = False
                    self.status.recording_speech = False
                    self.status.live_capture = ""
                    self._sync_upload_stats(uploader)
                    hud.render_status(None, self.status)
                    time.sleep(0.05)
                    continue

                if was_paused:
                    vision_hw.open()
                    uploader.paused.clear()
                    live.pause(False)
                    was_paused = False

                snapshot = live.requested == SNAPSHOT
                frame = vision_hw.read_raw_frame()
                live.vision_state(frame is not None, vision_hw.detector_ready)
                if frame is not None:
                    poses, encode_jpeg = vision_hw.detect_persons(frame)
                    if snapshot:
                        live.offer_image(encode_jpeg)
                if frame is None or not vision_hw.detector_ready:
                    self.status.sensor_error = "Vision unavailable; audio off"
                    self._audio_stop.set()
                    self.status.person_present = False
                else:
                    self.status.sensor_error = None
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
                    self.status.person_present = tracker.is_person_present
                    self.status.ambient_audio = ambient
                    self.status.music_suppressed = slicer.music_suppression_active
                    if uploader.audio_disabled.is_set() or uploader.auth_failed.is_set():
                        self._audio_stop.set()
                    elif self.config.audio.enabled and not (
                        audio_thread and audio_thread.is_alive()
                    ):
                        self._audio_stop.clear()
                        audio_thread = threading.Thread(
                            target=self._audio_worker,
                            args=(MaixAudioCapture(self.config.audio), slicer, uploader),
                            name="purin-maixcam-audio",
                            daemon=True,
                        )
                        audio_thread.start()
                self.status.live_capture = live.notice
                self._sync_upload_stats(uploader)
                hud.render_status(frame, self.status)
                if frame is not None:
                    del encode_jpeg, poses
                del frame
                elapsed = time.monotonic() - loop_start
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
        finally:
            self._stop.set()
            live.stop()
            if audio_thread is not None:
                audio_thread.join(timeout=2.0)
            if not self.status.paused:
                final_span = tracker.flush(
                    now_at=_local_now(), ambient_audio=slicer.recent_ambient_state()
                )
                if final_span is not None:
                    uploader.enqueue_camera_span(final_span)
            uploader.stop(timeout=4.0)
        return 0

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
            if not interrupted():
                final = slicer.flush(now_at=_local_now())
                if final is not None:
                    uploader.enqueue_speech_segment(final)
        finally:
            if self.live is not None:
                self.live.audio_stopped()
            self.status.recording_speech = False
            slicer.discard()
            capture.close()

    def _sync_upload_stats(self, uploader: SpoolUploader) -> None:
        self.status.pending_uploads = uploader.pending_count()
        self.status.sent_spans = uploader.stats.sent_camera_spans
        self.status.sent_audio = uploader.stats.sent_audio_segments
        if uploader.auth_failed.is_set():
            self.status.last_error = "Check pairing"
        elif uploader.audio_disabled.is_set() and self.config.audio.enabled:
            self.status.last_error = "Audio disabled on server"
        elif self.live is not None and self.live.vision_enabled is False:
            self.status.last_error = "Photos stored; vision model off"
        else:
            self.status.last_error = uploader.stats.last_error


def run_daemon(config: RuntimeConfig) -> int:
    runtime = MaixPerceptionRuntime(config)

    def _handle_signal(_signum: int, _frame: object) -> None:
        runtime.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)
    return runtime.run()
