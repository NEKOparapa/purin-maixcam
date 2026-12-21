"""MaixCAM Pro hardware drivers (Camera, YOLOv8-Pose NPU, Audio Recorder, Touchscreen HUD)."""

from __future__ import annotations

import gc
import logging
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from purin_maixcam.config import AudioConfig, DisplayConfig, VisionConfig
from purin_maixcam.ui import AppUiState, MaixCanvasRenderer
from purin_maixcam.vision_tracker import AmbientAudioKind, PersonPose

logger = logging.getLogger(__name__)


def is_maixpy_available() -> bool:
    try:
        import maix  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass(slots=True)
class HudStatus:
    paired: bool = False
    pausing: bool = False
    live_capture: str = ""
    sensor_error: str | None = None
    server_url: str = ""
    device_id: str = ""
    paused: bool = False
    person_present: bool = False
    ambient_audio: AmbientAudioKind = "quiet"
    music_suppressed: bool = False
    recording_speech: bool = False
    pending_uploads: int = 0
    sent_spans: int = 0
    sent_audio: int = 0
    last_error: str | None = None
    pairing_hint: str = "请在 Purin 管理后台点击「添加设备」，将二维码对准取景框"


class MaixVisionHardware:
    """MaixCAM Pro camera + NPU YOLOv8-Pose / YOLOv8n driver with lazy opening & JPEG encoding."""

    def __init__(
        self,
        config: VisionConfig,
        *,
        open_camera: bool = True,
        load_detector: bool = True,
    ) -> None:
        self.config = config
        self._cam: Any = None
        self._detector: Any = None
        self._detector_attempted = False
        self._is_pose_model = False
        if open_camera:
            self.open()
        if load_detector:
            self.ensure_detector()

    @property
    def camera_open(self) -> bool:
        return self._cam is not None

    @property
    def detector_ready(self) -> bool:
        return self._detector is not None

    def open(self) -> None:
        from maix import camera

        if self._cam is None:
            self._cam = camera.Camera(self.config.camera_width, self.config.camera_height)

    def ensure_detector(self) -> bool:
        if self._detector is not None:
            return True
        if self._detector_attempted:
            return False
        self._detector_attempted = True
        from maix import nn

        for candidate in self.config.pose_model_paths:
            if Path(candidate).is_file():
                try:
                    self._detector = nn.YOLOv8(model=candidate, dual_buff=False)
                    self._is_pose_model = "pose" in Path(candidate).name.lower()
                    logger.info("Loaded MaixCAM NPU model: %s", candidate)
                    break
                except Exception as exc:
                    logger.warning("Failed to load model %s: %s", candidate, exc)

        if self._detector is None:
            logger.error("No working person detector. Passive sensing disabled.")
        return self._detector is not None

    def read_raw_frame(self) -> Any:
        if self._cam is None:
            return None
        return self._cam.read()

    def scan_qrcode(self, frame: Any) -> str | None:
        if frame is None:
            return None
        codes = frame.find_qrcodes()
        for code in codes:
            payload = code.payload()
            if isinstance(payload, bytes):
                payload = payload.decode("utf-8", errors="ignore")
            if isinstance(payload, str) and "purin-pair=" in payload:
                return payload
        return None

    def detect_persons(self, frame: Any) -> tuple[list[PersonPose], Callable[[], bytes]]:
        if frame is None:
            return [], lambda: b""

        width = float(max(1, frame.width()))
        height = float(max(1, frame.height()))
        poses: list[PersonPose] = []

        if self._detector is not None:
            objs = self._detector.detect(
                frame,
                conf_th=self.config.person_conf_threshold,
                iou_th=0.45,
            )
            for obj in objs:
                if int(getattr(obj, "class_id", 0)) != 0:
                    continue
                score = float(obj.score)
                bx = max(0.0, min(1.0, float(obj.x) / width))
                by = max(0.0, min(1.0, float(obj.y) / height))
                bw = max(0.0, min(1.0 - bx, float(obj.w) / width))
                bh = max(0.0, min(1.0 - by, float(obj.h) / height))

                keypoints: list[tuple[float, float, float]] = []
                raw_pts = getattr(obj, "points", None)
                if self._is_pose_model and raw_pts:
                    pts_list = list(raw_pts)
                    for idx in range(0, len(pts_list) - 1, 2):
                        px, py = float(pts_list[idx]), float(pts_list[idx + 1])
                        if px < 0 or py < 0:
                            keypoints.append((0.0, 0.0, 0.0))
                        else:
                            keypoints.append(
                                (
                                    max(0.0, min(1.0, px / width)),
                                    max(0.0, min(1.0, py / height)),
                                    score,
                                )
                            )
                poses.append(
                    PersonPose(
                        score=score,
                        bbox=(bx, by, bw, bh),
                        keypoints=tuple(keypoints),
                    )
                )

        def encode_jpeg() -> bytes:
            jpeg_img = frame.to_jpeg(quality=self.config.jpeg_quality)
            return bytes(jpeg_img.to_bytes())

        return poses, encode_jpeg

    def close(self, hud: MaixTouchHud | None = None) -> None:
        if self._cam is None:
            return
        # MaixPy's Camera.close() deinitializes the shared CVI MMF VB pool, invalidating any open
        # Display channel. Close Display & NPU handles first, release Camera, then recreate Display.
        if hud is not None:
            hud.prepare_mmf_reset()
        self._detector = None
        self._detector_attempted = False
        cam, self._cam = self._cam, None
        try:
            if hasattr(cam, "close"):
                cam.close()
        finally:
            del cam
            gc.collect()
            if hud is not None:
                hud.restore_after_mmf_reset()

    def close_all(self) -> None:
        self.close(None)
        self._detector = None
        self._detector_attempted = False


class MaixAudioCapture:
    """Yield exact 20 ms (640-byte) 16 kHz mono s16le PCM frames from ALSA or maix.audio."""

    FRAME_BYTES = 640  # 320 samples * 2 bytes

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[bytes] | None = None
        self._recorder: Any = None

    def frames(self, should_stop: Callable[[], bool]) -> Iterator[bytes]:
        try:
            yield from self._frames(should_stop)
        finally:
            self.close()

    def _frames(self, should_stop: Callable[[], bool]) -> Iterator[bytes]:
        if self.config.alsa_device:
            yield from self._alsa_frames(self.config.alsa_device, should_stop)
            return

        if is_maixpy_available():
            yield from self._maix_recorder_frames(should_stop)
            return

        yield from self._alsa_frames("default", should_stop)

    def _maix_recorder_frames(self, should_stop: Callable[[], bool]) -> Iterator[bytes]:
        from maix import audio

        recorder = audio.Recorder(sample_rate=self.config.sample_rate, channel=1)
        recorder.volume(85)
        if hasattr(recorder, "reset"):
            recorder.reset(True)
        self._recorder = recorder
        buf = bytearray()

        while not should_stop():
            try:
                chunk = bytes(recorder.record(20))
            except TypeError:
                chunk = bytes(recorder.record())
            if not chunk:
                time.sleep(0.005)
                continue
            buf.extend(chunk)
            while len(buf) >= self.FRAME_BYTES:
                out = bytes(buf[: self.FRAME_BYTES])
                del buf[: self.FRAME_BYTES]
                yield out

    def _alsa_frames(self, device: str, should_stop: Callable[[], bool]) -> Iterator[bytes]:
        cmd = [
            "arecord",
            "-q",
            "-D",
            device,
            "-f",
            "S16_LE",
            "-r",
            str(self.config.sample_rate),
            "-c",
            "1",
            "-t",
            "raw",
        ]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
        )
        assert self._proc.stdout is not None
        try:
            import select

            buf = bytearray()
            while not should_stop():
                if not select.select([self._proc.stdout], [], [], 0.1)[0]:
                    if self._proc.poll() is not None:
                        break
                    continue
                chunk = self._proc.stdout.read(self.FRAME_BYTES - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) == self.FRAME_BYTES:
                    yield bytes(buf)
                    buf.clear()
        finally:
            self.close()

    def close(self) -> None:
        recorder, self._recorder = self._recorder, None
        if recorder is not None and hasattr(recorder, "reset"):
            recorder.reset(False)
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            if self._proc.stdout:
                self._proc.stdout.close()
            self._proc = None


class MaixTouchHud:
    """Unobtrusive touchscreen UI for MaixCAM Pro with auto-dim night mode and privacy pause."""

    def __init__(self, config: DisplayConfig) -> None:
        self.config = config
        self._disp: Any = None
        self._ts: Any = None
        self._image_mod: Any = None
        self._renderer: MaixCanvasRenderer | None = None
        self._awake = True
        self._awake_backlight = 70
        self._last_touch_mono = time.monotonic()
        self._was_pressed = False

        if not config.enabled or not is_maixpy_available():
            return
        try:
            from maix import display, image, touchscreen

            self._disp = display.Display()
            self._image_mod = image
            self._renderer = MaixCanvasRenderer(image)
            if hasattr(self._disp, "get_backlight"):
                try:
                    cur = int(self._disp.get_backlight())
                    if cur > 10:
                        self._awake_backlight = cur
                except Exception:
                    pass
            try:
                self._ts = touchscreen.TouchScreen()
            except Exception:
                self._ts = None
        except Exception as exc:
            logger.warning("MaixCAM display unavailable: %s", exc)
            self._disp = None
            self._renderer = None

    @property
    def width(self) -> int:
        return int(self._disp.width()) if self._disp is not None else 640

    @property
    def height(self) -> int:
        return int(self._disp.height()) if self._disp is not None else 480

    @property
    def awake(self) -> bool:
        return self._awake

    def prepare_mmf_reset(self) -> None:
        """Close VO handle before Camera.close() tears down the shared CVI MMF VB pool."""
        if self._disp is not None:
            disp, self._disp = self._disp, None
            try:
                if hasattr(disp, "close"):
                    disp.close()
            except Exception:
                pass
            del disp

    def restore_after_mmf_reset(self) -> None:
        """Recreate Display() constructor so _mmf_init reallocates the VO VB pool."""
        if not self.config.enabled or not is_maixpy_available() or self._disp is not None:
            return
        try:
            from maix import display

            self._disp = display.Display()
            if not self._awake:
                self._set_backlight(False)
        except Exception as exc:
            logger.warning("Failed to restore MaixCAM display after camera close: %s", exc)
            self._disp = None

    def wake_screen(self) -> None:
        self._last_touch_mono = time.monotonic()
        if not self._awake:
            self._set_backlight(True)

    def sleep_screen(self) -> None:
        self._set_backlight(False)

    def read_tap(self, *, allow_auto_dim: bool) -> tuple[int, int] | None:
        """Return (x, y) on touch press edge; consume wake tap when dimmed."""
        if self._disp is None:
            return None
        now = time.monotonic()
        tap: tuple[int, int] | None = None
        if self._ts is not None:
            try:
                x, y, pressed = self._ts.read()
            except Exception:
                pressed = False
                x = y = 0
            if pressed and not self._was_pressed:
                self._last_touch_mono = now
                if not self._awake:
                    self._set_backlight(True)
                else:
                    tap = (int(x), int(y))
            self._was_pressed = bool(pressed)

        if (
            allow_auto_dim
            and self._awake
            and self.config.auto_dim_seconds > 0
            and now - self._last_touch_mono >= self.config.auto_dim_seconds
        ):
            self._set_backlight(False)
        return tap

    def render_ui(
        self,
        state: AppUiState,
        frame: Any = None,
        *,
        force_wake: bool = False,
    ) -> None:
        if force_wake:
            self.wake_screen()
        if self._disp is None or self._renderer is None or not self._awake:
            return
        canvas = self._renderer.render(state, self.width, self.height, frame)
        self._disp.show(canvas)

    def poll_touch(self, status: HudStatus) -> None:
        """Handle touch events: wake dimmed screen, toggle privacy pause, or manual dim."""
        if self._disp is None or self._ts is None:
            return
        now = time.monotonic()
        try:
            x, y, pressed = self._ts.read()
        except Exception:
            return

        if pressed and not self._was_pressed:
            self._last_touch_mono = now
            if not self._awake:
                self._set_backlight(True)
            else:
                h = self._disp.height()
                w = self._disp.width()
                # Bottom bar buttons: left half = Privacy Pause/Resume, right half = Sleep Screen
                if y >= int(h * 0.80):
                    if x < w // 2:
                        status.paused = not status.paused
                    else:
                        self._set_backlight(False)
        self._was_pressed = bool(pressed)

        if (
            self._awake
            and status.paired
            and self.config.auto_dim_seconds > 0
            and now - self._last_touch_mono >= self.config.auto_dim_seconds
        ):
            self._set_backlight(False)

    def _set_backlight(self, awake: bool) -> None:
        self._awake = awake
        if self._disp is not None and hasattr(self._disp, "set_backlight"):
            try:
                self._disp.set_backlight(self._awake_backlight if awake else 0)
            except Exception:
                pass

    def render_pairing(self, frame: Any, hint: str) -> None:
        if self._disp is None or self._image_mod is None:
            return
        if not self._awake:
            self._set_backlight(True)
        image = self._image_mod
        canvas = (
            frame.copy()
            if frame is not None
            else image.Image(self._disp.width(), self._disp.height())
        )
        w, h = canvas.width(), canvas.height()
        box = min(w, h) // 2
        bx, by = (w - box) // 2, (h - box) // 2
        canvas.draw_rect(bx, by, box, box, image.Color.from_rgb(234, 88, 12), thickness=3)
        canvas.draw_rect(0, 0, w, 46, image.Color.from_rgb(24, 24, 27), thickness=-1)
        canvas.draw_string(
            16, 12, "Purin MaixCAM Pro · QR Pairing", image.Color.from_rgb(250, 250, 250)
        )
        canvas.draw_rect(0, h - 44, w, 44, image.Color.from_rgb(24, 24, 27), thickness=-1)
        canvas.draw_string(16, h - 32, hint[:48], image.Color.from_rgb(212, 212, 216))
        self._disp.show(canvas)

    def render_status(self, frame: Any, status: HudStatus) -> None:
        if status.live_capture:
            self._last_touch_mono = time.monotonic()
            if not self._awake:
                self._set_backlight(True)
        if self._disp is None or self._image_mod is None or not self._awake:
            return
        image = self._image_mod
        w, h = self._disp.width(), self._disp.height()
        if frame is not None and not status.paused and self.config.show_live_preview_when_awake:
            canvas = frame.resize(w, h)
        else:
            canvas = image.Image(w, h)
            canvas.draw_rect(0, 0, w, h, image.Color.from_rgb(18, 18, 21), thickness=-1)

        # Top status bar
        canvas.draw_rect(0, 0, w, 64, image.Color.from_rgb(24, 24, 27), thickness=-1)
        state_badge = (
            "PAUSING"
            if status.pausing
            else "PAUSED"
            if status.paused
            else ("PRESENT" if status.person_present else "IDLE")
        )
        audio_badge = (
            "SPEECH REC"
            if status.recording_speech
            else (
                "MUSIC FILTER"
                if status.music_suppressed or status.ambient_audio == "music"
                else "QUIET"
            )
        )
        canvas.draw_string(
            16,
            10,
            f"Purin Eye [{state_badge}]  Audio: {audio_badge}",
            image.Color.from_rgb(250, 250, 250),
        )
        sub = (
            f"Spans:{status.sent_spans}  Audio:{status.sent_audio}  Queue:{status.pending_uploads}"
        )
        if status.live_capture:
            sub = f"Agent: {status.live_capture}"
        elif status.sensor_error or status.last_error:
            sub = f"Notice: {status.sensor_error or status.last_error}"
        canvas.draw_string(16, 36, sub[:64], image.Color.from_rgb(161, 161, 170))

        # Bottom touch bar
        bar_y = int(h * 0.82)
        bar_h = h - bar_y
        canvas.draw_rect(
            0, bar_y, w // 2 - 1, bar_h, image.Color.from_rgb(39, 39, 42), thickness=-1
        )
        canvas.draw_rect(
            w // 2 + 1, bar_y, w - w // 2 - 1, bar_h, image.Color.from_rgb(39, 39, 42), thickness=-1
        )
        pause_label = "Resume Sensing" if status.paused else "Privacy Pause"
        canvas.draw_string(24, bar_y + bar_h // 3, pause_label, image.Color.from_rgb(249, 115, 22))
        canvas.draw_string(
            w // 2 + 24, bar_y + bar_h // 3, "Screen Off", image.Color.from_rgb(212, 212, 216)
        )
        self._disp.show(canvas)

    def close(self) -> None:
        self._set_backlight(True)
        self.prepare_mmf_reset()
