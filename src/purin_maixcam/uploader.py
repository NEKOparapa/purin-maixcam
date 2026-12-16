"""Persistent offline spool and authenticated HTTPS uploader to Purin."""

from __future__ import annotations

import base64
import json
import logging
import secrets
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path

from purin_maixcam.audio_detector import SpeechSegment
from purin_maixcam.config import DeviceCredentials, UploadConfig
from purin_maixcam.ogg_opus import encode_pcm16k_to_ogg_opus
from purin_maixcam.transport import device_opener
from purin_maixcam.vision_tracker import CompletedCameraSpan

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class UploadStats:
    sent_camera_spans: int = 0
    sent_audio_segments: int = 0
    dropped_items: int = 0
    last_error: str | None = None
    last_ok_monotonic: float | None = None


def build_auth_headers(credentials: DeviceCredentials) -> dict[str, str]:
    encoded_name = base64.b64encode(credentials.device_name.encode("utf-8")).decode("ascii")
    return {
        "Authorization": f"Bearer {credentials.token}",
        "X-Device-ID": credentials.device_id,
        "X-Device-Instance": credentials.installation,
        "X-Device-Platform": "maixcam",
        "X-Device-Name": encoded_name,
    }


def serialize_camera_span(span: CompletedCameraSpan) -> bytes:
    value: dict[str, object] = {
        "scene": span.scene,
        "device_platform": "maixcam",
        "started_at": span.started_at.isoformat(),
        "ended_at": span.ended_at.isoformat(),
        "duration_seconds": span.duration_seconds,
    }
    if span.device_name:
        value["device_name"] = span.device_name
    if span.motion_events > 0:
        value["motion_events"] = span.motion_events
    if span.ambient_audio in ("quiet", "speech", "music"):
        value["ambient_audio"] = span.ambient_audio

    frames_payload = []
    for frame in span.frames:
        entry: dict[str, str] = {
            "occurred_at": frame.occurred_at.isoformat(),
            "jpeg_base64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
        }
        if frame.trigger:
            entry["window_title"] = frame.trigger
        frames_payload.append(entry)

    body = {
        "event_id": span.event_id,
        "occurred_at": span.ended_at.isoformat(),
        "state_key": "camera.presence_span",
        "value": value,
        "frames": frames_payload,
    }
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class SpoolUploader:
    """Bounded disk-backed upload queue for camera spans and Ogg/Opus audio segments."""

    def __init__(
        self,
        spool_dir: Path,
        credentials: DeviceCredentials,
        config: UploadConfig,
        *,
        opus_bitrate: int = 24000,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        # Unscoped legacy files are intentionally never adopted by a new pairing.
        self.spool_dir = spool_dir.resolve() / credentials.spool_owner
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.credentials = credentials
        self.config = config
        self.opus_bitrate = opus_bitrate
        self.opener = device_opener(ssl_context)

        self._lock = threading.RLock()
        self._sending = threading.Lock()
        self._retry: dict[str, tuple[int, float]] = {}
        self.audio_disabled = threading.Event()
        self.auth_failed = threading.Event()
        self.paused = threading.Event()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = int(time.time() * 1000)
        self.stats = UploadStats()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, name="purin-maixcam-uploader", daemon=True
        )
        self._thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def pending_count(self) -> int:
        return sum(1 for _ in self.spool_dir.glob("*.meta.json"))

    def enqueue_camera_span(self, span: CompletedCameraSpan) -> None:
        payload = serialize_camera_span(span)
        meta = {
            "kind": "camera_span",
            "event_id": span.event_id,
        }
        self._write_spool_item(meta, payload, ".body.json")

    def enqueue_speech_segment(self, segment: SpeechSegment) -> None:
        ogg_bytes, total_samples = encode_pcm16k_to_ogg_opus(
            segment.pcm_s16le, bitrate=self.opus_bitrate
        )
        meta = {
            "kind": "audio_ogg",
            "recording_id": segment.recording_id,
            "sequence": segment.sequence,
            "start_sample": segment.start_sample,
            "samples": total_samples,
            "base_elapsed_samples": max(
                segment.elapsed_samples, segment.start_sample + total_samples
            ),
            "enqueued_unix": time.time(),
        }
        self._write_spool_item(meta, ogg_bytes, ".body.ogg")

    def _next_prefix(self) -> str:
        with self._lock:
            self._seq += 1
            return f"{self._seq:016d}"

    def _write_spool_item(self, meta: Mapping[str, object], body: bytes, body_suffix: str) -> None:
        with self._lock:
            prefix = self._next_prefix() + "-" + secrets.token_hex(5)
            body_name = prefix + body_suffix
            meta_payload = json.dumps(
                {
                    **meta,
                    "owner": self.credentials.spool_owner,
                    "body_file": body_name,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self._atomic_write(self.spool_dir / body_name, body)
            self._atomic_write(self.spool_dir / (prefix + ".meta.json"), meta_payload)
            self._enforce_spool_budget()
        self._wake.set()

    def _atomic_write(self, target: Path, data: bytes) -> None:
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(self.spool_dir))
        tmp_path = Path(tmp)
        try:
            with open(fd, "wb") as handle:
                handle.write(data)
            tmp_path.replace(target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _enforce_spool_budget(self) -> None:
        metas = sorted(
            [*self.spool_dir.glob("*.meta.json"), *self.spool_dir.glob("*.rejected.json")]
        )
        total = sum(p.stat().st_size for p in self.spool_dir.iterdir() if p.is_file())
        while total > self.config.max_spool_bytes and len(metas) > 1:
            oldest_meta = metas.pop(0)
            removed = self._delete_item(oldest_meta)
            total -= removed
            self.stats.dropped_items += 1

    def _delete_item(self, meta_path: Path) -> int:
        freed = 0
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            body_name = raw.get("body_file") if isinstance(raw, dict) else None
            if isinstance(body_name, str) and body_name in (
                meta_path.stem.split(".")[0] + ".body.json",
                meta_path.stem.split(".")[0] + ".body.ogg",
            ):
                body_path = (self.spool_dir / body_name).resolve()
                if body_path.parent == self.spool_dir and body_path.is_file():
                    freed += body_path.stat().st_size
                    body_path.unlink(missing_ok=True)
        except Exception:
            pass
        if meta_path.is_file():
            freed += meta_path.stat().st_size
            meta_path.unlink(missing_ok=True)
        return freed

    def _reject(self, path: Path, reason: str) -> None:
        self.stats.last_error = reason
        logger.warning("Quarantining rejected perception: %s", reason)
        path.replace(path.with_name(path.name.removesuffix(".meta.json") + ".rejected.json"))

    def flush_once(self) -> bool:
        """Retry in order per media type. Never hold the filesystem lock during HTTP."""
        with self._sending:
            if self.auth_failed.is_set() or self.paused.is_set():
                return False
            with self._lock:
                for path in sorted(self.spool_dir.glob("*.meta.json")):
                    try:
                        meta = json.loads(path.read_text(encoding="utf-8"))
                        kind = meta["kind"]
                        suffix = {"camera_span": ".body.json", "audio_ogg": ".body.ogg"}[kind]
                        filename = path.name.removesuffix(".meta.json") + suffix
                        if (
                            meta.get("owner") != self.credentials.spool_owner
                            or meta.get("body_file") != filename
                        ):
                            raise ValueError
                        if kind == "audio_ogg" and self.audio_disabled.is_set():
                            continue
                        failures, next_try = self._retry.get(kind, (0, 0.0))
                        if time.monotonic() < next_try:
                            continue
                        body_path = self.spool_dir / filename
                        if body_path.is_symlink():
                            raise ValueError
                        body = body_path.read_bytes()
                    except (ValueError, KeyError, TypeError, FileNotFoundError):
                        self._reject(path, "invalid_spool_metadata")
                        return True
                    break
                else:
                    return False
            if self.paused.is_set() or self.auth_failed.is_set():
                return False
            try:
                ok, retry, error = self._send_item(kind, meta, body)
            except (ValueError, KeyError, TypeError, OverflowError):
                ok, retry, error = False, False, "invalid_spool_metadata"
            with self._lock:
                if not path.exists():
                    return True
                self.stats.last_error = error
                if ok:
                    self._retry.pop(kind, None)
                    self._delete_item(path)
                    self.stats.last_ok_monotonic = time.monotonic()
                    if kind == "camera_span":
                        self.stats.sent_camera_spans += 1
                    else:
                        self.stats.sent_audio_segments += 1
                elif error in ("HTTP 401", "HTTP 403", "device_id_in_use"):
                    self.auth_failed.set()
                    return False
                elif retry:
                    if error == "audio_disabled":
                        self.audio_disabled.set()
                    delay = min(
                        self.config.max_retry_seconds,
                        self.config.base_retry_seconds * (2 ** min(failures, 7)),
                    )
                    self._retry[kind] = (failures + 1, time.monotonic() + delay)
                else:
                    self._reject(path, error or "rejected")
                return True

    def _send_item(
        self, kind: object, meta: dict[str, object], body: bytes
    ) -> tuple[bool, bool, str | None]:
        headers = build_auth_headers(self.credentials)
        if kind == "camera_span":
            url = f"{self.credentials.server_url}/v1/perceptions/camera-span"
            headers["Content-Type"] = "application/json"
        elif kind == "audio_ogg":
            url = f"{self.credentials.server_url}/v1/perceptions/audio"
            enqueued_at = float(meta.get("enqueued_unix") or time.time())  # type: ignore[arg-type]
            waited_samples = max(0, round((time.time() - enqueued_at) * 16000))
            base_elapsed = int(meta["base_elapsed_samples"])  # type: ignore[call-overload]
            elapsed_samples = base_elapsed + waited_samples
            headers.update(
                {
                    "Content-Type": "audio/ogg",
                    "X-Recording-ID": str(meta["recording_id"]),
                    "X-Segment-Sequence": str(int(meta["sequence"])),  # type: ignore[call-overload]
                    "X-Start-Sample": str(int(meta["start_sample"])),  # type: ignore[call-overload]
                    "X-Sample-Count": str(int(meta["samples"])),  # type: ignore[call-overload]
                    "X-Sample-Rate": "16000",
                    "X-Window-Minutes": "120",
                    "X-Recording-Elapsed-Samples": str(elapsed_samples),
                }
            )
        else:
            return False, False, f"unknown_spool_kind:{kind}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with self.opener.open(req, timeout=self.config.request_timeout_seconds) as resp:
                raw = resp.read(4096)
                status = resp.status
        except urllib.error.HTTPError as exc:
            try:
                payload = json.loads(exc.read(4096))
                code = payload.get("error") if isinstance(payload, dict) else None
            except (OSError, ValueError, HTTPException):
                code = None
            if exc.code == 503 and kind == "audio_ogg" and code == "audio_disabled":
                return False, True, "audio_disabled"
            if exc.code == 409 and code in (
                "device_id_in_use",
                "event_id_conflict",
                "audio_id_conflict",
            ):
                return False, False, str(code)
            retryable = exc.code in (408, 425, 429) or exc.code >= 500
            return False, retryable, f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError, HTTPException) as exc:
            return False, True, type(exc).__name__

        try:
            receipt = json.loads(raw)
        except ValueError:
            receipt = None
        if (
            status == 202
            and isinstance(receipt, dict)
            and isinstance(receipt.get("event_id"), str)
            and receipt["event_id"]
            and isinstance(receipt.get("duplicate"), bool)
        ):
            return True, False, None
        return False, True, "invalid_receipt"

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                if self.flush_once():
                    continue
            except OSError as exc:
                self.stats.last_error = type(exc).__name__
                logger.warning("Spool unavailable: %s", type(exc).__name__)
            self._wake.wait(timeout=1.0)
