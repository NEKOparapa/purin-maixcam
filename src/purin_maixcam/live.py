"""Authenticated heartbeat and bounded, opt-in captures using the existing sensor streams."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.client import HTTPException
from typing import Any

from purin_maixcam.config import RuntimeConfig
from purin_maixcam.uploader import SpoolUploader, build_auth_headers

logger = logging.getLogger(__name__)
SNAPSHOT = "maixcam_snapshot"
LISTEN = "maixcam_listen"


class LiveCapture:
    """Never queue a live capture on disk or reuse pre-request media."""

    def __init__(self, config: RuntimeConfig, uploader: SpoolUploader) -> None:
        self.config = config
        self.uploader = uploader
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._changed = threading.Event()
        self._since = time.monotonic()
        self._ticket = 0
        self._paused = False
        self._job: threading.Thread | None = None
        self._worker = threading.Thread(target=self._loop, name="maixcam-claims", daemon=True)
        self._data = bytearray()
        self._size = 0
        self.requested = ""
        self.vision_enabled: bool | None = None
        self.audio_available = False
        self._has_frame = False
        self._detector_ready = False
        self._expect_vision = True
        self._expect_audio = True
        self._notice = ""
        self._notice_until = 0.0
        # Wait for an authenticated heartbeat before opening the microphone.
        self.uploader.audio_disabled.set()

    def start(self) -> None:
        self._worker.start()

    def pause(self, paused: bool) -> None:
        with self._condition:
            self._ticket += 1
            self._since = time.monotonic()
            self._paused = paused
            self._has_frame = False
            self._notice = ""
            self.requested = ""
            self._data.clear()
            self._condition.notify_all()
            self._changed.set()

    def stop(self) -> None:
        self._stop.set()
        self.pause(True)
        if self._worker.is_alive():
            self._worker.join(timeout=1)

    def vision_state(self, has_frame: bool, detector_ready: bool) -> None:
        with self._condition:
            if (has_frame, detector_ready) != (self._has_frame, self._detector_ready):
                self._has_frame = has_frame
                self._detector_ready = detector_ready
                self._changed.set()

    def set_expected_sensors(self, *, vision: bool, audio: bool) -> None:
        with self._condition:
            if (vision, audio) != (self._expect_vision, self._expect_audio):
                self._expect_vision = vision
                self._expect_audio = audio
                self._changed.set()

    def notify_changed(self) -> None:
        self._changed.set()

    def _state(self) -> str:
        if self._paused or (not self._expect_vision and not self._expect_audio):
            return "paused"
        if self._expect_vision and (not self._has_frame or not self._detector_ready):
            return "vision_error"
        if (
            self._expect_audio
            and self.config.audio.enabled
            and not self.uploader.audio_disabled.is_set()
        ):
            if not self.audio_available:
                return "audio_error"
        return "active"

    def _tools(self) -> list[str]:
        if self._paused or self._stop.is_set() or self.uploader.auth_failed.is_set():
            return []
        allowed = []
        if self.config.allow_snapshot is True and self._has_frame:
            allowed.append(SNAPSHOT)
        if (
            self.config.allow_listen is True
            and self.config.audio.enabled
            and self._has_frame
            and self._detector_ready
            and self.audio_available
            and not self.uploader.audio_disabled.is_set()
        ):
            allowed.append(LISTEN)
        return allowed

    def offer_image(self, encode: Callable[[], bytes]) -> None:
        with self._condition:
            if self.requested == SNAPSHOT and not self._data:
                self._data.extend(encode())
                self._condition.notify_all()

    @property
    def notice(self) -> str:
        if self.requested:
            return self.requested
        return self._notice if time.monotonic() < self._notice_until else ""

    def audio_stopped(self) -> None:
        with self._condition:
            self.audio_available = False
            if self.requested == LISTEN:
                self._ticket += 1
                self._data.clear()
                self._condition.notify_all()
            self._changed.set()

    def offer_audio(self, frame: bytes) -> bool:
        """Route active audio exclusively to the one-shot request."""
        with self._condition:
            if not self.audio_available:
                self.audio_available = True
                self._changed.set()
            if self.requested != LISTEN or len(self._data) >= self._size:
                return False
            self._data.extend(frame[: self._size - len(self._data)])
            if len(self._data) == self._size:
                self._condition.notify_all()
            return True

    def _post(
        self,
        path: str,
        data: bytes,
        *,
        token: str = "",
        mime: str = "application/json",
        timeout: float = 5,
    ) -> dict[str, Any]:
        credentials = self.uploader.credentials
        headers = {**build_auth_headers(credentials), "Content-Type": mime}
        if token:
            headers["X-Claim-Token"] = token
        req = urllib.request.Request(
            credentials.server_url + "/v1/terminal-tools/" + path, data=data, headers=headers
        )
        with self.uploader.opener.open(req, timeout=timeout) as resp:
            result = json.loads(resp.read(16384))
        if not isinstance(result, dict):
            raise ValueError("Invalid response")
        return result

    def poll(self) -> None:
        with self._condition:
            ticket = self._ticket
            busy = self._job is not None and self._job.is_alive()
            active_ms = min(60000, int((time.monotonic() - self._since) * 1000))
            payload = {
                "tools": [] if busy else self._tools(),
                "active_ms": active_ms,
                "sensing": self._state(),
            }
        reply = self._post("claim", json.dumps(payload).encode())
        self.uploader.auth_failed.clear()
        if reply.get("audio_enabled") is False:
            self.uploader.audio_disabled.set()
        elif reply.get("audio_enabled") is True:
            self.uploader.audio_disabled.clear()
        self.vision_enabled = reply.get("vision_enabled")
        call = reply.get("call")
        if call and not busy:
            self._job = threading.Thread(
                target=self._execute, args=(call, ticket), name="maixcam-live", daemon=True
            )
            self._job.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._changed.clear()
            try:
                self.poll()
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 409):
                    self.uploader.auth_failed.set()
                logger.warning("Heartbeat HTTP %s", exc.code)
            except (OSError, ValueError, HTTPException) as exc:
                logger.warning("Heartbeat failed: %s", type(exc).__name__)
            self._changed.wait(2 if self._tools() else 6)

    def _collect(self, tool: str, args: dict[str, Any], ticket: int) -> bytes:
        seconds = args.get("seconds", 5)
        if (
            tool not in (SNAPSHOT, LISTEN)
            or set(args) - ({"seconds"} if tool == LISTEN else set())
            or type(seconds) is not int
            or not 1 <= seconds <= 10
        ):
            raise ValueError("Invalid capture arguments")
        with self._condition:
            if self._ticket != ticket or tool not in self._tools():
                raise ValueError("Capture not permitted")
            self._size = 32000 * seconds if tool == LISTEN else 1
            self._data.clear()
            self.requested = tool
            self._notice = tool
            self._notice_until = time.monotonic() + 2.0
            try:
                self._condition.wait_for(
                    lambda: self._ticket != ticket or len(self._data) >= self._size,
                    timeout=seconds + 5,
                )
                if (
                    self._ticket != ticket
                    or len(self._data) < self._size
                    or tool not in self._tools()
                ):
                    raise ValueError("Capture interrupted")
                return bytes(self._data)
            finally:
                self.requested = ""
                self._data.clear()

    def _execute(self, call: dict[str, Any], ticket: int) -> None:
        key, token = call.get("id"), call.get("claim_token")
        if not (
            isinstance(key, str)
            and re.fullmatch(r"rc_[a-f0-9]{32}", key)
            and isinstance(token, str)
            and token
        ):
            return
        try:
            tool = call["tool"]
            data = self._collect(tool, call["arguments"], ticket)
            if self._ticket != ticket or tool not in self._tools():
                raise ValueError("Capture cancelled")
            mime = "image/jpeg" if tool == SNAPSHOT else "application/octet-stream"
            self._post(key + "/capture", data, token=token, mime=mime, timeout=75)
        except (ValueError, OSError, HTTPException, KeyError, TypeError) as exc:
            logger.warning("Live capture interrupted: %s", type(exc).__name__)
            failure = {
                "claim_token": token,
                "status": "failed",
                "stdout": "",
                "stderr": "采集已取消、设备不可用或识别失败。",
                "truncated": False,
                "exit_code": None,
            }
            try:
                self._post(key + "/result", json.dumps(failure).encode())
            except (OSError, HTTPException, ValueError):
                logger.warning("Could not acknowledge capture failure")
        finally:
            self._changed.set()
