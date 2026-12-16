from __future__ import annotations

import base64
import json
import threading
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from purin_maixcam.audio_detector import SpeechSegment
from purin_maixcam.config import UploadConfig
from purin_maixcam.pairing import generate_pending_credentials
from purin_maixcam.uploader import SpoolUploader
from purin_maixcam.vision_tracker import CapturedKeyframe, CompletedCameraSpan


def test_spool_restart_repair_audio_disabled_and_conflict(tmp_path: Path) -> None:
    auth = generate_pending_credentials("https://purin.invalid")
    original = SpoolUploader(tmp_path, auth, UploadConfig())
    now = datetime.now(UTC)
    original.enqueue_speech_segment(SpeechSegment("vad", 1, 0, 16000, 16000, bytes(32000), now))
    original.enqueue_camera_span(
        CompletedCameraSpan(
            "cam-test", "Room", None, now - timedelta(seconds=60), now, 60, 0, "quiet", ()
        )
    )
    (tmp_path / "legacy.meta.json").write_text("{}")
    with patch("urllib.request.OpenerDirector.open") as post:
        for other in (
            generate_pending_credentials(auth.server_url),
            replace(auth, server_url="https://new.invalid"),
            replace(auth, installation="x" * 24),
        ):
            assert not SpoolUploader(tmp_path, other, UploadConfig()).flush_once()
        post.assert_not_called()
        queue = SpoolUploader(tmp_path, auth, UploadConfig())
        assert queue.pending_count() == 2
        queue.paused.set()
        assert not queue.flush_once()
        post.assert_not_called()
        queue.paused.clear()
        post.side_effect = [
            HTTPError("", 503, "", {}, BytesIO(b'{"error":"audio_disabled"}')),
            HTTPError("", 409, "", {}, BytesIO(b'{"error":"event_id_conflict"}')),
        ]
        assert queue.flush_once() and queue.audio_disabled.is_set()
        assert queue.flush_once()
        assert post.call_args.args[0].full_url.endswith("/camera-span")
        assert queue.stats.sent_camera_spans == 0
        assert queue.stats.last_error == "event_id_conflict"
        assert queue.pending_count() == 1
        assert len(list(queue.spool_dir.glob("*.rejected.json"))) == 1
        assert len(list(queue.spool_dir.glob("*.body.json"))) == 1
        assert not queue.flush_once()


def test_spool_uploader_sends_camera_span_and_audio(tmp_path: Path) -> None:
    requests_seen: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            size = int(self.headers["Content-Length"])
            raw = self.rfile.read(size)
            requests_seen.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": raw,
                }
            )
            resp = b'{"event_id":"evt-1","duplicate":false}'
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        creds = generate_pending_credentials(f"http://127.0.0.1:{port}", device_name="卧室 MaixCAM")
        uploader = SpoolUploader(tmp_path / "spool", creds, UploadConfig())
        start = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
        end = start + timedelta(seconds=120)

        span = CompletedCameraSpan(
            event_id="camspan-abc123",
            scene="卧室书桌",
            device_name="卧室 MaixCAM",
            started_at=start,
            ended_at=end,
            duration_seconds=120.0,
            motion_events=2,
            ambient_audio="music",
            frames=(
                CapturedKeyframe(
                    occurred_at=start + timedelta(seconds=2),
                    trigger="进场",
                    jpeg_bytes=b"\xff\xd8\xff\xd9",
                ),
            ),
        )
        uploader.enqueue_camera_span(span)

        pcm = (np.zeros(16000, dtype="<i2")).tobytes()
        seg = SpeechSegment(
            recording_id="vad-test01",
            sequence=1,
            start_sample=0,
            samples=16000,
            elapsed_samples=16000,
            pcm_s16le=pcm,
            captured_at=end,
        )
        uploader.enqueue_speech_segment(seg)
        assert uploader.pending_count() == 2

        assert uploader.flush_once() is True
        assert uploader.flush_once() is True
        assert uploader.pending_count() == 0
        assert uploader.stats.sent_camera_spans == 1
        assert uploader.stats.sent_audio_segments == 1

        cam_req, aud_req = requests_seen
        assert cam_req["path"] == "/v1/perceptions/camera-span"
        cam_headers = cam_req["headers"]
        assert isinstance(cam_headers, dict)
        assert cam_headers["x-device-platform"] == "maixcam"
        assert base64.b64decode(cam_headers["x-device-name"]).decode("utf-8") == "卧室 MaixCAM"
        cam_json = json.loads(cam_req["body"])  # type: ignore[arg-type]
        assert cam_json["state_key"] == "camera.presence_span"
        assert cam_json["value"]["ambient_audio"] == "music"

        assert aud_req["path"] == "/v1/perceptions/audio"
        aud_headers = aud_req["headers"]
        assert isinstance(aud_headers, dict)
        assert aud_headers["content-type"] == "audio/ogg"
        assert aud_headers["x-recording-id"] == "vad-test01"
        assert aud_headers["x-sample-count"] == "16000"
    finally:
        server.shutdown()
        server.server_close()
