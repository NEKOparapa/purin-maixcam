"""The device stays in control even if the server returns an unexpected job."""

import json
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from purin_maixcam.config import RuntimeConfig, load_runtime_config
from purin_maixcam.hardware import MaixAudioCapture
from purin_maixcam.live import LISTEN, SNAPSHOT, LiveCapture
from purin_maixcam.pairing import generate_pending_credentials
from purin_maixcam.runtime import MaixPerceptionRuntime
from purin_maixcam.uploader import SpoolUploader

KEY = "rc_" + "1" * 32


def controller(cfg: RuntimeConfig) -> LiveCapture:
    creds = generate_pending_credentials("https://test.invalid")
    live = LiveCapture(cfg, SpoolUploader(cfg.spool_dir, creds, cfg.upload))
    live.vision_state(True, True)
    return live


def reply(tool: str, **kwargs: object) -> dict[str, object]:
    return {
        "audio_enabled": True,
        "vision_enabled": True,
        "call": {"tool": tool, "arguments": kwargs, "id": KEY, "claim_token": "test"},
    }


def wait_requested(live: LiveCapture, expected: str) -> None:
    until = time.monotonic() + 2
    while live.requested != expected and time.monotonic() < until:
        time.sleep(0.002)
    assert live.requested == expected


def finish(live: LiveCapture) -> None:
    assert live._job is not None
    live._job.join(timeout=2)
    assert not live._job.is_alive()
    assert not live._data and not live.requested
    assert not list(live.uploader.spool_dir.iterdir())


def test_permissions_default_off_and_strict(tmp_path: Path) -> None:
    cfg = load_runtime_config(tmp_path)
    assert not cfg.allow_listen and not cfg.allow_snapshot
    cfg.config_path.write_text('{"allow_snapshot":"true","allow_listen":1}')
    live = controller(load_runtime_config(tmp_path))
    assert live.uploader.audio_disabled.is_set()
    with patch.object(live, "_post", return_value=reply(SNAPSHOT)) as post:
        live.poll()
        finish(live)
        assert json.loads(post.call_args_list[0].args[1])["tools"] == []
        assert post.call_args.args[0] == KEY + "/result"
        assert json.loads(post.call_args.args[1])["status"] == "failed"
    cfg.config_path.write_text('{"allow_snapshot":true,"allow_listen":true}')
    live = controller(load_runtime_config(tmp_path))
    assert live._tools() == [SNAPSHOT]
    with patch.object(live, "_post", return_value={"audio_enabled": False}):
        live.poll()
        assert live.uploader.audio_disabled.is_set()
        assert live._tools() == [SNAPSHOT]


def test_snapshot_requires_fresh_image(tmp_path: Path) -> None:
    live = controller(RuntimeConfig(data_dir=tmp_path, allow_snapshot=True))
    stale = Mock(return_value=b"old")
    live.offer_image(stale)
    stale.assert_not_called()
    with patch.object(live, "_post", return_value=reply(SNAPSHOT)) as post:
        live.poll()
        wait_requested(live, SNAPSHOT)
        live.offer_image(lambda: b"new")
        finish(live)
        assert post.call_args.args == (KEY + "/capture", b"new")
        assert post.call_args.kwargs["token"] == "test"
        assert post.call_args.kwargs["mime"] == "image/jpeg"
        assert live.notice == SNAPSHOT
        live.pause(True)
        assert not live._tools() and not live.notice


@pytest.mark.parametrize("reason", ["pause", "lost_stream", "success"])
def test_listen_is_bounded_and_cancellable(tmp_path: Path, reason: str) -> None:
    cfg = RuntimeConfig(data_dir=tmp_path, allow_listen=True)
    live = controller(cfg)
    live.uploader.audio_disabled.clear()
    assert not live.offer_audio(b"old" * 200)
    with patch.object(live, "_post", return_value=reply(LISTEN, seconds=1)) as post:
        live.poll()
        wait_requested(live, LISTEN)
        assert live.offer_audio(bytes(640))
        if reason == "pause":
            live.pause(True)
            live.pause(False)
        elif reason == "lost_stream":
            live.audio_stopped()
        else:
            runtime = MaixPerceptionRuntime(cfg)
            runtime.live = live

            def frames(done):
                yield from [b"x" * 640] * 49
                # Keep the stream open until the completed job posts its receipt.
                finish(live)
                runtime.request_stop()

            slicer = Mock()
            slicer.flush.return_value = None
            runtime._audio_worker(Mock(frames=frames), slicer, live.uploader)
            slicer.push_frame.assert_not_called()
        finish(live)
        if reason == "success":
            assert post.call_args.args == (KEY + "/capture", bytes(640) + b"x" * (640 * 49))
            assert post.call_args.kwargs["mime"] == "application/octet-stream"
        else:
            assert post.call_args.args[0] == KEY + "/result"
            assert json.loads(post.call_args.args[1])["status"] == "failed"


def test_alsa_short_reads_and_stream_close() -> None:
    config = RuntimeConfig().audio
    config.alsa_device = "test"
    stream = MaixAudioCapture(config)
    proc = Mock()
    proc.stdout.read.side_effect = [b"a" * 3, b"b" * 637, b""]
    with (
        patch("subprocess.Popen", return_value=proc),
        patch("select.select", return_value=([proc.stdout], [], [])),
    ):
        assert list(stream.frames(lambda: False)) == [b"a" * 3 + b"b" * 637]
    proc.terminate.assert_called_once()
    proc.stdout.close.assert_called_once()
