from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from purin_maixcam.config import load_credentials, save_credentials
from purin_maixcam.pairing import (
    PairingError,
    generate_pending_credentials,
    parse_pairing_url,
    redeem_pairing,
)


def test_parse_pairing_url_variants() -> None:
    invite = parse_pairing_url("https://purin.example.com/#purin-pair=12345-67890")
    assert invite.server_url == "https://purin.example.com"
    assert invite.code == "12345-67890"

    sub = parse_pairing_url("https://purin.example.com/subpath/#purin-pair=1234567890")
    assert sub.server_url == "https://purin.example.com/subpath"
    assert sub.code == "12345-67890"

    loop = parse_pairing_url("http://127.0.0.1:8787/?purin-pair=99999-00000")
    assert loop.server_url == "http://127.0.0.1:8787"
    assert loop.code == "99999-00000"


def test_parse_pairing_url_rejects_insecure_remote() -> None:
    with pytest.raises(PairingError):
        parse_pairing_url("http://192.168.1.20:8000/#purin-pair=12345-67890")
    with pytest.raises(PairingError):
        parse_pairing_url("https://purin.example.com/#purin-pair=123")


@pytest.mark.parametrize(
    "server", ["https://u:p@example.com", "https://[invalid", "https://cam:bad"]
)
def test_invalid_pairing_authority(server: str) -> None:
    with pytest.raises(PairingError):
        parse_pairing_url(server + "/#purin-pair=12345-67890")


def test_redeem_pairing_and_persist_credentials(tmp_path: Path) -> None:
    received: list[dict[str, object]] = []
    attempts = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal attempts
            attempts += 1
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(
                {
                    "path": self.path,
                    "device_id": self.headers["X-Device-ID"],
                    "platform": self.headers["X-Device-Platform"],
                    "body": body,
                }
            )
            if attempts == 1:
                self.send_response(503)
                self.end_headers()
                return
            resp = json.dumps({"device_id": self.headers["X-Device-ID"]}).encode("utf-8")
            self.send_response(200)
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
        invite = parse_pairing_url(f"http://127.0.0.1:{port}/#purin-pair=54321-09876")
        pending = generate_pending_credentials(invite.server_url, device_name="书房 MaixCAM")
        creds = redeem_pairing(invite, credentials=pending, max_attempts=2)
        assert creds.device_id == pending.device_id
        assert len(received) == 2
        # Both attempts must reuse identical credentials so lost-response retries are idempotent
        assert received[0]["device_id"] == received[1]["device_id"]
        assert received[0]["platform"] == "maixcam"

        cred_file = tmp_path / "credentials.json"
        save_credentials(cred_file, creds)
        loaded = load_credentials(cred_file)
        assert loaded == creds
    finally:
        server.shutdown()
        server.server_close()
