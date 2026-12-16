"""Parse Purin administrator QR pairing links and redeem MaixCAM credentials."""

from __future__ import annotations

import json
import re
import secrets
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from purin_maixcam.config import DeviceCredentials
from purin_maixcam.transport import device_opener

_CODE_RE = re.compile(r"^([0-9]{5})-?([0-9]{5})$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class PairingError(RuntimeError):
    """Raised when a pairing QR payload is malformed or rejected by Purin."""


@dataclass(frozen=True, slots=True)
class ParsedPairingInvite:
    server_url: str
    code: str


def parse_pairing_url(raw: str, *, allow_loopback_http: bool = True) -> ParsedPairingInvite:
    """Extract base server URL and 10-digit pairing code from a Purin QR link."""
    text = raw.strip()
    if not text:
        raise PairingError("Empty pairing QR payload")
    try:
        parsed = urllib.parse.urlsplit(text)
        if parsed.username is not None or parsed.password is not None or parsed.port == 0:
            raise PairingError("Invalid server address")
    except ValueError as exc:
        raise PairingError("Invalid server address") from exc
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https":
        if not host:
            raise PairingError("Pairing URL is missing hostname")
    elif scheme == "http" and allow_loopback_http and host in _LOOPBACK_HOSTS:
        pass
    else:
        raise PairingError("Pairing URL must use HTTPS")

    code_value: str | None = None
    for candidate_part in (parsed.fragment, parsed.query):
        if not candidate_part:
            continue
        params = urllib.parse.parse_qs(candidate_part, keep_blank_values=False)
        if "purin-pair" in params and params["purin-pair"]:
            code_value = params["purin-pair"][0].strip()
            break
    if not code_value:
        raise PairingError("QR code does not contain a #purin-pair invitation")

    match = _CODE_RE.fullmatch(code_value)
    if match is None:
        raise PairingError("Invalid 10-digit Purin pairing code")

    normalized_code = f"{match.group(1)}-{match.group(2)}"
    clean_path = parsed.path.rstrip("/")
    base_url = urllib.parse.urlunsplit((scheme, parsed.netloc, clean_path, "", ""))
    return ParsedPairingInvite(server_url=base_url, code=normalized_code)


def generate_pending_credentials(
    server_url: str,
    *,
    device_name: str = "MaixCAM Pro",
) -> DeviceCredentials:
    """Create cryptographically random device credentials matching Purin's schema."""
    return DeviceCredentials(
        server_url=server_url,
        device_id=f"maixcam-{secrets.token_hex(12)}",
        token=secrets.token_urlsafe(32),
        installation=secrets.token_urlsafe(24),
        device_name=device_name,
    )


def redeem_pairing(
    invite: ParsedPairingInvite,
    *,
    device_name: str = "MaixCAM Pro",
    credentials: DeviceCredentials | None = None,
    timeout: float = 15.0,
    max_attempts: int = 3,
    ssl_context: ssl.SSLContext | None = None,
) -> DeviceCredentials:
    """Redeem a Purin invitation over HTTPS with safe lost-response retries."""
    pending = credentials or generate_pending_credentials(
        invite.server_url, device_name=device_name
    )
    endpoint = f"{pending.server_url}/v1/devices/pair"
    body = json.dumps(
        {
            "code": invite.code,
            "token": pending.token,
            "installation": pending.installation,
            "device_type": "maixcam",
            "device_name": pending.device_name,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Device-ID": pending.device_id,
        "X-Device-Platform": "maixcam",
    }

    opener = device_opener(ssl_context)
    last_error: Exception | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw_resp = resp.read(4096)
                status = resp.status
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                err_json = json.loads(exc.read(4096).decode("utf-8", errors="replace"))
                if isinstance(err_json, dict) and isinstance(err_json.get("error"), str):
                    detail = err_json["error"]
            except Exception:
                detail = ""
            if 400 <= exc.code < 500 and exc.code != 429:
                msg = f"Pairing rejected (HTTP {exc.code})"
                if detail:
                    msg += f": {detail}"
                raise PairingError(msg) from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
        else:
            if status != 200:
                raise PairingError(f"Unexpected HTTP status {status} during pairing")
            try:
                parsed = json.loads(raw_resp.decode("utf-8"))
            except ValueError as exc:
                raise PairingError("Invalid JSON in pairing response") from exc
            if not isinstance(parsed, dict) or parsed.get("device_id") != pending.device_id:
                raise PairingError("Server returned mismatched device_id")
            return pending

        if attempt < max_attempts:
            time.sleep(min(4.0, 0.8 * (2 ** (attempt - 1))))

    raise PairingError(f"Network error during pairing: {last_error}") from last_error
