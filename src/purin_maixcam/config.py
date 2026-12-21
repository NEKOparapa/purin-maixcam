"""Configuration and persisted device credentials for MaixCAM Pro."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

_DEVICE_ID_RE = re.compile(r"^maixcam-[a-f0-9]{24}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_INSTALLATION_RE = re.compile(r"^[A-Za-z0-9_-]{12,96}$")


def default_data_dir() -> Path:
    env = os.environ.get("PURIN_MAIXCAM_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if Path("/root").is_dir() and os.name != "nt":
        return Path("/root/.local/share/purin-maixcam")
    return (Path.cwd() / "data").resolve()


@dataclass(frozen=True, slots=True)
class DeviceCredentials:
    server_url: str
    device_id: str
    token: str
    installation: str
    device_name: str = "MaixCAM Pro"

    def __post_init__(self) -> None:
        url = self.server_url.rstrip("/")
        parsed = urlsplit(url)
        if (
            not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.port == 0
            or not (
                parsed.scheme == "https"
                or (
                    parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
                )
            )
        ):
            raise ValueError("Server URL must use HTTPS (or loopback HTTP for local testing)")
        object.__setattr__(self, "server_url", url)
        if not _DEVICE_ID_RE.fullmatch(self.device_id):
            raise ValueError(f"Invalid MaixCAM device_id: {self.device_id}")
        if not _TOKEN_RE.fullmatch(self.token):
            raise ValueError("Invalid device bearer token format")
        if not _INSTALLATION_RE.fullmatch(self.installation):
            raise ValueError("Invalid installation identifier format")
        cleaned_name = self.device_name.strip() or "MaixCAM Pro"
        if len(cleaned_name) > 80 or any(ord(ch) < 32 for ch in cleaned_name):
            raise ValueError("Invalid device_name")
        object.__setattr__(self, "device_name", cleaned_name)

    @property
    def spool_owner(self) -> str:
        scope = (self.server_url, self.device_id, self.installation)
        return hashlib.sha256(json.dumps(scope).encode()).hexdigest()


@dataclass(slots=True)
class VisionConfig:
    scene: str = "房间"
    camera_width: int = 640
    camera_height: int = 480
    detect_fps: float = 6.0
    jpeg_quality: int = 80
    pose_model_paths: tuple[str, ...] = (
        "/root/models/yolov8n_pose.mud",
        "/root/models/yolov8n.mud",
    )
    person_conf_threshold: float = 0.45
    enter_confirm_seconds: float = 1.5
    leave_timeout_seconds: float = 25.0
    motion_cooldown_seconds: float = 60.0
    heartbeat_interval_seconds: float = 3600.0
    max_span_seconds: float = 7200.0
    max_frames_per_span: int = 4
    bbox_shift_threshold: float = 0.18
    bbox_scale_threshold: float = 0.35
    pose_shift_threshold: float = 0.22


@dataclass(slots=True)
class AudioConfig:
    enabled: bool = True
    sample_rate: int = 16000
    frame_ms: int = 20
    alsa_device: str | None = None
    yamnet_model_path: str | None = None
    pre_roll_seconds: float = 1.0
    onset_confirm_seconds: float = 0.4
    silence_hangover_seconds: float = 1.4
    min_segment_seconds: float = 0.8
    max_segment_seconds: float = 60.0
    speech_threshold: float = 0.30
    music_threshold: float = 0.42
    singing_threshold: float = 0.38
    speech_over_music_threshold: float = 0.42
    music_prominence_db: float = 4.5
    continuous_sound_window_seconds: float = 24.0
    continuous_duty_cycle_threshold: float = 0.80
    empty_room_suppress_after_seconds: float = 180.0
    min_rms_dbfs: float = -48.0
    opus_bitrate: int = 24000


@dataclass(slots=True)
class UploadConfig:
    max_spool_bytes: int = 32 * 1024 * 1024
    request_timeout_seconds: float = 20.0
    base_retry_seconds: float = 3.0
    max_retry_seconds: float = 300.0


@dataclass(slots=True)
class DisplayConfig:
    enabled: bool = True
    auto_dim_seconds: float = 45.0
    show_live_preview_when_awake: bool = True


@dataclass(slots=True)
class RuntimeConfig:
    data_dir: Path = field(default_factory=default_data_dir)
    device_name: str = "MaixCAM Pro"
    allow_snapshot: bool = False
    allow_listen: bool = False
    collect_vision: bool = True
    collect_audio: bool = True
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    upload: UploadConfig = field(default_factory=UploadConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)

    @property
    def credentials_path(self) -> Path:
        return self.data_dir / "credentials.json"

    @property
    def spool_dir(self) -> Path:
        return self.data_dir / "spool"

    @property
    def config_path(self) -> Path:
        return self.data_dir / "config.json"

    def resolve_yamnet_path(self) -> Path | None:
        candidates: list[Path] = []
        if self.audio.yamnet_model_path:
            candidates.append(Path(self.audio.yamnet_model_path).expanduser())
        repo_models = Path(__file__).resolve().parents[2] / "models" / "yamnet.onnx"
        candidates.extend(
            [
                self.data_dir / "models" / "yamnet.onnx",
                repo_models,
                Path("/root/models/yamnet.onnx"),
            ]
        )
        for path in candidates:
            if path.is_file():
                return path
        return None


def save_credentials(path: Path, credentials: DeviceCredentials) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(credentials), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".cred-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
        if os.name != "nt":
            os.chmod(path, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def delete_credentials(path: Path) -> None:
    path.unlink(missing_ok=True)


def save_runtime_preferences(cfg: RuntimeConfig) -> None:
    """Persist connector and collection switches to config.json while preserving user overrides."""
    path = cfg.config_path
    path.parent.mkdir(parents=True, exist_ok=True)
    raw: dict[str, object] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = dict(loaded)
        except (OSError, ValueError):
            raw = {}

    raw["allow_snapshot"] = cfg.allow_snapshot is True
    raw["allow_listen"] = cfg.allow_listen is True
    raw["collect_vision"] = cfg.collect_vision is True
    raw["collect_audio"] = cfg.collect_audio is True

    payload = json.dumps(raw, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".cfg-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_credentials(path: Path) -> DeviceCredentials | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Invalid credentials file")
    return DeviceCredentials(
        server_url=str(raw["server_url"]),
        device_id=str(raw["device_id"]),
        token=str(raw["token"]),
        installation=str(raw["installation"]),
        device_name=str(raw.get("device_name") or "MaixCAM Pro"),
    )


def load_runtime_config(data_dir: Path | None = None) -> RuntimeConfig:
    root = (data_dir or default_data_dir()).expanduser().resolve()
    cfg = RuntimeConfig(data_dir=root)
    path = cfg.config_path
    if not path.is_file():
        return cfg
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return cfg
    if isinstance(name := raw.get("device_name"), str) and name.strip():
        cfg.device_name = name.strip()[:80]
    # Strings and integers must never grant recording permissions.
    cfg.allow_snapshot = raw.get("allow_snapshot") is True
    cfg.allow_listen = raw.get("allow_listen") is True
    for flag_key in ("collect_vision", "collect_audio"):
        if flag_key in raw:
            flag_val = raw[flag_key]
            if type(flag_val) is not bool:
                raise ValueError(f"{flag_key} must be a boolean")
            setattr(cfg, flag_key, flag_val)
    for section_name, target in (
        ("vision", cfg.vision),
        ("audio", cfg.audio),
        ("upload", cfg.upload),
        ("display", cfg.display),
    ):
        section = raw.get(section_name)
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            if key in target.__dataclass_fields__:
                if isinstance(getattr(target, key), bool) and type(value) is not bool:
                    raise ValueError(f"{section_name}.{key} must be a boolean")
                if key == "pose_model_paths" and isinstance(value, list):
                    setattr(target, key, tuple(str(x) for x in value))
                else:
                    setattr(target, key, value)
    return cfg
