"""Command-line interface for Purin MaixCAM Pro."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from purin_maixcam.audio_detector import build_default_classifier
from purin_maixcam.config import (
    load_credentials,
    load_runtime_config,
    save_credentials,
)
from purin_maixcam.hardware import is_maixpy_available
from purin_maixcam.ogg_opus import encode_pcm16k_to_ogg_opus
from purin_maixcam.pairing import PairingError, parse_pairing_url, redeem_pairing
from purin_maixcam.runtime import run_daemon


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _cmd_pair(args: argparse.Namespace) -> int:
    cfg = load_runtime_config(args.data_dir)
    name = (args.name or cfg.device_name).strip()
    try:
        source = sys.stdin.read(4096) if args.url == "-" else args.url
        invite = parse_pairing_url(source)
        creds = redeem_pairing(invite, device_name=name)
    except PairingError as exc:
        print(f"Pairing failed: {exc}", file=sys.stderr)
        return 1
    save_credentials(cfg.credentials_path, creds)
    print(f"Paired MaixCAM Pro successfully: {creds.device_id} -> {creds.server_url}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_runtime_config(args.data_dir)
    creds = load_credentials(cfg.credentials_path)
    current = cfg.spool_dir / creds.spool_owner if creds else None
    spool_items = sum(1 for _ in current.glob("*.meta.json")) if current else 0
    yamnet = cfg.resolve_yamnet_path()
    info = {
        "paired": creds is not None,
        "device_id": creds.device_id if creds else None,
        "device_name": creds.device_name if creds else cfg.device_name,
        "server_url": creds.server_url if creds else None,
        "data_dir": str(cfg.data_dir),
        "pending_spool_items": spool_items,
        "quarantined": sum(1 for _ in current.glob("*.rejected.json")) if current else 0,
        "collect_vision": cfg.collect_vision,
        "collect_audio": cfg.collect_audio and cfg.audio.enabled,
        "snapshot_allowed": cfg.allow_snapshot,
        "listen_allowed": cfg.allow_listen and cfg.audio.enabled,
        "yamnet_model": str(yamnet) if yamnet else None,
        "maixpy_available": is_maixpy_available(),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_runtime_config(args.data_dir)
    yamnet_path = cfg.resolve_yamnet_path()
    classifier = build_default_classifier(yamnet_path)

    opus_ok = False
    opus_detail = ""
    try:
        ogg, samples = encode_pcm16k_to_ogg_opus(b"\x00\x00" * 3200)
        opus_ok = len(ogg) > 40 and samples == 3200
        opus_detail = f"OK ({len(ogg)} bytes for 0.2s test frame)"
    except Exception as exc:
        opus_detail = f"UNAVAILABLE ({exc})"

    pose_found = [p for p in cfg.vision.pose_model_paths if Path(p).is_file()]
    report = {
        "python": sys.version.split()[0],
        "maixpy": is_maixpy_available(),
        "npu_pose_models_found": pose_found,
        "audio_classifier": type(classifier).__name__,
        "yamnet_onnx_path": str(yamnet_path)
        if yamnet_path
        else "not installed (using DSP fallback)",
        "ogg_opus_encoder": opus_detail,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if (opus_ok or not cfg.audio.enabled) and pose_found and is_maixpy_available() else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="purin-maixcam",
        description="Purin ambient room vision & music-resistant speech runtime for MaixCAM Pro.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory for credentials.json, config.json, and offline upload spool.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="Start MaixCAM perception service (default).")

    pair_p = sub.add_parser("pair", help="Redeem a Purin #purin-pair QR link over HTTPS.")
    pair_p.add_argument("url", help="Full Purin pairing link (https://.../#purin-pair=12345-67890)")
    pair_p.add_argument("--name", default=None, help="Display name for this MaixCAM Pro")

    sub.add_parser("status", help="Show pairing status and offline upload queue depth.")
    sub.add_parser("doctor", help="Verify Opus encoder, YAMNet model, and MaixPy drivers.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    # MaixCAM's touchscreen launcher_daemon invokes `python3 -u main.py ""`.
    cleaned_argv = [] if all(arg == "" for arg in raw_argv) else raw_argv
    args = parser.parse_args(cleaned_argv)
    _configure_logging(bool(args.verbose))

    cmd = args.command or "run"
    if cmd == "pair":
        return _cmd_pair(args)
    if cmd == "status":
        return _cmd_status(args)
    if cmd == "doctor":
        return _cmd_doctor(args)

    cfg = load_runtime_config(args.data_dir)
    return run_daemon(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
