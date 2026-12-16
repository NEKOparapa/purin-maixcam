"""Deploy purin-maixcam over SSH/SCP to a MaixCAM Pro on the local network."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_APP_DIR = "/maixapp/apps/purin_maixcam"


def _run(cmd: list[str], *, stdin: bytes | None = None) -> None:
    print("+", shlex.join(cmd))
    subprocess.run(cmd, check=True, input=stdin)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync purin-maixcam to MaixCAM Pro via SSH/SCP.")
    parser.add_argument("host", help="MaixCAM Pro IP or user@host (e.g. root@192.168.1.50)")
    parser.add_argument(
        "--pair-url",
        default=None,
        help="Optional Purin #purin-pair URL to redeem immediately after deployment",
    )
    parser.add_argument(
        "--device-name",
        default="MaixCAM Pro",
        help="Display name registered in Purin Admin",
    )
    args = parser.parse_args()

    if not re.fullmatch(r"(?:[\w.]+@)?[a-zA-Z0-9][a-zA-Z0-9.-]*", args.host):
        parser.error("Expected a hostname or user@host")
    target = args.host if "@" in args.host else f"root@{args.host}"
    _run(["ssh", target, f"mkdir -p {REMOTE_APP_DIR}/models"])

    to_copy = [
        REPO_ROOT / "app.yaml",
        REPO_ROOT / "main.py",
        REPO_ROOT / "src",
    ]
    models_dir = REPO_ROOT / "models"
    if models_dir.is_dir():
        to_copy.append(models_dir)

    _run(["scp", "-r", *[str(p) for p in to_copy], f"{target}:{REMOTE_APP_DIR}/"])

    _run(["ssh", target, "python3 -"], stdin=(REPO_ROOT / "scripts/register_app.py").read_bytes())
    _run(["ssh", target, f"python3 {REMOTE_APP_DIR}/main.py doctor"])

    if args.pair_url:
        _run(
            [
                "ssh",
                target,
                f"PYTHONPATH={REMOTE_APP_DIR}/src python3 -m purin_maixcam pair "
                f"- --name={shlex.quote(args.device_name)}",
            ],
            stdin=args.pair_url.encode("utf-8"),
        )

    print(
        f"\nDeployed to {target}:{REMOTE_APP_DIR}\n"
        "You can now tap 'Purin 空间感知' on the MaixCAM Pro screen, or start via SSH:\n"
        f"  ssh {target} 'python3 {REMOTE_APP_DIR}/main.py run'"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
