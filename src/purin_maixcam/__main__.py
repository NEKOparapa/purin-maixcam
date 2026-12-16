"""Allow running `python -m purin_maixcam` directly without pip installation."""

from __future__ import annotations

from purin_maixcam.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
