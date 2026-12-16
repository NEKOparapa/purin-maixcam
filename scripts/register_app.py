"""Update only Purin's launcher entry, preserving all other installed apps."""

import re
from pathlib import Path


def register(apps: Path) -> None:
    root = apps / "purin_maixcam"
    if not (root / "main.py").is_file():
        raise FileNotFoundError("Missing main.py")
    # This project's manifest uses plain, single-line scalars for the launcher fields.
    lines = (root / "app.yaml").read_text(encoding="utf-8").splitlines()
    fields = [
        line.replace(": ", "=", 1)
        for line in lines
        if re.match(r"^(?:name|version|author|icon|desc)(?:\[zh\])?: ", line)
    ]
    section = "[purin_maixcam]\n" + "\n".join(fields) + "\nexec=main.py\n\n"
    index = apps / "app.info"
    old = index.read_text(encoding="utf-8") if index.exists() else "[basic]\nversion=1\n"
    pattern = r"(?ms)^\[purin_maixcam\][ \t]*\n.*?(?=^\[|\Z)"
    updated, count = re.subn(pattern, lambda _: section, old)
    if not count:
        updated = old.rstrip() + "\n\n" + section
    if updated != old:
        temp = apps / ".purin-app.info.tmp"
        temp.write_text(updated, encoding="utf-8")
        temp.replace(index)


if __name__ == "__main__":
    register(Path("/maixapp/apps"))
