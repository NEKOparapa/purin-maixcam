from pathlib import Path
from runpy import run_path


def test_register_preserves_existing_apps_and_is_idempotent(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    app = tmp_path / "purin_maixcam"
    app.mkdir()
    (app / "main.py").touch()
    (app / "app.yaml").write_bytes((root / "app.yaml").read_bytes())
    info = tmp_path / "app.info"
    info.write_text("[basic]\nversion=1\n[purin_maixcam]\nname=Old\n[other]\nname=Other\n")
    register = run_path(str(root / "scripts" / "register_app.py"))["register"]
    register(tmp_path)
    result = info.read_text(encoding="utf8")
    register(tmp_path)
    assert info.read_text(encoding="utf8") == result
    assert "[other]\nname=Other" in result
    assert result.count("[purin_maixcam]") == 1 and "name=Old" not in result
    assert "exec=main.py" in result and "name[zh]=Purin 空间感知" in result


def test_cli_ignores_empty_arg_from_maixcam_launcher(monkeypatch: object) -> None:
    import purin_maixcam.cli as cli

    called: list[object] = []
    monkeypatch.setattr(cli, "run_daemon", lambda cfg: (called.append(cfg), 0)[1])  # type: ignore[attr-defined]
    assert cli.main([""]) == 0
    assert len(called) == 1

