import io
import json
import threading

import pytest

from universal_upscaler import jobs, models, platform_check, protocol
from universal_upscaler.engine import EngineOptions

from .test_color_video import HAS_FFMPEG, Up2, cpu_encoders, make_video  # noqa: F401


def events(capsys):
    out = capsys.readouterr().out
    return [json.loads(line) for line in out.splitlines() if line.strip()]


@pytest.fixture
def fake_env(monkeypatch, cpu_encoders):  # noqa: F811
    monkeypatch.setattr(platform_check, "verify_platform", lambda: (None, type("G", (), {"pretty": "GPU teste"})()))
    monkeypatch.setattr(
        models, "load", lambda *a, **k: models.LoadedModel(Up2(), 2, "Compact", "teste", True, 1, 1, "x")
    )
    monkeypatch.setattr(protocol.sys, "stdin", io.StringIO(""))


def settings(**kw):
    return jobs.Settings(engine=EngineOptions(device="cpu", half=False, backend="pytorch"), encoder="t264",
                         hw_decode=False, queue_frames=4, **kw)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg não encontrado")
def test_json_run_emits_events(tmp_path, capsys, fake_env):
    src = tmp_path / "ep.mkv"
    make_video(src)
    assert protocol.run([str(src)], tmp_path / "out", settings()) == 0
    ev = events(capsys)
    kinds = [e["type"] for e in ev]
    assert kinds[-1] == "finished" and ev[-1]["ok"] and ev[-1]["failures"] == 0
    assert "file_started" in kinds and "progress" in kinds and "file_done" in kinds
    done = next(e for e in ev if e["type"] == "file_done")
    assert done["dst"].endswith("ep_upscaled.mkv")
    assert any(e["type"] == "log" for e in ev)


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg não encontrado")
def test_json_cancel_via_stdin(tmp_path, capsys, fake_env, monkeypatch):
    src = tmp_path / "ep.mkv"
    make_video(src, frames=240)
    r, w = __import__("os").pipe()
    monkeypatch.setattr(protocol.sys, "stdin", open(r, encoding="utf-8"))
    wf = open(w, "w", encoding="utf-8")
    real = protocol.emit

    def emit(kind, **data):
        real(kind, **data)
        if kind == "progress" and not wf.closed:
            wf.write("cancel\n")
            wf.flush()

    monkeypatch.setattr(protocol, "emit", emit)
    code = protocol.run([str(src)], tmp_path / "out", settings())
    wf.close()
    ev = events(capsys)
    assert code == 130 and ev[-1]["type"] == "finished" and ev[-1]["cancelled"]
    assert not list((tmp_path / "out").glob("*.mkv"))


def test_json_missing_input(tmp_path, capsys, fake_env):
    assert protocol.run([str(tmp_path)], None, settings()) == 1
    ev = events(capsys)
    assert ev[-1]["type"] == "finished" and not ev[-1]["ok"]


def test_list_models_json(capsys):
    protocol.list_models()
    (ev,) = events(capsys)
    assert {m["id"] for m in ev["models"]} == set(models.MODELS)
    assert any(m["denoise"] for m in ev["models"])
