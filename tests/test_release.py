from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from speechaudit.audit import Options, run_audit
from speechaudit.report import write_all
from speechaudit.audio import neural_edges


def run(spec, **kwargs):
    return run_audit(
        {k: str(v) for k, v in spec.items()}, Options(workers=1, quiet=True, **kwargs)
    )


def check(r, key):
    return next(c for c in r["checks"] if c["id"] == key)


def wave(p, sr=8000, channels=1):
    p.parent.mkdir(exist_ok=True)
    sf.write(
        p, np.random.default_rng(7).normal(0, 0.1, 16000).reshape(-1, channels), sr
    )


@pytest.mark.parametrize("bad", [True, False])
def test_missing_coverage(tmp_path, bad):
    if bad:
        (tmp_path / "a.wav").write_text("bad")
    r = run({"train": tmp_path})
    assert r["overall"] == "ERROR"
    assert check(r, "sampling_rate")["status"] == "ERROR"
    assert check(r, "duplicates")["status"] == "SKIP"
    assert "None Hz" not in str(r)


@pytest.mark.parametrize("sr,ch", [(16000, 1), (8000, 2)])
def test_layout(tmp_path, sr, ch):
    wave(tmp_path / "a" / "a.wav")
    wave(tmp_path / "b" / "b.wav", sr, ch)
    r = run(dict(train=tmp_path / "a", eval=tmp_path / "b"), fingerprint=False)
    assert check(r, "duplicates")["data"]["cross_exact_groups"] == 0
    assert check(r, "identity")["status"] == "WARN"


def test_conflict(tmp_path):
    wave(tmp_path / "a.wav")
    m = tmp_path / "list.csv"
    m.write_text("path,label\na.wav,bonafide\na.wav,spoof\n")
    r = run(dict(train=m))
    assert check(r, "identity")["status"] == "FAIL"
    assert "Label conflict" in r["files"][0]["issues"]
    assert all(Path(f).is_file() for f in write_all(r, tmp_path).values())


def test_protocol(tmp_path):
    wave(tmp_path / "a.wav")
    wave(tmp_path / "b.wav")
    protocol = tmp_path / "protocol.txt"
    protocol.write_text(
        "s a - - genuine\ns missing - - spoof\ns a - - bonafide\nwrong\n"
    )
    r = run(dict(train=f"{tmp_path}::{protocol}"))
    assert r["files"][0]["label"] == "bonafide"
    assert {f["issues"] for f in r["files"][1:]} == {
        "Orphan audio",
        "Missing audio",
        "Repeated protocol ID",
        "Malformed protocol row",
    }


def test_budget_and_sample(tmp_path):
    for i in range(3):
        wave(tmp_path / f"{i}.wav")
    r = run(dict(train=tmp_path), fp_budget=1, max_files=2)
    assert "incomplete" in check(r, "duplicates")["summary"]
    assert check(r, "coverage")["status"] == "WARN"
    assert len([f for f in r["files"] if f["issues"] == "Not sampled"]) == 1


def test_max_samples(tmp_path):
    wave(tmp_path / "a.wav")
    assert run(dict(train=tmp_path), max_samples=4)["overall"] == "ERROR"


def test_bad_limits():
    with pytest.raises(ValueError):
        Options(trim_low=80, trim_high=50)


@pytest.mark.parametrize("sr", [8000, 16000, 44100])
def test_neural_silence(sr):
    from importlib.util import find_spec

    if not find_spec("onnxruntime") or not find_spec("silero_vad"):
        pytest.skip("optional ONNX model")
    assert neural_edges(np.zeros(sr, dtype=np.float32), sr) == (None, None, True)
