import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from make_demo_data import build, speechlike  # noqa: E402

from speechaudit.audio import edge_silence, fingerprint  # noqa: E402
from speechaudit.audit import Options, run_audit  # noqa: E402
from speechaudit.cli import main  # noqa: E402
from speechaudit.duplicates import _ber  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    build(str(root))
    return str(root)


def _run(demo, **kw):
    specs = {n: f"{demo}/{n}" for n in ("train", "dev", "test")}
    return run_audit(specs, Options(workers=1, quiet=True, speaker_level=0, **kw))


def _get(rep, cid):
    return next(c for c in rep["checks"] if c["id"] == cid)


def test_sampling_rate_detects_mixed(demo):
    c = _get(_run(demo), "sampling_rate")
    assert c["status"] == "WARN"
    assert set(c["data"]["rates"]["test"]["sampling_rates"]) == {8000, 16000}
    assert c["data"]["rates"]["train"]["dominant_rate"] == 16000


def test_trim_inconsistency_found(demo):
    c = _get(_run(demo), "vad_trim")
    assert c["status"] == "WARN"
    assert c["data"]["train"]["label"] == "NOT TRIMMED"
    assert c["data"]["test"]["untrimmed_pct"] < 50


def test_duplicates(demo):
    c = _get(_run(demo), "duplicates")
    assert c["status"] == "FAIL"
    assert c["data"]["cross_exact_groups"] == 1
    assert c["data"]["cross_near_pairs"] >= 1


def test_speakers_and_transcripts(demo):
    rep = _run(demo)
    assert _get(rep, "speakers")["status"] == "FAIL"
    assert _get(rep, "speakers")["data"]["train|test"]["shared"] == 1
    assert _get(rep, "transcripts")["data"]["train|test"]["shared_sentences"] == 1


def test_sanity_finds_silent_file(demo):
    assert _get(_run(demo), "sanity")["data"]["dev"]["silent_or_empty"] == 1


def test_wrong_speaker_level_is_ignored(demo):
    rep = run_audit(
        {n: f"{demo}/{n}" for n in ("train", "test")},
        Options(workers=1, quiet=True, speaker_level=1),
    )
    assert _get(rep, "speakers")["status"] == "SKIP"


def test_edge_silence_values():
    sr = 16000
    rng = np.random.default_rng(0)
    sp = speechlike(rng, sr, 2.0)
    x = np.concatenate([np.zeros(int(0.5 * sr)), sp, np.zeros(int(0.3 * sr))]).astype(
        np.float32
    )
    lead, trail, silent = edge_silence(x, sr)
    assert not silent and 0.45 <= lead <= 0.55 and trail >= 0.3
    assert edge_silence(np.zeros(sr, dtype=np.float32), sr)[2] is True


def test_fingerprint_matches_modified_copy_but_not_other_audio():
    sr = 16000
    rng = np.random.default_rng(3)
    a = speechlike(rng, sr, 3.0)
    b = speechlike(rng, sr, 3.0)
    a2 = a * 0.5 + rng.standard_normal(len(a)).astype(np.float32) * 1e-3
    fa, fa2, fb = fingerprint(a, sr), fingerprint(a2, sr), fingerprint(b, sr)
    assert _ber(fa, fa2, 0)[0] < 0.2
    assert _ber(fa, fb, 0)[0] > 0.4


def test_cli_sr_and_check(demo, tmp_path, capsys):
    assert main(["sr", f"{demo}/train"]) == 0
    assert "16000 Hz" in capsys.readouterr().out
    rc = main(
        [
            "check",
            "--train",
            f"{demo}/train",
            "--test",
            f"{demo}/test",
            "--speaker-level",
            "0",
            "--workers",
            "1",
            "-q",
            "--strict",
            "--out",
            str(tmp_path / "r"),
        ]
    )
    assert rc == 1
    for f in ("report.html", "report.json", "report.txt"):
        assert (tmp_path / "r" / f).exists()


# ---------------------------------------------------------------- ASVspoof-style protocol + silence shortcut
@pytest.fixture(scope="module")
def asv(tmp_path_factory):
    from make_demo_data import build_asvspoof_like

    root = tmp_path_factory.mktemp("asv")
    build_asvspoof_like(str(root))
    return str(root)


def _asv_run(asv, **kw):
    specs = {
        "train": f"{asv}/train/flac::{asv}/train_protocol.txt",
        "eval": f"{asv}/eval/flac::{asv}/trial_metadata.txt",
    }
    return run_audit(specs, Options(workers=1, quiet=True, **kw))


def test_protocol_loader_reads_labels_and_meta(asv):
    from speechaudit.dataset import load_split

    sd = load_split("eval", f"{asv}/eval/flac::{asv}/trial_metadata.txt")
    assert len(sd.items) == 60 and sd.missing_files == 0
    first = sd.items[0]
    assert first.speaker == "LA_0020" and first.label == "bonafide"
    assert first.meta["trim"] == "trim" and first.meta["codec"] == "alaw"
    assert any(i.meta.get("attack") == "A11" for i in sd.items)
    assert {i.label for i in sd.items} == {"bonafide", "spoof"}


def test_silence_shortcut_detected(asv):
    rep = _asv_run(asv)
    c = _get(rep, "silence_shortcut")
    assert c["status"] == "WARN"
    assert c["data"]["train"]["auc_lead_plus_trail"] > 0.95
    assert c["data"]["eval"]["auc_lead_plus_trail"] > 0.7


def test_protocol_trim_flag_crosscheck(asv):
    c = _get(_asv_run(asv), "vad_trim")
    rows = {r[1]: r for r in c["tables"][1]["rows"]}  # second table = flag vs measured
    assert float(rows["trim"][3]) < 0.1 and float(rows["notrim"][3]) > 0.1


def test_no_labels_means_skip(demo):
    assert _get(_run(demo), "silence_shortcut")["status"] == "SKIP"


def test_protocol_missing_audio_counts_as_missing(asv, tmp_path):
    p = tmp_path / "proto.txt"
    p.write_text("LA_0001 LA_E_DOES_NOT_EXIST nocodec - A07 spoof notrim eval\n")
    from speechaudit.dataset import load_split

    sd = load_split("x", f"{asv}/eval/flac::{p}")
    assert sd.items == [] and sd.missing_files == 1
