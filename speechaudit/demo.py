"""Builds a small synthetic dataset with deliberately planted problems (used by tests and as a demo)."""

import os
import sys

import numpy as np
import soundfile as sf


def speechlike(rng, sr, seconds):
    """Syllable-like bursts of band-limited noise with random spectral shape."""
    n = int(sr * seconds)
    x = np.zeros(n, dtype=np.float32)
    t = 0
    while t < n - sr // 5:
        dur = min(int(rng.uniform(0.08, 0.25) * sr), n - t)
        f0 = rng.uniform(100, 250)
        k = np.arange(dur) / sr
        seg = sum(
            rng.uniform(0.2, 1) * np.sin(2 * np.pi * f0 * h * k + rng.uniform(0, 6)) / h
            for h in range(1, 12)
        )
        seg = seg * np.hanning(dur) * rng.uniform(0.3, 0.9)
        x[t : t + dur] += seg.astype(np.float32)
        t += dur + int(rng.uniform(0.0, 0.08) * sr)
    return x / (np.abs(x).max() + 1e-9) * 0.5


def pad(x, sr, lead, trail, rng):
    noise = lambda s: (rng.standard_normal(int(s * sr)) * 1e-4).astype(np.float32)
    return np.concatenate([noise(lead), x, noise(trail)])


def build(root, sr=16000):
    rng = np.random.default_rng(1)
    for d in ("train", "dev", "test"):
        os.makedirs(f"{root}/{d}", exist_ok=True)
    texts = [
        "the quick brown fox",
        "hello world again",
        "speech research is fun",
        "open the window please",
        "she sells sea shells",
        "good morning everyone",
    ]
    made = {}

    def write(split, spk, name, x, text, rate=sr):
        d = f"{root}/{split}/{spk}"
        os.makedirs(d, exist_ok=True)
        sf.write(f"{d}/{name}.wav", x, rate, subtype="PCM_16")
        open(f"{d}/{name}.txt", "w").write(text)

    # train: untrimmed (long edges), speakers A..D
    for si, spk in enumerate("ABCD"):
        for k in range(4):
            x = speechlike(rng, sr, rng.uniform(2, 3))
            made[(spk, k)] = x
            write(
                "train",
                f"spk{spk}",
                f"u{k}",
                pad(x, sr, 0.8, 0.7, rng),
                texts[(si + k) % 6],
            )
    # dev: speakers E,F  (trimmed tight), unique text
    for spk in "EF":
        for k in range(3):
            write(
                "dev",
                f"spk{spk}",
                f"u{k}",
                pad(speechlike(rng, sr, 2.2), sr, 0.02, 0.03, rng),
                f"dev sentence {spk}{k}",
            )
    # test: speakers G,H (trimmed) + planted problems
    for spk in "GH":
        for k in range(3):
            write(
                "test",
                f"spk{spk}",
                f"u{k}",
                pad(speechlike(rng, sr, 2.4), sr, 0.03, 0.02, rng),
                f"test sentence {spk}{k}",
            )
    # (1) exact duplicate of a train file
    x = made[("A", 0)]
    write("test", "spkG", "exactdup", pad(x, sr, 0.8, 0.7, rng) * 1.0, "unrelated text")
    import shutil

    shutil.copy(f"{root}/train/spkA/u0.wav", f"{root}/test/spkG/exactcopy.wav")
    # (2) near duplicate: gain change + faint noise + 40 ms cut from start
    y = made[("B", 1)] * 0.6 + (rng.standard_normal(len(made[("B", 1)])) * 2e-3).astype(
        np.float32
    )
    write("test", "spkH", "neardup", y[int(0.04 * sr) :], "another text")
    # (3) shared speaker: spkC appears in test; shared sentence with train
    write(
        "test",
        "spkC",
        "u9",
        pad(speechlike(rng, sr, 2.0), sr, 0.02, 0.02, rng),
        texts[(2 + 0) % 6],
    )
    # (4) different sampling rate file in test
    write(
        "test",
        "spkH",
        "lowrate",
        speechlike(rng, 8000, 2.0),
        "eight khz file",
        rate=8000,
    )
    # (5) silent file
    write("dev", "spkE", "silent", np.zeros(sr, dtype=np.float32), "nothing")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "demo_data")
    print("demo data written")


def build_asvspoof_like(root, sr=16000, n=30):
    """SYNTHETIC data in ASVspoof-2021-LA layout (flac + trial_metadata.txt) with a planted silence shortcut:
    bonafide files have long edge silence, spoofs are tightly trimmed. A few eval files carry the 'trim' flag.
    """
    rng = np.random.default_rng(7)
    os.makedirs(f"{root}/train/flac", exist_ok=True)
    os.makedirs(f"{root}/eval/flac", exist_ok=True)
    tl, el = [], []
    for i in range(2 * n):  # train, 2019-style protocol (no trim flag)
        bona = i % 2 == 0
        utt = f"LA_T_{1000000 + i}"
        x = pad(
            speechlike(rng, sr, 2.0), sr, *((0.9, 0.7) if bona else (0.03, 0.03)), rng
        )
        sf.write(f"{root}/train/flac/{utt}.flac", x, sr, subtype="PCM_16")
        tl.append(
            f"LA_{1 + i % 8:04d} {utt} - {'-' if bona else 'A0' + str(1 + i % 6)} {'bonafide' if bona else 'spoof'}"
        )
    for i in range(2 * n):  # eval, 2021-style protocol with codec/attack/trim flag
        bona = i % 2 == 0
        trimmed_flag = i % 5 == 0
        utt = f"LA_E_{2000000 + i}"
        lead, trail = (
            (0.02, 0.02) if trimmed_flag else ((0.9, 0.7) if bona else (0.04, 0.04))
        )
        x = pad(speechlike(rng, sr, 2.0), sr, lead, trail, rng)
        sf.write(f"{root}/eval/flac/{utt}.flac", x, sr, subtype="PCM_16")
        codec = ["alaw", "opus", "none"][i % 3]
        el.append(
            f"LA_{20 + i % 6:04d} {utt} {codec} {'-' if codec == 'none' else 'ita_tx'} "
            f"{'bonafide' if bona else 'A1' + str(i % 9)} {'bonafide' if bona else 'spoof'} "
            f"{'trim' if trimmed_flag else 'notrim'} {'hidden' if trimmed_flag else 'eval'}"
        )
    open(f"{root}/train_protocol.txt", "w").write("\n".join(tl) + "\n")
    open(f"{root}/trial_metadata.txt", "w").write("\n".join(el) + "\n")
