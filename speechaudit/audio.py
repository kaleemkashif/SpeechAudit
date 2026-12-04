"""Per-file audio analysis: header info, edge silence (VAD-trim proxy), clipping, hashes, fingerprint."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from typing import Optional, Tuple

import numpy as np
import soundfile as sf

FP_SR, FP_FFT, FP_HOP, FP_BANDS = 5000, 2048, 128, 33


def read_header(path: str) -> dict:
    """Fast: reads only the file header (no decoding)."""
    try:
        i = sf.info(path)
        return {
            "sr": i.samplerate,
            "channels": i.channels,
            "frames": i.frames,
            "subtype": i.subtype,
            "format": i.format,
            "dur": (i.frames / i.samplerate) if i.samplerate else 0.0,
        }
    except Exception as e:  # unreadable / corrupt
        return {"error": f"{type(e).__name__}: {e}"}


def scan_headers(paths, workers: int = 16):
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return [
            r
            for i in range(0, len(paths), 512)
            for r in ex.map(read_header, paths[i : i + 512])
        ]


def edge_silence(
    x: np.ndarray,
    sr: int,
    top_db: float = 35.0,
    margin_db: float = 8.0,
    frame_ms: int = 25,
    hop_ms: int = 10,
) -> Tuple[Optional[float], Optional[float], bool]:
    """Energy-based estimate of leading/trailing silence in seconds.

    A frame is 'active' if its energy is above max(ref - top_db, noise_floor + margin_db), where
    ref is the 95th-percentile frame energy and noise_floor the 10th percentile. Returns
    (leading_s, trailing_s, all_silent).
    """
    frame = max(int(sr * frame_ms / 1000), 1)
    hop = max(int(sr * hop_ms / 1000), 1)
    n = len(x)
    if n < frame:
        if not n or np.max(np.abs(x)) < 10 ** (-70 / 20):
            return None, None, True
        return 0.0, 0.0, False
    c = np.concatenate(([0.0], np.cumsum(x.astype(np.float64) ** 2)))
    starts = np.arange(0, n - frame + 1, hop)
    db = 10 * np.log10((c[starts + frame] - c[starts]) / frame + 1e-12)
    ref = float(np.percentile(db, 95))
    if ref < -70.0:
        return None, None, True
    thr = max(ref - top_db, float(np.percentile(db, 10)) + margin_db)
    thr = min(thr, ref - 3.0)
    active = np.nonzero(db > thr)[0]
    if active.size == 0:
        return None, None, True
    lead = starts[active[0]] / sr
    trail = max(0.0, (n - (starts[active[-1]] + frame)) / sr)
    return float(lead), float(trail), False


def fingerprint(x: np.ndarray, sr: int) -> np.ndarray:
    """Haitsma-Kalker style 32-bit sub-fingerprints (one uint32 per ~25.6 ms frame)."""
    from scipy.signal import resample_poly

    if sr != FP_SR:
        g = gcd(sr, FP_SR)
        x = resample_poly(x, FP_SR // g, sr // g)
    if len(x) < FP_FFT + FP_HOP * 3:
        return np.zeros(0, dtype=np.uint32)
    win = np.hanning(FP_FFT)
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float32), FP_FFT)[
        ::FP_HOP
    ]
    edges = np.unique(
        np.round(
            np.logspace(np.log10(300), np.log10(2000), FP_BANDS + 1) * FP_FFT / FP_SR
        ).astype(int)
    )
    if len(edges) < FP_BANDS + 1:  # extremely unlikely, keeps bit width stable
        edges = np.linspace(edges[0], edges[-1], FP_BANDS + 1).astype(int)
    blocks = []
    for offset in range(0, len(frames), 256):
        power = np.abs(np.fft.rfft(frames[offset : offset + 256] * win, axis=1)) ** 2
        cs = np.pad(np.cumsum(power, axis=1), ((0, 0), (1, 0)))
        blocks.append(cs[:, edges[1:]] - cs[:, edges[:-1]])
    band = np.concatenate(blocks)
    d = band[:, :-1] - band[:, 1:]  # (T, 32) across frequency
    bits = (d[1:] - d[:-1]) > 0  # (T-1, 32) across time
    weights = 1 << np.arange(32, dtype=np.uint64)
    return (bits.astype(np.uint64) * weights).sum(axis=1).astype(np.uint32)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_file(task) -> dict:
    """Heavy analysis of one file. `task` = (path, opts_dict). Top-level so it can be pickled."""
    path, opts = task
    out = {"path": path}
    try:
        info = sf.info(path)
        if info.frames * info.channels > opts.get("max_samples", 16000000):
            raise ValueError("Recording exceeds configured decoded sample limit")
        data, sr = sf.read(path, dtype="float64", always_2d=True)
        if not data.size or not np.isfinite(data).all() or len(data) != info.frames:
            raise ValueError("Empty, truncated or non-finite recording")
        out["sha_file"] = _sha256_file(path)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    mono = data.mean(axis=1) if data.size else np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    out.update(
        sr=int(sr),
        dur=len(mono) / sr if sr else 0.0,
        peak=peak,
        rms_db=(
            float(20 * np.log10(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-12))
            if data.size
            else -120.0
        ),
        clip_frac=float(np.mean(np.abs(data) >= 0.999)) if data.size else 0.0,
        all_zero=(peak == 0.0),
        channels=int(data.shape[1]),
        dc=float(np.abs(data.mean(axis=0)).max()),
        samples_hash=hashlib.sha256(
            data.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
    )
    out["sha_pcm"] = f"{sr}/{data.shape[1]}/{out['samples_hash']}"
    mono = mono.astype(np.float32)
    # Estimate the 99% spectral energy point from up to 12 windows.
    n = min(len(mono), 4096)
    block = np.stack(
        [
            mono[i : i + n]
            for i in np.linspace(
                0, len(mono) - n, min(12, 1 + len(mono) // n), dtype=int
            )
        ]
    )
    power = (
        np.abs(np.fft.rfft((block - block.mean(axis=1, keepdims=True)) * np.hanning(n)))
        ** 2
    ).sum(axis=0)
    out["rolloff_hz"] = (
        round(float(np.searchsorted(power.cumsum(), power.sum() * 0.99) * sr / n), 1)
        if power.sum()
        else None
    )
    lead, trail, silent = edge_silence(mono, sr, opts["top_db"], opts["margin_db"])
    if opts.get("method", "energy") != "energy":
        out.update(energy_lead=lead, energy_trail=trail, energy_silent=silent)
        lead, trail, silent = neural_edges(mono, sr)
    out.update(lead=lead, trail=trail, silent=silent)
    if opts.get("fingerprint") and not out["all_zero"] and sr >= 2000:
        out["fp"] = fingerprint(mono, sr)
    return out


def neural_edges(x, sr):
    """Silero ONNX probabilities, with SpeechAudit's own 32 ms frame rule."""
    from importlib.util import find_spec
    from pathlib import Path
    from scipy.signal import resample_poly

    if not hasattr(neural_edges, "model"):
        spec = find_spec("silero_vad")
        if spec is None or find_spec("onnxruntime") is None:
            raise RuntimeError("Run bash enable_vad.sh first, or choose Energy.")
        import onnxruntime as ort

        settings = ort.SessionOptions()
        settings.intra_op_num_threads = settings.inter_op_num_threads = 1
        neural_edges.model = ort.InferenceSession(
            str(Path(spec.origin).parent / "data" / "silero_vad.onnx"),
            settings,
            providers=["CPUExecutionProvider"],
        )
    rate = 8000 if sr == 8000 else 16000
    g = gcd(rate, sr)
    y = resample_poly(x, rate // g, sr // g) if rate != sr else x
    n = rate * 32 // 1000
    context = n // 8
    z = np.pad(y, (context, (-len(y)) % n))
    state = np.zeros((2, 1, 128), np.float32)
    indices = []
    for i in range(0, len(y), n):
        score, state = neural_edges.model.run(
            None,
            dict(
                input=z[None, i : i + n + context],
                sr=np.array(rate, dtype=np.int64),
                state=state,
            ),
        )
        if score.item() >= 0.5:
            indices.append(i)
    if not indices:
        return None, None, True
    return indices[0] / rate, max(0, len(y) - indices[-1] - n) / rate, False
