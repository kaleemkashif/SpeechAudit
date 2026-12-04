"""OPTIONAL (experimental): cross-split voice similarity with ECAPA speaker embeddings.

Useful when your data has no speaker labels. Requires: pip install torch speechbrain
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import soundfile as sf


def _load_model(device: str):
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        try:
            from speechbrain.pretrained import EncoderClassifier
        except ImportError as e:
            raise RuntimeError(
                "--embeddings needs: pip install torch speechbrain"
            ) from e
    save = os.path.join(os.path.expanduser("~"), ".cache", "speechaudit", "ecapa")
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=save,
        run_opts={"device": device},
    )


def embed(paths: List[str], model, max_seconds: float = 10.0) -> np.ndarray:
    import torch
    from scipy.signal import resample_poly

    out = []
    for p in paths:
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(axis=1)[: int(max_seconds * sr)]
        if sr != 16000:
            x = resample_poly(x, 16000, sr).astype("float32")
        with torch.no_grad():
            e = (
                model.encode_batch(torch.from_numpy(x).unsqueeze(0))
                .squeeze()
                .cpu()
                .numpy()
            )
        out.append(e / (np.linalg.norm(e) + 1e-9))
    return np.stack(out) if out else np.zeros((0, 192))


def cross_split_similarity(
    paths_by_split: Dict[str, List[str]],
    reference: str,
    threshold: float = 0.5,
    device: str = "cpu",
) -> Dict[str, dict]:
    """For every non-reference split: fraction of files whose closest reference file has cosine >= threshold."""
    model = _load_model(device)
    ref = embed(paths_by_split[reference], model)
    res = {}
    for name, paths in paths_by_split.items():
        if name == reference or not paths:
            continue
        e = embed(paths, model)
        best = (e @ ref.T).max(axis=1) if len(ref) else np.zeros(len(e))
        res[name] = {
            "files": len(paths),
            "matches": int((best >= threshold).sum()),
            "fraction": float((best >= threshold).mean()),
            "median_best_cosine": float(np.median(best)),
        }
    return res
