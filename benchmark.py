"""Controlled synthetic benchmark, no external corpus required."""

from pathlib import Path
import tempfile, time, resource
import numpy as np
import soundfile as sf
from speechaudit.audit import run_audit, Options

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(42)
        last = 0
        for n in [1000, 10000, 100000]:
            for i in range(last, n):
                sf.write(root / f"{i}.wav", rng.normal(0, 0.1, 2000), 8000)
            last = n
            start = time.monotonic()
            result = run_audit(
                {"train": tmp}, Options(workers=1, fingerprint=False, quiet=True)
            )
            print(
                n,
                "files",
                round(time.monotonic() - start, 2),
                "s",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "peak KiB on Linux",
                result["splits"]["train"]["analyzed"],
                "decoded",
                flush=True,
            )
            del result
