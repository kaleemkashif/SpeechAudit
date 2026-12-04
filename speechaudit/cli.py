"""Command line interface: speechaudit check | sr | trim"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from . import __version__
from .audit import Options, audit_splits, run_audit
from .audio import scan_headers
from .dataset import load_split
from .report import render_text, write_all

ALL_CHECKS = [
    "sampling_rate",
    "vad_trim",
    "silence_shortcut",
    "sanity",
    "duplicates",
    "speakers",
    "transcripts",
    "metadata",
]


def _common(p):
    p.add_argument(
        "--speaker-level",
        type=int,
        default=None,
        help="take the speaker ID from this folder level of the relative path (0 = first folder, -2 = parent folder)",
    )
    p.add_argument(
        "--speaker-regex",
        default=None,
        help="regex with one group that extracts the speaker ID from the relative path",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
        help="parallel processes (default: CPUs-1, max 8)",
    )
    p.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="analyze at most N random files per split (0 = all). Header checks always cover every file",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--top-db",
        type=float,
        default=35.0,
        help="silence = more than this many dB below loud speech (default 35)",
    )
    p.add_argument(
        "--edge-max",
        type=float,
        default=0.25,
        help="seconds of leading/trailing silence tolerated before a file counts as untrimmed (default 0.25)",
    )
    p.add_argument(
        "--method", choices=["energy", "silero", "combined"], default="energy"
    )
    p.add_argument("--profile", default="General")
    for name in (
        "class_min",
        "trim_low",
        "trim_high",
        "clip_limit",
        "auc_limit",
        "text_limit",
        "overlap",
        "dc_limit",
        "margin_db",
        "fp_budget",
        "max_samples",
    ):
        default = getattr(Options(), name)
        p.add_argument(
            "--" + name.replace("_", "-"),
            type=type(default) if name in ("max_samples", "fp_budget") else float,
            default=default,
        )
    p.add_argument("-q", "--quiet", action="store_true")


def _splits_from_args(a):
    splits = {}
    for name in ("train", "dev", "test", "eval"):
        v = getattr(a, name, None)
        if v:
            splits[name] = v
    for s in getattr(a, "split", None) or []:
        if "=" not in s:
            raise SystemExit(f"--split expects NAME=PATH, got '{s}'")
        n, v = s.split("=", 1)
        splits[n] = v
    if not splits:
        raise SystemExit(
            "Give at least one split: --train PATH --dev PATH --test PATH --eval PATH (or --split NAME=PATH)"
        )
    return splits


def _opts(a, **kw):
    kw.update(
        {
            k: getattr(a, k)
            for k in (
                "method",
                "profile",
                "class_min",
                "trim_low",
                "trim_high",
                "clip_limit",
                "auc_limit",
                "text_limit",
                "overlap",
                "dc_limit",
                "margin_db",
                "fp_budget",
                "max_samples",
            )
        }
    )
    return Options(
        workers=a.workers,
        max_files=a.max_files,
        seed=a.seed,
        top_db=a.top_db,
        edge_max=a.edge_max,
        speaker_level=a.speaker_level,
        speaker_regex=a.speaker_regex,
        quiet=a.quiet,
        **kw,
    )


def cmd_check(a):
    o = _opts(
        a,
        fingerprint=not a.no_fingerprint,
        embeddings=a.embeddings,
        emb_threshold=a.emb_threshold,
    )
    chosen = [c for c in ALL_CHECKS if c not in set(a.skip or [])]
    rep = run_audit(_splits_from_args(a), o, chosen)
    paths = write_all(rep, a.out)
    print(render_text(rep))
    print("Saved: " + "  ".join(paths.values()))
    if rep["overall"] == "ERROR":
        return 2
    if a.strict and rep["overall"] == "FAIL":
        return 1
    return 0


def cmd_sr(a):
    """Quick: sampling rate / channels / format of every file (header only, very fast)."""
    rates_all = set()
    invalid = False
    for spec in a.paths:
        name = os.path.basename(os.path.normpath(spec)) or spec
        sd = load_split(name, spec)
        hs = scan_headers([i.path for i in sd.items], workers=32)
        ok = [h for h in hs if "error" not in h]
        sr, ch, fm = (
            Counter(h["sr"] for h in ok),
            Counter(h["channels"] for h in ok),
            Counter(f'{h["format"]}/{h["subtype"]}' for h in ok),
        )
        if not ok:
            invalid = True
        rates_all |= set(sr)
        print(
            f"{spec}\n  files: {len(hs)}   hours: {sum(h['dur'] for h in ok)/3600:.2f}   unreadable: {len(hs)-len(ok)}"
        )
        for r, n in sr.most_common():
            print(f"  sampling rate : {r} Hz  x{n} ({100*n/max(1,len(ok)):.1f}%)")
        print(
            "  channels      : " + ", ".join(f"{c} x{n}" for c, n in ch.most_common())
        )
        print(
            "  format        : "
            + ", ".join(f"{k} x{n}" for k, n in fm.most_common())
            + "\n"
        )
    if invalid:
        print("Incomplete sampling-rate coverage.")
        return 2
    if len(rates_all) == 1:
        print(f"=> Readable headers use {next(iter(rates_all))} Hz.")
    elif rates_all:
        print(f"=> MIXED sampling rates: {sorted(rates_all)}")
    return 0


def cmd_trim(a):
    """Quick: only the VAD-trim (edge silence) check."""
    o = _opts(a, fingerprint=False)
    splits = {}
    for spec in a.paths:
        n = os.path.basename(os.path.normpath(spec)) or spec
        if n in splits:
            n = f"{n}_{len(splits)+1}"
        splits[n] = load_split(n, spec)
    rep = audit_splits(splits, o, ["vad_trim", "silence_shortcut"])
    print(render_text(rep))
    return 2 if rep["overall"] == "ERROR" else 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="speechaudit", description="Integrity checker for speech datasets."
    )
    ap.add_argument("--version", action="version", version=f"speechaudit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="full audit of train/dev/test(/eval) splits")
    for n in ("train", "dev", "test", "eval"):
        c.add_argument(
            f"--{n}",
            metavar="PATH",
            help=f"{n} split: folder, Kaldi data dir, .csv/.tsv/.jsonl/.json manifest, or ASVspoof style AUDIO_DIR::protocol.txt",
        )
    c.add_argument(
        "--split",
        action="append",
        metavar="NAME=PATH",
        help="extra / custom split (repeatable)",
    )
    c.add_argument(
        "--out",
        default="speechaudit_report",
        help="output folder for report.html/.json/.txt",
    )
    c.add_argument("--skip", nargs="*", choices=ALL_CHECKS, help="checks to skip")
    c.add_argument(
        "--no-fingerprint",
        action="store_true",
        help="skip near-duplicate fingerprinting (faster)",
    )
    c.add_argument(
        "--embeddings",
        action="store_true",
        help="(experimental) voice-embedding overlap check; needs torch + speechbrain",
    )
    c.add_argument("--emb-threshold", type=float, default=0.5)
    c.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 1 if the overall verdict is FAIL (for CI)",
    )
    _common(c)
    c.set_defaults(fn=cmd_check)

    s = sub.add_parser(
        "sr", help="quickly print sampling rate / channels / format of dataset(s)"
    )
    s.add_argument("paths", nargs="+")
    s.set_defaults(fn=cmd_sr)

    t = sub.add_parser(
        "trim", help="quickly check whether dataset(s) are VAD-trimmed (edge silence)"
    )
    t.add_argument("paths", nargs="+")
    _common(t)
    t.set_defaults(fn=cmd_trim)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (OSError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
