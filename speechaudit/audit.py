"""Orchestrates all checks and builds the report dictionary."""

from __future__ import annotations

import random
import re
import statistics
import numpy as np
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from typing import Dict, List, Optional

from . import __version__
from .audio import analyze_file, scan_headers
from .dataset import AUDIO_EXTS, SplitData, load_split
from .duplicates import find_exact, find_near

ORDER = {"ERROR": 3, "PASS": 0, "NOTE": 0, "SKIP": 0, "WARN": 1, "FAIL": 2}


@dataclass
class Options:
    workers: int = 4
    max_files: int = 0  # 0 = analyze every file
    seed: int = 0
    top_db: float = 35.0  # silence threshold below the loud-speech level
    margin_db: float = 8.0  # minimum margin above the noise floor
    edge_max: float = 0.25  # seconds of leading/trailing silence tolerated
    speaker_level: Optional[int] = None
    speaker_regex: Optional[str] = None
    fingerprint: bool = True
    embeddings: bool = False
    emb_threshold: float = 0.5
    emb_max: int = 300
    min_dur: float = 0.2
    quiet: bool = False
    profile: str = "General"
    method: str = "energy"
    trim_low: float = 5
    trim_high: float = 50
    clip_limit: float = 0.01
    class_min: float = 10
    auc_limit: float = 0.65
    text_limit: float = 10
    overlap: float = 1
    dc_limit: float = 0.02
    max_samples: int = 16000000
    fp_budget: int = 1000000
    speaker_policy: str = "auto"
    text_policy: str = "auto"

    def __post_init__(self):
        if not all(np.isfinite(x) for x in vars(self).values() if isinstance(x, float)):
            raise ValueError("Limits must be finite")
        if not (
            0 <= self.trim_low <= self.trim_high <= 100
            and 0 <= self.clip_limit <= 1
            and 0.5 <= self.auc_limit <= 1
            and 0 <= self.text_limit <= 100
            and self.overlap > 0
            and 0 <= self.class_min <= 100
            and self.margin_db >= 0
            and self.edge_max >= 0
            and self.min_dur >= 0
            and self.dc_limit >= 0
            and self.top_db > 0
            and self.max_files >= 0
            and self.max_samples > 0
            and self.fp_budget > 0
            and self.workers >= 1
            and self.method in ("energy", "silero", "combined")
        ):
            raise ValueError("Invalid analysis thresholds or limits")


def _check(cid, title, status, summary, lines=None, tables=None, recs=None, data=None):
    return {
        "id": cid,
        "title": title,
        "status": status,
        "summary": summary,
        "lines": lines or [],
        "tables": tables or [],
        "recommendations": recs or [],
        "data": data or {},
    }


def progress(done, total):
    pass


def _log(opts, msg):
    if not opts.quiet:
        print(msg, file=sys.stderr, flush=True)


def _tag(rec, item):
    rec["label"], rec["meta"], rec["speaker"] = item.label, item.meta, item.speaker


def _pct(a, b):
    return 100.0 * a / b if b else 0.0


def _short(path, n=70):
    return path if len(path) <= n else "..." + path[-(n - 3) :]


# ------------------------------------------------------------------ individual checks
def check_sampling(splits: Dict[str, SplitData], headers: Dict[str, List[dict]]):
    rows, data, all_rates = [], {}, set()
    for name, hs in headers.items():
        ok = [h for h in hs if "error" not in h]
        sr, ch, sub = (
            Counter(h["sr"] for h in ok),
            Counter(h["channels"] for h in ok),
            Counter(f'{h["format"]}/{h["subtype"]}' for h in ok),
        )
        hours = sum(h["dur"] for h in ok) / 3600
        all_rates |= set(sr)
        dom = sr.most_common(1)[0][0] if sr else None
        data[name] = {
            "sampling_rates": dict(sr),
            "channels": dict(ch),
            "formats": dict(sub),
            "files": len(hs),
            "unreadable": len(hs) - len(ok),
            "hours": round(hours, 3),
            "dominant_rate": dom,
        }
        rate_txt = ", ".join(
            f"{r} Hz x{n} ({_pct(n, len(ok)):.1f}%)" for r, n in sr.most_common()
        )
        rows.append(
            [
                name,
                str(len(hs)),
                f"{hours:.2f}",
                rate_txt or "-",
                ", ".join(f"{c}ch x{n}" for c, n in ch.most_common()) or "-",
                ", ".join(f"{k} x{n}" for k, n in sub.most_common(3)) or "-",
            ]
        )
    table = {
        "title": "Sampling rate / format per split",
        "columns": [
            "split",
            "files",
            "hours",
            "sampling rate",
            "channels",
            "format/subtype",
        ],
        "rows": rows,
    }
    if not all_rates:
        return _check(
            "sampling_rate",
            "Sampling rate",
            "ERROR",
            "No readable audio headers.",
            tables=[table],
            data={"rates": data, "dataset_rate": None},
        )
    if len(all_rates) == 1:
        r = next(iter(all_rates), None)
        return _check(
            "sampling_rate",
            "Sampling rate",
            "WARN" if any(v["unreadable"] for v in data.values()) else "PASS",
            f"Readable headers use one sampling rate: {r} Hz.",
            tables=[table],
            data={"rates": data, "dataset_rate": r},
        )
    mixed = [n for n, d in data.items() if len(d["sampling_rates"]) > 1]
    dom = {n: d["dominant_rate"] for n, d in data.items()}
    lines = []
    if mixed:
        lines.append("Mixed rates inside split(s): " + ", ".join(mixed))
    if len(set(dom.values())) > 1:
        lines.append(
            "Dominant rate differs between splits: "
            + ", ".join(f"{n}={r} Hz" for n, r in dom.items())
        )
    return _check(
        "sampling_rate",
        "Sampling rate",
        "WARN",
        f"Multiple sampling rates found: {sorted(all_rates)}.",
        lines=lines,
        tables=[table],
        recs=[
            "Resample everything to one rate (e.g. 16 kHz) before training and evaluation, or report the rates in your paper."
        ],
        data={"rates": data, "dataset_rate": None},
    )


def _trim_label(p_untrimmed, opts):
    if p_untrimmed <= opts.trim_low:
        return "TRIMMED"
    if p_untrimmed <= opts.trim_high:
        return "PARTLY TRIMMED"
    return "NOT TRIMMED"


def check_trim(records: Dict[str, List[dict]], opts: Options):
    rows, data, labels, worst_lines = [], {}, {}, []
    for name, recs in records.items():
        ok = [
            r
            for r in recs
            if "error" not in r and not r.get("silent") and r.get("lead") is not None
        ]
        if not ok:
            labels[name] = None
            data[name] = {"analyzed": 0}
            rows.append([name, "0", "-", "-", "-", "-", "n/a"])
            continue
        lead = [r["lead"] for r in ok]
        trail = [r["trail"] for r in ok]
        bad = [r for r in ok if r["lead"] > opts.edge_max or r["trail"] > opts.edge_max]
        pu = _pct(len(bad), len(ok))
        labels[name] = _trim_label(pu, opts)
        p95 = lambda v: sorted(v)[int(0.95 * (len(v) - 1))]
        data[name] = {
            "analyzed": len(ok),
            "untrimmed_files": len(bad),
            "untrimmed_pct": round(pu, 2),
            "label": labels[name],
            "lead_median_s": round(statistics.median(lead), 3),
            "trail_median_s": round(statistics.median(trail), 3),
            "lead_p95_s": round(p95(lead), 3),
            "trail_p95_s": round(p95(trail), 3),
        }
        rows.append(
            [
                name,
                str(len(ok)),
                f"{statistics.median(lead):.2f} / {p95(lead):.2f}",
                f"{statistics.median(trail):.2f} / {p95(trail):.2f}",
                f"{len(bad)} ({pu:.1f}%)",
                f"> {opts.edge_max:g}s",
                labels[name],
            ]
        )
        for r in sorted(bad, key=lambda r: -(r["lead"] + r["trail"]))[:3]:
            worst_lines.append(
                f"{name}: {_short(r['path'])}  lead={r['lead']:.2f}s trail={r['trail']:.2f}s"
            )
    flag_rows = []
    for name, recs in records.items():
        by_flag = defaultdict(list)
        for r in recs:
            if (
                "error" not in r
                and not r.get("silent")
                and r.get("lead") is not None
                and r.get("meta", {}).get("trim")
            ):
                by_flag[r["meta"]["trim"]].append(r)
        for flag, rs in sorted(by_flag.items()):
            bad = sum(
                1 for r in rs if r["lead"] > opts.edge_max or r["trail"] > opts.edge_max
            )
            flag_rows.append(
                [
                    name,
                    flag,
                    str(len(rs)),
                    f"{statistics.median([r['lead'] for r in rs]):.2f}",
                    f"{statistics.median([r['trail'] for r in rs]):.2f}",
                    f"{_pct(bad, len(rs)):.1f}%",
                ]
            )
    table = {
        "title": "Leading / trailing silence (median / 95th percentile, seconds)",
        "columns": [
            "split",
            "files",
            "leading",
            "trailing",
            "files with long edge silence",
            "limit",
            "verdict",
        ],
        "rows": rows,
    }
    extra = []
    if flag_rows:
        extra.append(
            {
                "title": "Protocol's own trim flag vs measured silence",
                "columns": [
                    "split",
                    "flag in protocol",
                    "files",
                    "median lead (s)",
                    "median trail (s)",
                    "files measured as untrimmed",
                ],
                "rows": flag_rows,
            }
        )
    known = {k: v for k, v in labels.items() if v}
    if not known:
        return _check(
            "vad_trim",
            "Edge silence and trimming",
            "SKIP",
            "No analyzable audio.",
            tables=[table] + extra,
            data=data,
        )
    note = (
        f"{'Energy' if opts.method=='energy' else 'Silero'} estimate. This cannot prove prior trimming. A file counts as untrimmed when its leading or trailing silence "
        f"is longer than {opts.edge_max:g}s."
    )
    if len(known) != len(records):
        return _check(
            "vad_trim",
            "Edge silence and trimming",
            "WARN",
            "At least one split lacks measurable activity.",
            lines=[note],
            tables=[table] + extra,
            data=data,
        )
    if len(set(known.values())) > 1:
        return _check(
            "vad_trim",
            "Edge silence and trimming",
            "WARN",
            "Edge-silence categories differ across splits: "
            + ", ".join(f"{n}={v}" for n, v in known.items())
            + ".",
            lines=[note] + worst_lines,
            tables=[table] + extra,
            recs=[
                "Apply the same VAD / trimming to every split. A train/test mismatch in edge silence can change scores noticeably."
            ],
            data=data,
        )
    label = next(iter(known.values()))
    if label == "TRIMMED":
        return _check(
            "vad_trim",
            "Edge silence and trimming",
            "PASS",
            "Measured splits have low edge silence.",
            lines=[note],
            tables=[table] + extra,
            data=data,
        )
    status = "WARN" if label == "PARTLY TRIMMED" else "NOTE"
    return _check(
        "vad_trim",
        "Edge silence and trimming",
        status,
        f"Measured splits fall in the {label.lower()} category.",
        lines=[note] + worst_lines,
        tables=[table] + extra,
        recs=(
            [
                "If your pipeline assumes trimmed audio, run a VAD on all splits (train, dev and eval) before use."
            ]
            if label != "TRIMMED"
            else []
        ),
        data=data,
    )


def _auc(pos, neg):
    """P(score_pos > score_neg) via Mann-Whitney ranks; 0.5 = no separation."""
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float(
        (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    )


def check_silence_shortcut(
    records: Dict[str, List[dict]], opts: Options, min_per_class: int = 10
):
    """Does edge silence alone reveal the class label? (cf. Mueller et al., 2021, ASVspoof silence artifact)"""
    rows, att_rows, lines, data, worst = [], [], [], {}, 0.5
    any_labels = False
    for name, recs in records.items():
        ok = [
            r
            for r in recs
            if r.get("label")
            and "error" not in r
            and not r.get("silent")
            and r.get("lead") is not None
        ]
        if not ok:
            continue
        any_labels = True
        counts = Counter(r["label"] for r in ok)
        pos_label = "bonafide" if "bonafide" in counts else counts.most_common(1)[0][0]
        pos = [r for r in ok if r["label"] == pos_label]
        neg = [r for r in ok if r["label"] != pos_label]
        if len(pos) < min_per_class or len(neg) < min_per_class:
            continue
        med = lambda v: statistics.median(v)
        a_lead = _auc([r["lead"] for r in pos], [r["lead"] for r in neg])
        a_both = _auc(
            [r["lead"] + r["trail"] for r in pos], [r["lead"] + r["trail"] for r in neg]
        )
        a_lead, a_both = max(a_lead, 1 - a_lead), max(a_both, 1 - a_both)
        worst = max(worst, a_lead, a_both)
        data[name] = {
            "positive_class": pos_label,
            "n_pos": len(pos),
            "n_neg": len(neg),
            "auc_leading_silence": round(a_lead, 3),
            "auc_lead_plus_trail": round(a_both, 3),
            "median_edge_s": {
                pos_label: round(med([r["lead"] + r["trail"] for r in pos]), 3),
                "others": round(med([r["lead"] + r["trail"] for r in neg]), 3),
            },
        }
        rows.append(
            [
                name,
                f"{pos_label} ({len(pos)})",
                f"others ({len(neg)})",
                f"{med([r['lead'] for r in pos]):.2f} / {med([r['trail'] for r in pos]):.2f}",
                f"{med([r['lead'] for r in neg]):.2f} / {med([r['trail'] for r in neg]):.2f}",
                f"{a_lead:.2f}",
                f"{a_both:.2f}",
            ]
        )
        by_att = defaultdict(list)
        for r in ok:
            by_att[r["meta"].get("attack") or r["label"]].append(r["lead"] + r["trail"])
        for att, v in sorted(by_att.items()):
            if len(v) >= 5:
                att_rows.append([name, att, str(len(v)), f"{med(v):.2f}"])
        if max(a_lead, a_both) >= opts.auc_limit:
            lines.append(
                f"{name}: edge silence alone separates '{pos_label}' from the rest with AUC {max(a_lead, a_both):.2f} "
                f"(0.50 = chance ranking). A model can exploit this instead of learning the real task."
            )
    if not any_labels:
        return _check(
            "silence_shortcut",
            "Silence shortcut (class vs edge silence)",
            "SKIP",
            "No class labels available.",
            recs=[
                "Use a manifest with a 'label' column or an ASVspoof protocol: --test AUDIO_DIR::trial_metadata.txt"
            ],
        )
    if not rows:
        return _check(
            "silence_shortcut",
            "Silence shortcut (class vs edge silence)",
            "SKIP",
            f"Need at least {min_per_class} files in each of two classes in a split.",
        )
    tables = [
        {
            "title": "Edge silence by class (median leading / trailing seconds) and silence-only AUC",
            "columns": [
                "split",
                "class A",
                "other classes",
                "A lead/trail",
                "others lead/trail",
                "AUC lead",
                "AUC lead+trail",
            ],
            "rows": rows,
        }
    ]
    if att_rows:
        tables.append(
            {
                "title": "Median leading+trailing silence per attack / class (seconds)",
                "columns": ["split", "attack / class", "files", "median edge silence"],
                "rows": att_rows[:60],
            }
        )
    if len(data) < len(records):
        lines.append(
            "Excluded splits with insufficient labels or activity: "
            + ", ".join(k for k in records if k not in data)
        )
    if worst >= opts.auc_limit:
        return _check(
            "silence_shortcut",
            "Silence shortcut (class vs edge silence)",
            "WARN",
            f"Edge silence is predictive of the label (AUC up to {worst:.2f}).",
            lines=lines,
            tables=tables,
            recs=[
                "Trim or equalize leading/trailing silence for ALL classes (same VAD, same margins) and report results with and without trimming."
            ],
            data=data,
        )
    return _check(
        "silence_shortcut",
        "Silence shortcut (class vs edge silence)",
        "PASS" if len(data) == len(records) else "NOTE",
        f"Below the selected warning threshold (AUC <= {worst:.2f}).",
        lines=lines,
        tables=tables,
        data=data,
    )


def check_sanity(splits, headers, records, opts):
    rows, data, examples = [], {}, []
    for name in splits:
        hs, recs = headers[name], records[name]
        unreadable = [
            (splits[name].items[i].path, h["error"])
            for i, h in enumerate(hs)
            if "error" in h
        ]
        unreadable.extend((r["path"], r["error"]) for r in recs if "error" in r)
        short = [r for r in recs if "error" not in r and r["dur"] < opts.min_dur]
        zero = [r for r in recs if r.get("all_zero") or r.get("silent")]
        clip = [r for r in recs if r.get("clip_frac", 0) > opts.clip_limit]
        data[name] = {
            "unreadable": len(unreadable),
            "too_short": len(short),
            "silent_or_empty": len(zero),
            "clipped": len(clip),
        }
        rows.append(
            [
                name,
                str(len(unreadable)),
                str(len(short)),
                str(len(zero)),
                str(len(clip)),
            ]
        )
        for p, e in unreadable[:3]:
            examples.append(f"{name} unreadable: {_short(p)} ({e[:60]})")
        for r in zero[:3]:
            examples.append(f"{name} no activity/empty: {_short(r['path'])}")
        for r in clip[:2]:
            examples.append(
                f"{name} clipped ({r['clip_frac']*100:.1f}% samples): {_short(r['path'])}"
            )
    table = {
        "title": "Audio sanity",
        "columns": [
            "split",
            "unreadable",
            f"shorter than {opts.min_dur:g}s",
            "no activity / all-zero",
            f"clipped (>{opts.clip_limit:.2%} samples)",
        ],
        "rows": rows,
    }
    total = sum(sum(d.values()) for d in data.values())
    if total == 0:
        return _check(
            "sanity",
            "Audio sanity",
            "PASS",
            "No unreadable, empty, very short or clipped files.",
            tables=[table],
            data=data,
        )
    return _check(
        "sanity",
        "Audio sanity",
        "WARN",
        f"{total} issue(s) found.",
        lines=examples,
        tables=[table],
        recs=[
            "Remove or repair unreadable, empty and very short files before training or scoring."
        ],
        data=data,
    )


def check_duplicates(records_by_split: Dict[str, List[dict]], opts: Options):
    flat = [
        dict(r, split=s, source_record=r)
        for s, rs in records_by_split.items()
        for r in rs
        if "error" not in r
    ]
    if not any(not r.get("all_zero") for r in flat):
        return _check("duplicates", "Duplicate audio", "SKIP", "No comparable audio.")
    groups = find_exact(flat)
    exact_pairs, cross_exact, within_exact = set(), [], 0
    for g in groups:
        kind = "binary" if len({flat[j]["sha_file"] for j in g}) == 1 else "decoded"
        conflict = len({flat[j]["label"] for j in g if flat[j].get("label")}) > 1
        for i in g:
            flat[i]["source_record"]["duplicate"] = kind
            flat[i]["source_record"]["conflict"] = conflict
        if len({flat[i]["split"] for i in g}) > 1:
            cross_exact.append(g)
        else:
            within_exact += len(g) - 1
    near = (
        find_near(flat, exact_pairs, min_overlap_s=opts.overlap)
        if opts.fingerprint
        else []
    )
    for pair in near:
        for key in ("i", "j"):
            r = flat[pair[key]]["source_record"]
            r["near"] = True
            r.setdefault("matches", []).append(
                flat[pair["j" if key == "i" else "i"]]["path"]
            )
    cross_near = [p for p in near if flat[p["i"]]["split"] != flat[p["j"]]["split"]]
    within_near = len(near) - len(cross_near)
    lines = []
    for g in cross_exact[:10]:
        lines.append(
            "EXACT  "
            + "  <->  ".join(
                f"[{flat[i]['split']}] {_short(flat[i]['path'], 45)}" for i in g[:3]
            )
        )
    for p in sorted(cross_near, key=lambda p: -p["similarity"])[:10]:
        a, b = flat[p["i"]], flat[p["j"]]
        lines.append(
            f"NEAR   [{a['split']}] {_short(a['path'], 40)}  <->  [{b['split']}] {_short(b['path'], 40)}  sim={p['similarity']} overlap={p['overlap_s']}s"
        )
    pair_counts = Counter()
    for g in cross_exact:
        for a, b in combinations(sorted({flat[i]["split"] for i in g}), 2):
            pair_counts[f"{a} vs {b} (exact)"] += 1
    for p in cross_near:
        a, b = sorted((flat[p["i"]]["split"], flat[p["j"]]["split"]))
        pair_counts[f"{a} vs {b} (near)"] += 1
    rows = [[k, str(v)] for k, v in sorted(pair_counts.items())]
    names = list(records_by_split)
    matrix = [
        [a]
        + [
            "—" if a == b else str(pair_counts[f"{min(a,b)} vs {max(a,b)} (exact)"])
            for b in names
        ]
        for a in names
    ]
    tables = (
        [
            {
                "title": "Cross-split duplicates",
                "columns": ["split pair", "duplicate groups/pairs"],
                "rows": rows,
            }
        ]
        if rows
        else []
    )
    if len(names) > 1:
        tables.append(
            dict(
                title="Exact duplicate groups across splits",
                columns=["Split"] + names,
                rows=matrix,
            )
        )
    data = {
        "cross_exact_groups": len(cross_exact),
        "cross_near_pairs": len(cross_near),
        "within_split_exact": within_exact,
        "within_split_near": within_near,
        "near_checked": opts.fingerprint,
    }
    summ = f"{len(cross_exact)} exact and {len(cross_near)} near-duplicate cross-split match(es); {within_exact} exact / {within_near} near duplicates inside splits."
    if opts.fingerprint:
        eligible = sum(
            r.get("fp") is not None and len(r["fp"]) * 0.0256 >= opts.overlap
            for r in flat
        )
        data["near_eligible"] = eligible
        data["eligible_per_split"] = dict(
            Counter(
                r["split"]
                for r in flat
                if r.get("fp") is not None and len(r["fp"]) * 0.0256 >= opts.overlap
            )
        )
        summ += (
            f" {eligible}/{len(flat)} recordings meet the minimum fingerprint length."
        )
    if not opts.fingerprint:
        summ += " (near-duplicate search was disabled)"
    if cross_exact or any(r["source_record"].get("conflict") for r in flat):
        st = "FAIL"
    elif cross_near or within_exact or within_near:
        st = "WARN"
    else:
        st = "PASS"
    if (
        opts.fingerprint
        and (eligible < 2 or len(data["eligible_per_split"]) < len(records_by_split))
        and st == "PASS"
    ):
        st = "NOTE"
        summ += " Near comparison unavailable for one or more splits."
    if len({r["split"] for r in flat if not r["all_zero"]}) < 2:
        summ = "Cross-split comparison unavailable. " + summ
        if st in ("PASS", "NOTE"):
            st = "SKIP"
    recs = (
        ["Review matching files and labels before changing any split."]
        if st in ("FAIL", "WARN")
        else []
    )
    return _check(
        "duplicates",
        "Duplicate audio across splits",
        st,
        summ,
        lines=lines,
        tables=tables,
        recs=recs,
        data=data,
    )


def _is_train(name):
    return name.lower().startswith("train")


def check_speakers(
    splits: Dict[str, SplitData], emb_result: Optional[dict], opts: Options
):
    have = {n: {i.speaker for i in s.items if i.speaker} for n, s in splits.items()}
    have = {n: v for n, v in have.items() if v}
    rows, lines, data, status = [], [], {}, "PASS"
    if len(have) >= 2:
        for a, b in combinations(have, 2):
            common = have[a] & have[b]
            if common:
                level = "FAIL" if (_is_train(a) or _is_train(b)) else "WARN"
                if ORDER[level] > ORDER[status]:
                    status = level
                lines.append(
                    f"{a} vs {b}: {len(common)} shared speaker(s), e.g. {', '.join(sorted(common)[:5])}"
                )
            rows.append(
                [
                    a,
                    b,
                    str(len(have[a])),
                    str(len(have[b])),
                    str(len(common)),
                    f"{_pct(len(common), min(len(have[a]), len(have[b]))):.1f}%",
                ]
            )
            data[f"{a}|{b}"] = {"shared": len(common)}
    elif not emb_result:
        missing = [n for n in splits if n not in have]
        return _check(
            "speakers",
            "Speaker overlap",
            "SKIP",
            "Speaker IDs not available for enough splits (missing: "
            + ", ".join(missing)
            + ").",
            recs=[
                "Provide speaker IDs: use a manifest with a 'speaker' column, a Kaldi utt2spk, "
                "--speaker-level N (folder depth) or --speaker-regex 'pattern(\\w+)', or try --embeddings."
            ],
        )
    tables = (
        [
            {
                "title": "Speaker overlap between splits",
                "columns": [
                    "split A",
                    "split B",
                    "speakers A",
                    "speakers B",
                    "shared",
                    "shared / smaller split",
                ],
                "rows": rows,
            }
        ]
        if rows
        else []
    )
    if emb_result:
        et = [
            [
                n,
                str(v["files"]),
                str(v["matches"]),
                f"{v['fraction']*100:.1f}%",
                f"{v['median_best_cosine']:.2f}",
            ]
            for n, v in emb_result.items()
        ]
        tables.append(
            {
                "title": f"Voice-embedding check vs train (cosine >= {opts.emb_threshold}) [experimental]",
                "columns": [
                    "split",
                    "files checked",
                    "files with a matching voice in train",
                    "fraction",
                    "median best cosine",
                ],
                "rows": et,
            }
        )
        for n, v in emb_result.items():
            if v["fraction"] > 0.2:
                status = "FAIL" if status != "FAIL" else status
                lines.append(
                    f"{n}: {v['fraction']*100:.0f}% of files closely match a voice in train (embedding-based)."
                )
        data["embeddings"] = emb_result
    summ = (
        "No speaker overlap between splits."
        if status == "PASS"
        else "Speakers are shared between splits."
    )
    recs = (
        [
            "Re-split by speaker. (Ignore this if your task is speaker-dependent by design, e.g. speaker-adapted ASR.)"
        ]
        if status != "PASS"
        else []
    )
    return _check(
        "speakers",
        "Speaker overlap",
        status,
        summ,
        lines=lines,
        tables=tables,
        recs=recs,
        data=data,
    )


_PUNCT = re.compile(r"[^\w\s']", re.UNICODE)


def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", t.lower())).strip()


def check_transcripts(splits: Dict[str, SplitData], opts):
    texts = {
        n: [normalize_text(i.text) for i in s.items if i.text]
        for n, s in splits.items()
    }
    texts = {n: [t for t in v if t] for n, v in texts.items() if v}
    texts = {n: v for n, v in texts.items() if v}
    if len(texts) < 2:
        return _check(
            "transcripts",
            "Transcript overlap",
            "SKIP",
            "Transcripts not available for enough splits.",
            recs=[
                "Add a 'text' column to your manifest, a Kaldi 'text' file, or .txt files next to the audio."
            ],
        )
    rows, lines, status, data = [], [], "PASS", {}
    for a, b in combinations(texts, 2):
        sa, sb = set(texts[a]), set(texts[b])
        common = sa & sb
        # fraction of the *non-train* side's utterances whose sentence appears in the other split
        eval_side, other = (b, a) if _is_train(a) else (a, b)
        frac = _pct(
            sum(1 for t in texts[eval_side] if t in (sa if eval_side == b else sb)),
            len(texts[eval_side]),
        )
        rows.append(
            [
                a,
                b,
                str(len(sa)),
                str(len(sb)),
                str(len(common)),
                f"{frac:.1f}% of {eval_side}",
            ]
        )
        data[f"{a}|{b}"] = {
            "shared_sentences": len(common),
            "pct_of_eval": round(frac, 2),
        }
        if common:
            lines.append(
                f'{a} vs {b}: {len(common)} shared sentence(s), e.g. "{sorted(common, key=len, reverse=True)[0][:80]}"'
            )
            level = (
                "FAIL"
                if (_is_train(a) or _is_train(b)) and frac > opts.text_limit
                else "WARN"
            )
            if ORDER[level] > ORDER[status]:
                status = level
    table = {
        "title": "Transcript overlap (after lower-casing and punctuation removal)",
        "columns": [
            "split A",
            "split B",
            "unique sentences A",
            "unique sentences B",
            "shared",
            "utterances affected",
        ],
        "rows": rows,
    }
    summ = (
        "No shared sentences between splits."
        if status == "PASS"
        else "Some sentences appear in more than one split."
    )
    recs = (
        [
            "Make train/dev/eval text-disjoint if your task generalizes to new sentences (language-model leakage inflates ASR scores). "
            "Ignore if fixed prompts are intended (e.g. text-dependent verification)."
        ]
        if status != "PASS"
        else []
    )
    return _check(
        "transcripts",
        "Transcript overlap",
        status,
        summ,
        lines=lines,
        tables=[table],
        recs=recs,
        data=data,
    )


def check_metadata(splits: Dict[str, SplitData]):
    rows, lines, warn = [], [], False
    for n, s in splits.items():
        rows.append(
            [
                n,
                s.kind,
                str(len(s.items)),
                "yes" if s.has("speaker") else "no",
                "yes" if s.has("text") else "no",
                "yes" if s.has("label") else "no",
                ", ".join(s.docs_found) or "none",
            ]
        )
        if s.exceptions:
            warn = True
            lines.append(f"{n}: " + str(dict(Counter(t for _, t in s.exceptions))))
        if s.missing_files:
            warn = True
            lines.append(
                f"{n}: {s.missing_files} file(s) listed in the manifest were not found on disk."
            )
        lines += [f"{n}: {x}" for x in s.notes]
    table = {
        "title": "Metadata available",
        "columns": [
            "split",
            "source type",
            "files",
            "speaker IDs",
            "transcripts",
            "labels",
            "license/readme in folder",
        ],
        "rows": rows,
    }
    nodoc = [n for n, s in splits.items() if not s.docs_found]
    recs = []
    if nodoc:
        recs.append(
            "No LICENSE/README found next to: "
            + ", ".join(nodoc)
            + ". Document the license and collection details for reproducibility."
        )
    return _check(
        "metadata",
        "Metadata & documentation",
        "WARN" if warn else "NOTE",
        "Metadata issues found." if warn else "Informational.",
        lines=lines,
        tables=[table],
        recs=recs,
    )


# ------------------------------------------------------------------ orchestration
def run_audit(
    split_specs: Dict[str, str], opts: Options, checks: Optional[List[str]] = None
) -> dict:
    splits: Dict[str, SplitData] = {}
    for name, spec in split_specs.items():
        _log(opts, f"[load] {name}: {spec}")
        splits[name] = load_split(
            name, spec, opts.speaker_level, opts.speaker_regex, AUDIO_EXTS
        )
        _log(
            opts, f"       {len(splits[name].items)} audio files ({splits[name].kind})"
        )
    return audit_splits(splits, opts, checks)


def audit_splits(
    splits: Dict[str, SplitData], opts: Options, checks: Optional[List[str]] = None
) -> dict:
    want = (
        set(checks)
        if checks is not None
        else {
            "sampling_rate",
            "vad_trim",
            "silence_shortcut",
            "sanity",
            "duplicates",
            "speakers",
            "transcripts",
            "metadata",
        }
    )
    if not want:
        raise ValueError("Choose at least one check")
    heavy = bool(want & {"vad_trim", "silence_shortcut", "sanity", "duplicates"})

    headers = {}
    for name, s in splits.items():
        _log(opts, f"[scan ] headers of {name} ({len(s.items)} files)")
        headers[name] = scan_headers(
            [i.path for i in s.items], workers=max(8, opts.workers * 4)
        )

    records: Dict[str, List[dict]] = {n: [] for n in splits}
    sampled = {}
    limited = False
    if heavy:
        rng = random.Random(opts.seed)
        tasks, owners = [], []
        ao = {
            "method": opts.method,
            "max_samples": opts.max_samples,
            "top_db": opts.top_db,
            "margin_db": opts.margin_db,
            "fingerprint": opts.fingerprint and "duplicates" in want,
        }
        for name, s in splits.items():
            idx = [k for k, h in enumerate(headers[name]) if "error" not in h]
            if opts.max_files and len(idx) > opts.max_files:
                idx = sorted(rng.sample(idx, opts.max_files))
            sampled[name] = (len(idx), len(s.items))
            for k in idx:
                tasks.append((s.items[k].path, ao))
                owners.append((name, k))
        if ao["fingerprint"]:
            # Allocate scarce frames across splits in a seeded round-robin.
            from itertools import zip_longest

            pools = defaultdict(list)
            for j, (owner, k) in enumerate(owners):
                pools[owner].append(j)
            for pool in pools.values():
                rng.shuffle(pool)
            remaining = opts.fp_budget
            for group in zip_longest(*pools.values()):
                for j in group:
                    if j is None:
                        continue
                    owner, k = owners[j]
                    cost = max(
                        0, int(np.ceil(headers[owner][k]["dur"] * 5000 / 128)) - 16
                    )
                    if cost <= remaining:
                        remaining -= cost
                    else:
                        limited = True
                        tasks[j] = (tasks[j][0], dict(ao, fingerprint=False))
        _log(
            opts,
            f"[audio] analyzing {len(tasks)} files with {opts.workers} worker(s) ...",
        )
        from contextlib import nullcontext

        frames = 0
        with (
            ProcessPoolExecutor(max_workers=opts.workers)
            if opts.workers > 1 and len(tasks) > 8
            else nullcontext()
        ) as ex:
            for start in range(0, len(tasks), 64):
                batch = tasks[start : start + 64]
                stream = (
                    ex.map(analyze_file, batch, chunksize=4)
                    if ex
                    else map(analyze_file, batch)
                )
                for n, rec in enumerate(stream, start + 1):
                    owner, k = owners[n - 1]
                    if rec.get("fp") is not None:
                        frames += len(rec["fp"])
                        if frames > opts.fp_budget:
                            limited = True
                            rec.pop("fp", None)
                    _tag(rec, splits[owner].items[k])
                    records[owner].append(rec)
                    if n % 10 == 0 or n == len(tasks):
                        progress(n, len(tasks))
        for name, rs in records.items():
            sampled[name] = (sum("error" not in r for r in rs), len(splits[name].items))

    emb_result = None
    if opts.embeddings and "speakers" in want:
        _log(opts, "[embed] computing speaker embeddings (experimental) ...")
        from .embeddings import cross_split_similarity

        rng = random.Random(opts.seed)
        paths = {}
        for n, s in splits.items():
            ps = [i.path for i in s.items]
            paths[n] = rng.sample(ps, opts.emb_max) if len(ps) > opts.emb_max else ps
        ref = next((n for n in splits if _is_train(n)), next(iter(splits)))
        emb_result = cross_split_similarity(paths, ref, opts.emb_threshold)

    results = []
    if "sampling_rate" in want:
        results.append(check_sampling(splits, headers))
    if "vad_trim" in want:
        results.append(check_trim(records, opts))
    if "silence_shortcut" in want:
        results.append(check_silence_shortcut(records, opts))
    if "sanity" in want:
        results.append(check_sanity(splits, headers, records, opts))
    if "duplicates" in want:
        results.append(check_duplicates(records, opts))
    if "speakers" in want:
        results.append(check_speakers(splits, emb_result, opts))
    if "transcripts" in want:
        results.append(check_transcripts(splits, opts))
    if "metadata" in want:
        results.append(check_metadata(splits))

    files = []
    if heavy:
        from .extras import enrich

        files, extra = enrich(splits, records, headers, opts, limited, want)
        results.extend(extra)
    for c in results:
        if c["id"] == "duplicates" and limited:
            c["data"]["near_complete"] = False
            c["lines"].append(
                "Eligible fingerprints by split: "
                + str(c["data"].get("eligible_per_split", {}))
            )
        if c["id"] in ("speakers", "transcripts"):
            is_spk = c["id"] == "speakers"
            rule = opts.speaker_policy if is_spk else opts.text_policy
            expected = opts.profile in (
                ("Speaker identification", "Text-to-speech")
                if is_spk
                else ("Speaker verification", "Replay detection", "Deepfake detection")
            )
            if rule == "expected" or (rule == "auto" and expected):
                if c["status"] in ("FAIL", "WARN"):
                    c.update(
                        status="NOTE",
                        recommendations=[
                            "Overlap allowed by selected policy. Confirm that this matches the study design."
                        ],
                    )
            if c["status"] == "PASS" and any(
                not getattr(i, "speaker" if is_spk else "text")
                for s in splits.values()
                for i in s.items
            ):
                c.update(
                    status="WARN",
                    summary="Incomplete metadata. No overlap found among supplied entries.",
                )
        if c["id"] == "duplicates" and limited:
            c["summary"] += " Near search incomplete due to frame budget."
            if c["status"] == "PASS":
                c["status"] = "WARN"
    invalid = [
        n
        for n, h in headers.items()
        if not any("error" not in x for x in h) or (heavy and not sampled[n][0])
    ]
    if invalid or not splits:
        results.append(
            _check(
                "coverage",
                "Audio coverage",
                "ERROR",
                "No usable audio in: " + (", ".join(invalid) or "input"),
            )
        )
        for c in results:
            if c["id"] == "sanity":
                c.update(
                    status="ERROR", summary="At least one split has no decodable files."
                )
            elif c["status"] == "PASS":
                c.update(
                    status="SKIP", summary="Incomplete split coverage. " + c["summary"]
                )
    elif heavy and any(sampled[n][0] < len(h) for n, h in headers.items()):
        for c in results:
            if (
                c["id"] in {"duplicates", "sanity", "vad_trim", "silence_shortcut"}
                and c["status"] == "PASS"
            ):
                c.update(status="NOTE", summary="Analyzed subset only. " + c["summary"])
        results.append(
            _check(
                "coverage",
                "Audio coverage",
                "WARN",
                "Partial analysis. See split counts for sampled or unreadable files.",
            )
        )
    overall = max(
        (c["status"] for c in results),
        key=lambda s: (ORDER[s], s == "PASS", s == "NOTE"),
        default="SKIP",
    )
    from .extras import visual_data

    sr_data = next((c["data"] for c in results if c["id"] == "sampling_rate"), {})
    return {
        "tool": "speechaudit",
        "version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall": overall,
        "dataset_sampling_rate": sr_data.get("dataset_rate"),
        "splits": {
            n: {
                "source": s.source,
                "kind": s.kind,
                "files": len(s.items),
                "analyzed": sampled.get(n, (None,))[0],
            }
            for n, s in splits.items()
        },
        "options": {k: v for k, v in vars(opts).items()},
        "checks": results,
        "files": files,
        **visual_data(records, results),
    }
