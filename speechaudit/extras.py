"""Per-record findings and supplementary descriptive statistics."""

from collections import Counter, defaultdict
from statistics import median
from .audit import _check, normalize_text


def enrich(splits, records, headers, o, limited, want):
    files, checks, rows, classes = [], [], [], []
    shapes = defaultdict(set)
    for rs in records.values():
        for r in rs:
            if r.get("samples_hash") and not r["all_zero"]:
                shapes[r["samples_hash"]].add((r["sr"], r["channels"]))
    for name, s in splits.items():
        rs = records[name]
        by_path = {r["path"]: r for r in rs}
        good = [r for r in rs if "error" not in r]

        def med(key):
            vals = [r[key] for r in good if r.get(key) is not None]
            return round(median(vals), 4) if vals else "—"

        rows.append(
            [
                name,
                len(good),
                med("dur"),
                med("rms_db"),
                med("rolloff_hz"),
                sum(r["dc"] > o.dc_limit for r in good),
                len({i.speaker for i in s.items if i.speaker}),
            ]
        )
        counts = Counter(i.label for i in s.items if i.label)
        for label, n in counts.most_common():
            sub = [r for r in good if r["label"] == label]
            classes.append(
                [
                    name,
                    label,
                    n,
                    round(100 * n / max(1, len(s.items)), 2),
                    round(median(r["dur"] for r in sub), 3) if sub else "—",
                ]
            )
        for i, h in zip(s.items, headers[name]):
            r = by_path.get(i.path, {})
            flags = []
            if "error" in h or "error" in r:
                flags.append("Unreadable")
            elif not r:
                flags.append("Not sampled")
            else:
                if r.get("silent"):
                    flags.append("No activity")
                if (
                    o.fingerprint
                    and "duplicates" in want
                    and not r.get("all_zero")
                    and r.get("fp") is None
                ):
                    flags.append("No fingerprint")
                if r["dur"] < o.min_dur:
                    flags.append("Short")
                if r["clip_frac"] > o.clip_limit:
                    flags.append("Clipping")
                if r["dc"] > o.dc_limit:
                    flags.append("DC offset")
                if max(r.get("lead") or 0, r.get("trail") or 0) > o.edge_max:
                    flags.append("Long edge")
                if len(shapes.get(r["samples_hash"], ())) > 1:
                    flags.append("Same samples, different format")
                if r.get("duplicate"):
                    flags.append(r["duplicate"].title() + " duplicate")
                if r.get("near"):
                    flags.append("Near match")
                if r.get("conflict"):
                    flags.append("Label conflict")
            files.append(
                dict(
                    split=name,
                    path=i.path,
                    speaker=i.speaker,
                    speaker_key=i.speaker,
                    text_key=normalize_text(i.text) if i.text else None,
                    label=i.label,
                    issues=", ".join(flags),
                    error=h.get("error") or r.get("error"),
                    **{
                        k: r.get(k, h.get(k))
                        for k in (
                            "sr",
                            "channels",
                            "dur",
                            "lead",
                            "trail",
                            "energy_lead",
                            "energy_trail",
                            "rms_db",
                            "peak",
                            "dc",
                            "rolloff_hz",
                            "clip_frac",
                            "sha_pcm",
                            "sha_file",
                            "matches",
                        )
                    },
                )
            )
        for path, issue in s.exceptions:
            files.append(dict(split=name, path=path, issues=issue))
    if "speakers" in want or "transcripts" in want:
        for attr in ("speaker", "text"):
            if attr + "s" not in want and not (
                attr == "text" and "transcripts" in want
            ):
                continue
            values = defaultdict(set)
            for s in splits.values():
                for item in s.items:
                    v = getattr(item, attr)
                    if v:
                        values[normalize_text(v) if attr == "text" else v].add(s.name)
            for row in files:
                if row.get(attr + "_key") and len(values[row[attr + "_key"]]) > 1:
                    row["issues"] += (", " if row["issues"] else "") + "Shared " + attr
    for row in files:
        row.pop("speaker_key", None)
        row.pop("text_key", None)
    if "sanity" in want:
        checks.append(
            _check(
                "signal",
                "Signal and speaker statistics",
                "WARN" if any(r[5] for r in rows) else "NOTE",
                "Medians over decoded audio. Spectral roll-off estimates the 99% energy point from sampled windows.",
                tables=[
                    dict(
                        title="Per split",
                        columns=[
                            "Split",
                            "Decoded",
                            "Duration (s)",
                            "RMS (dBFS)",
                            "Roll-off (Hz)",
                            "High DC",
                            "Speakers",
                        ],
                        rows=rows,
                    )
                ],
            )
        )
    if "metadata" in want:
        imbalanced = any(r[3] < o.class_min for r in classes)
        checks.append(
            _check(
                "classes",
                "Class balance",
                "WARN" if imbalanced else "NOTE" if classes else "SKIP",
                (
                    f"At least one class represents under {o.class_min:g}% of its split."
                    if imbalanced
                    else (
                        "Percentages use all listed files."
                        if classes
                        else "No labels available."
                    )
                ),
                tables=(
                    [
                        dict(
                            title="Label distribution",
                            columns=[
                                "Split",
                                "Label",
                                "Files",
                                "Share (%)",
                                "Median duration (s)",
                            ],
                            rows=classes,
                        )
                    ]
                    if classes
                    else []
                ),
            )
        )
    if "duplicates" in want:
        changed = sum(len(v) > 1 for v in shapes.values())
        conflicts = sum(bool(r.get("conflict")) for rs in records.values() for r in rs)
        if changed or conflicts:
            checks.append(
                _check(
                    "identity",
                    "Audio identity",
                    "FAIL" if conflicts else "WARN",
                    f"{changed} sample groups with different rate or channel layout. {conflicts} recordings with conflicting labels. See the file list.",
                )
            )
    if o.method == "combined" and "vad_trim" in want:
        from dataclasses import replace
        from .audit import check_trim

        e = check_trim(
            {
                k: [
                    dict(
                        r,
                        lead=r.get("energy_lead"),
                        trail=r.get("energy_trail"),
                        silent=r.get("energy_silent"),
                    )
                    for r in rs
                ]
                for k, rs in records.items()
            },
            replace(o, method="energy"),
        )
        e.update(id="energy_comparison", title="Energy comparison against Silero")
        checks.append(e)
    return files, checks


def visual_data(records, checks):
    import numpy as np

    charts, roc = {}, {}
    shortcut = next((c["data"] for c in checks if c["id"] == "silence_shortcut"), {})

    def histogram(name, rs, key, bins):
        values = [r[key] for r in rs if r.get(key) is not None]
        if not values:
            return
        counts = np.histogram(values, bins=bins + [float("inf")])[0]
        charts[name] = [
            [f"{v:g}–{bins[i+1]:g}" if i + 1 < len(bins) else f"≥{v:g}", int(n)]
            for i, (v, n) in enumerate(zip(bins, counts))
        ]

    for k, rs in records.items():
        good = [r for r in rs if "error" not in r]
        histogram(k + " · Duration (s)", good, "dur", [0, 0.2, 1, 3, 5, 10])
        histogram(
            k + " · Leading silence (s)", good, "lead", [0, 0.05, 0.1, 0.25, 0.5, 1]
        )
        histogram(
            k + " · Trailing silence (s)", good, "trail", [0, 0.05, 0.1, 0.25, 0.5, 1]
        )
        histogram(
            k + " · Clipped fraction", good, "clip_frac", [0, 0.00001, 0.001, 0.01, 0.1]
        )
        histogram(
            k + " · Spectral roll-off (Hz)",
            good,
            "rolloff_hz",
            [0, 1000, 2000, 3000, 4000, 8000],
        )
        histogram(k + " · Peak amplitude", good, "peak", [0, 0.1, 0.3, 0.6, 0.999])
        for key in ("label", "speaker"):
            charts[k + " · " + key + " counts (top 8)"] = Counter(
                r[key] for r in good if r.get(key)
            ).most_common(8)
        if k in shortcut:
            pos = shortcut[k]["positive_class"]
            pairs = sorted(
                (
                    (r["lead"] + r["trail"], r["label"] == pos)
                    for r in good
                    if r.get("label")
                    and r.get("lead") is not None
                    and not r.get("silent")
                ),
                reverse=True,
            )
            from itertools import groupby

            p = sum(b for _, b in pairs)
            n = len(pairs) - p
            tp = fp = 0
            points = [[0, 0]]
            for score, grp in groupby(pairs, key=lambda z: z[0]):
                for _, b in grp:
                    tp += int(b)
                    fp += int(not b)
                points.append([fp / n, tp / p])
            roc[k + " · " + pos + " (longer edges positive)"] = [
                points[i]
                for i in np.linspace(
                    0, len(points) - 1, min(250, len(points)), dtype=int
                )
            ]
    return dict(charts=charts, roc=roc)
