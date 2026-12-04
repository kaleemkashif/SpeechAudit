"""Loading dataset splits from a folder, a manifest (CSV/TSV/JSONL/JSON) or a Kaldi data dir."""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

AUDIO_EXTS = {
    ".wav",
    ".flac",
    ".ogg",
    ".opus",
    ".mp3",
    ".m4a",
    ".aiff",
    ".aif",
    ".w64",
    ".caf",
}
TEXT_SIDECARS = (".txt", ".lab", ".trn")

_ALIASES = {
    "path": (
        "path",
        "audio",
        "audio_filepath",
        "audio_path",
        "wav",
        "wav_path",
        "file",
        "filename",
        "file_name",
    ),
    "speaker": ("speaker", "speaker_id", "spk", "spk_id", "client_id"),
    "text": ("text", "transcript", "transcription", "sentence", "normalized_text"),
    "label": ("label", "class", "key", "target"),
}


@dataclass
class Item:
    path: str
    split: str
    utt_id: str
    speaker: Optional[str] = None
    text: Optional[str] = None
    label: Optional[str] = None
    meta: dict = field(default_factory=dict)


@dataclass
class SplitData:
    name: str
    source: str
    kind: str
    items: List[Item] = field(default_factory=list)
    missing_files: int = 0
    exceptions: list = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    docs_found: List[str] = field(default_factory=list)

    def has(self, attr: str) -> bool:
        return any(getattr(i, attr) for i in self.items)


def _speaker_from_path(
    rel: str, level: Optional[int], regex: Optional["re.Pattern"]
) -> Optional[str]:
    if regex is not None:
        m = regex.search(rel)
        if m:
            return m.group(1) if m.groups() else m.group(0)
        return None
    if level is not None:
        parts = rel.split("/")
        if -len(parts) <= level < len(parts):
            cand = parts[level]
            if os.path.splitext(cand)[1].lower() in AUDIO_EXTS:
                return None  # that level is the file name, not a folder: ignore instead of faking speakers
            return cand
    return None


def _find_docs(root: Path) -> List[str]:
    out = []
    try:
        for f in root.iterdir():
            n = f.name.lower()
            if f.is_file() and n.startswith(
                ("license", "licence", "copying", "readme")
            ):
                out.append(f.name)
    except OSError:
        pass
    return sorted(out)


def _load_dir(name, root: Path, level, regex, exts) -> SplitData:
    sd = SplitData(name, str(root), "directory", docs_found=_find_docs(root))
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for fn in sorted(filenames):
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in exts:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            text = None
            for sc in TEXT_SIDECARS:
                side = os.path.join(dirpath, stem + sc)
                if os.path.isfile(side):
                    try:
                        with open(side, encoding="utf-8", errors="replace") as fh:
                            text = fh.readline().strip() or None
                    except OSError:
                        pass
                    break
            sd.items.append(
                Item(full, name, stem, _speaker_from_path(rel, level, regex), text)
            )
    return sd


def _read_kv(path: Path) -> Dict[str, str]:
    d = {}
    if path.exists():
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(None, 1)
                if len(parts) == 2:
                    d[parts[0]] = parts[1].strip()
                elif len(parts) == 1:
                    d[parts[0]] = ""
    return d


def _load_kaldi(name, ddir: Path) -> SplitData:
    sd = SplitData(name, str(ddir), "kaldi", docs_found=_find_docs(ddir))
    utt2spk = _read_kv(ddir / "utt2spk")
    text = _read_kv(ddir / "text")
    skipped = 0
    with open(ddir / "wav.scp", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            utt, target = parts
            if "|" in target:
                sd.exceptions.append((utt, "Unsupported Kaldi command"))
                skipped += 1  # command pipe, cannot be read directly
                continue
            if not os.path.isabs(target):
                target = str(ddir / target)
            if not os.path.isfile(target):
                sd.exceptions.append((target, "Missing audio"))
                sd.missing_files += 1
                continue
            sd.items.append(Item(target, name, utt, utt2spk.get(utt), text.get(utt)))
    if skipped:
        sd.notes.append(
            f"{skipped} wav.scp entries use command pipes and were skipped."
        )
    return sd


def _pick(row: dict, key: str):
    for alias in _ALIASES[key]:
        if alias in row and row[alias] not in (None, ""):
            return str(row[alias])
    return None


def _load_manifest(name, mpath: Path, level, regex) -> SplitData:
    sd = SplitData(name, str(mpath), "manifest", docs_found=_find_docs(mpath.parent))
    suf = mpath.suffix.lower()
    rows: List[dict] = []
    if suf in (".csv", ".tsv"):
        with open(mpath, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.DictReader(fh, delimiter="\t" if suf == ".tsv" else ",")
            rows = [{(k or "").strip().lower(): v for k, v in r.items()} for r in rd]
    elif suf == ".jsonl":
        with open(mpath, encoding="utf-8") as fh:
            rows = [
                {k.lower(): v for k, v in json.loads(l).items()}
                for l in fh
                if l.strip()
            ]
    else:
        with open(mpath, encoding="utf-8") as fh:
            data = json.load(fh)
        rows = [{k.lower(): v for k, v in r.items()} for r in data]
    for r in rows:
        p = _pick(r, "path")
        if not p:
            sd.exceptions.append(("Manifest row", "Missing path"))
            continue
        cand = Path(p)
        if not cand.is_absolute():
            cand = mpath.parent / p
        if not cand.is_file():
            sd.exceptions.append((str(cand), "Missing audio"))
            sd.missing_files += 1
            continue
        spk = _pick(r, "speaker") or _speaker_from_path(
            os.path.relpath(cand, mpath.parent).replace(os.sep, "/"), level, regex
        )
        sd.items.append(
            Item(str(cand), name, cand.stem, spk, _pick(r, "text"), _pick(r, "label"))
        )
    return sd


_LABELS = {"bonafide", "spoof", "genuine", "fake"}


def _load_protocol(name, audio_dir: Path, proto: Path, level, regex) -> SplitData:
    """ASVspoof-style protocol: whitespace-separated lines such as
      LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval      (2021 LA/DF)
      LA_0079 LA_T_1138215 - - bonafide                           (2019 LA)
    speaker = column 1, utterance = column 2, label = the 'bonafide'/'spoof' token,
    plus optional meta: trim flag, attack id (A07 ...), codec (2021)."""
    sd = SplitData(
        name,
        f"{audio_dir}::{proto}",
        "asvspoof-protocol",
        docs_found=_find_docs(audio_dir),
    )
    index = {}
    for dirpath, _, files in os.walk(audio_dir, followlinks=False):
        for fn in files:
            stem, ext = os.path.splitext(fn)
            if ext.lower() in AUDIO_EXTS:
                if stem in index:
                    raise ValueError(f"Ambiguous protocol ID {stem} in {audio_dir}")
                index[stem] = os.path.join(dirpath, fn)
    seen = set()
    with open(proto, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            f = line.split()
            if not f or line.lstrip().startswith("#"):
                continue
            if len(f) < 3:
                sd.exceptions.append((line.strip(), "Malformed protocol row"))
                continue
            spk, utt = f[0], f[1]
            li = next(
                (
                    k
                    for k in range(len(f) - 1, -1, -1)
                    if f[k].lower().lstrip("01") in _LABELS
                ),
                None,
            )  # LAST match: 2021 bonafide lines repeat the word
            label = f[li].lower().lstrip("01") if li is not None else None
            meta = {}
            for t in f[2:]:
                if t in ("trim", "notrim"):
                    meta["trim"] = t
                elif re.fullmatch(r"A\d{1,2}", t):
                    meta["attack"] = t
            if li == 5:
                meta["codec"] = f[2]
            if utt in seen:
                sd.exceptions.append((utt, "Repeated protocol ID"))
                continue
            seen.add(utt)
            if not label:
                sd.exceptions.append((utt, "Unknown protocol label"))
            label = {"genuine": "bonafide", "fake": "spoof"}.get(label, label)
            path = index.get(utt)
            if path is None:
                sd.missing_files += 1
                sd.exceptions.append((utt, "Missing audio"))
                continue
            sd.items.append(Item(path, name, utt, spk, None, label, meta))
    sd.exceptions.extend((p, "Orphan audio") for k, p in index.items() if k not in seen)
    return sd


def load_split(
    name: str,
    spec: str,
    speaker_level: Optional[int] = None,
    speaker_regex: Optional[str] = None,
    exts=AUDIO_EXTS,
) -> SplitData:
    if "::" in spec:  # "AUDIO_DIR::PROTOCOL_FILE"
        a, pr = spec.split("::", 1)
        a, pr = Path(a).expanduser(), Path(pr).expanduser()
        if not a.is_dir() or not pr.is_file():
            raise FileNotFoundError(
                f"Split '{name}': expected AUDIO_DIR::PROTOCOL_FILE, got '{spec}'"
            )
        return _load_protocol(
            name, a, pr, speaker_level, speaker_regex and re.compile(speaker_regex)
        )
    p = Path(spec).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Split '{name}': path not found: {spec}")
    regex = re.compile(speaker_regex) if speaker_regex else None
    if p.is_dir():
        if (p / "wav.scp").exists():
            return _load_kaldi(name, p)
        sd = _load_dir(name, p, speaker_level, regex, exts)
        if speaker_level is not None and sd.items and not sd.has("speaker"):
            sd.notes.append(
                f"--speaker-level {speaker_level} did not hit a folder (levels count from the split root: "
                "0 = first sub-folder; -2 = folder containing the file). No speaker IDs were set."
            )
        return sd
    if p.name == "wav.scp":
        return _load_kaldi(name, p.parent)
    if p.suffix.lower() in (".csv", ".tsv", ".jsonl", ".json"):
        return _load_manifest(name, p, speaker_level, regex)
    raise ValueError(
        f"Split '{name}': unsupported input '{spec}'. Use a folder, a Kaldi data dir, "
        f"or a .csv/.tsv/.jsonl/.json manifest."
    )
