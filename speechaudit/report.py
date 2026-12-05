"""Render the report dict as terminal text, JSON and a self-contained HTML page."""

from __future__ import annotations

from .brief import brief
import html
import json
import os
import sys

COLORS = {
    "ERROR": "\033[31m",
    "PASS": "\033[32m",
    "WARN": "\033[33m",
    "FAIL": "\033[31m",
    "NOTE": "\033[36m",
    "SKIP": "\033[90m",
}
RESET = "\033[0m"


def _fmt_table(t) -> str:
    cols, rows = t["columns"], t["rows"]
    widths = [
        max(len(str(c)), *(len(str(r[i])) for r in rows)) if rows else len(str(c))
        for i, c in enumerate(cols)
    ]
    line = "  ".join(str(c).ljust(w) for c, w in zip(cols, widths))
    out = ["    " + line, "    " + "  ".join("-" * w for w in widths)]
    out += [
        "    " + "  ".join(str(v).ljust(w) for v, w in zip(r, widths)) for r in rows
    ]
    return "\n".join(out)


def render_text(rep: dict, color: bool = None) -> str:
    color = sys.stdout.isatty() if color is None else color
    tag = lambda s: (COLORS[s] + f"[{s}]" + RESET) if color else f"[{s}]"
    out = [
        "=" * 78,
        f" SpeechAudit {rep['version']}  -  dataset integrity report",
        "=" * 78,
        f" Overall verdict : {tag(rep['overall'])}",
    ]
    if any(c["id"] == "sampling_rate" for c in rep["checks"]):
        out.append(
            f" Dataset sampling rate : {str(rep['dataset_sampling_rate']) + ' Hz' if rep['dataset_sampling_rate'] else 'mixed or unavailable'}"
        )
    out += [
        " Splits          : "
        + ", ".join(
            f"{n} ({v['files']} files"
            + (
                f", {v['analyzed']} analyzed"
                if v["analyzed"] is not None and v["analyzed"] < v["files"]
                else ""
            )
            + ")"
            for n, v in rep["splits"].items()
        ),
        "",
    ]
    for c in rep["checks"]:
        out.append(f"{tag(c['status'])} {c['title']}")
        out.append(f"    {c['summary']}")
        for t in c["tables"]:
            out += ["", "    " + t["title"], _fmt_table(t)]
        if c["lines"]:
            out.append("")
            out += ["    - " + l for l in c["lines"]]
        for r in c["recommendations"]:
            out.append(f"    => {r}")
        out.append("")
    out.append(
        "Note: results for a sampled run cover only the analyzed files."
        if any(
            v["analyzed"] is not None and v["analyzed"] < v["files"]
            for v in rep["splits"].values()
        )
        else ""
    )
    return "\n".join(out).rstrip() + "\n"


_CSS = """
:root{--bg:#fff;--fg:#1c1c1e;--mut:#6b6b70;--card:#f6f6f8;--bd:#dcdce0;--pass:#1a7f37;--warn:#9a6700;--fail:#cf222e;--note:#0969da;--skip:#6e7781}
@media (prefers-color-scheme:dark){:root{--bg:#151517;--fg:#ececf0;--mut:#9a9aa2;--card:#1e1e22;--bd:#34343a;--pass:#3fb950;--warn:#d29922;--fail:#f85149;--note:#58a6ff;--skip:#8b949e}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem;margin:0}.sub{color:var(--mut);margin:.25rem 0 1.5rem}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:1rem 1.2rem;margin:1rem 0}
.badge{display:inline-block;padding:.05rem .55rem;border-radius:999px;font-weight:600;font-size:.8rem;color:#fff;margin-right:.5rem}
.ERROR{background:#ac1239}.PASS{background:var(--pass)}.WARN{background:var(--warn)}.FAIL{background:var(--fail)}.NOTE{background:var(--note)}.SKIP{background:var(--skip)}
h2{font-size:1.05rem;margin:0 0 .4rem}.wrap{overflow-x:auto}table{border-collapse:collapse;margin:.6rem 0;font-size:.88rem;min-width:60%}
th,td{border-bottom:1px solid var(--bd);padding:.3rem .7rem;text-align:left;white-space:nowrap}th{color:var(--mut);font-weight:600}
.rec{color:var(--warn)}.t{color:var(--mut);font-size:.85rem;margin-top:.6rem}ul{margin:.4rem 0;padding-left:1.2rem}code{font-size:.82rem}
body{overflow-wrap:anywhere}td,th{white-space:normal}table{width:100%}
@media(max-width:760px){table,tbody,tr,td{display:block}tr:first-child{display:none}tr{margin-bottom:16px}td{display:grid;grid-template-columns:44% minmax(0,1fr);gap:8px;padding:7px 0}td:before{content:attr(data-name);font-weight:600;color:var(--mut)}}
@media print{body{margin:0;font-size:10pt}.wrap{overflow:visible}.badge{color:inherit;border:1px solid}.card{break-inside:avoid}table{font-size:8pt}}
"""


_CSS += '.brief{background:white;color:#173348;padding:26px;border:1px solid #d7e3e6;border-radius:14px;margin:14px 0 20px;overflow-wrap:anywhere}\n.brief h1{font-size:28px;margin:8px 0 4px;letter-spacing:-.6px}.brief h2{font-size:17px;margin:18px 0 8px}\n.brief p,.brief small{color:#415b6b;margin:3px 0}.brief small{font-size:12px}.brief>small:first-child{color:#006f61;font-weight:700;letter-spacing:.4px}\n.finding{padding:11px 0 7px;border-top:1px solid #dce7eb;margin-top:9px;break-inside:avoid}.finding strong{color:#15394b}\n.brief table{width:100%;margin:6px 0;border-collapse:collapse}.brief td,.brief th{font-size:13px;text-align:right;padding:8px 5px;color:#173348;border-bottom:1px solid #dce7eb;white-space:normal}.brief th{background:#edf6f5}.brief td:first-child,.brief th:first-child{text-align:left}\n@media screen and (max-width:760px){.brief{padding:15px}.brief h1{font-size:23px}.brief tr:first-child{display:none}.brief td{grid-template-columns:52% 1fr}.brief td:before{text-align:left}.brief td:first-child{font-weight:bold;text-align:right}}\n@media print{@page{margin:14mm}body{background:white!important;margin:0;padding:0}#results>*:not(.brief),body>details,header,button,select{display:none!important}main{padding:0!important;width:100%!important}.brief{padding:0;margin:0;border:0;font:10.5pt/1.36 system-ui}.brief h1{font-size:21pt}.brief table{display:table;break-inside:avoid}.brief tbody{display:table-row-group}.brief tr,.brief tr:first-child{display:table-row}.brief td,.brief th{display:table-cell;font-size:9pt;padding:5px 3px}.brief td:before{display:none}.brief small{font-size:9pt}.finding{padding:8px 0 3px;margin-top:7px}}\n'

def render_html(rep: dict) -> str:
    e = html.escape
    head = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>SpeechAudit report</title><style>{_CSS}</style></head><body>"
    )
    parts = [
        head,brief(rep),"<details><summary>Full checks, sources and settings</summary>",
        "<div class='card'><h2>Splits</h2><div class='wrap'><table><tr><th>split</th><th>source</th>"
        "<th>type</th><th>files</th><th>analyzed</th></tr>",
    ]
    for n, v in rep["splits"].items():
        parts.append(
            f"<tr><td>{e(n)}</td><td><code>{e(v['source'])}</code></td><td>{e(v['kind'])}</td><td>{v['files']}</td><td>{v['analyzed'] if v['analyzed'] is not None else '-'}</td></tr>"
        )
    parts.append("</table></div></div>")
    for c in rep["checks"]:
        parts.append(
            f"<div class='card'><h2><span class='badge {c['status']}'>{c['status']}</span>{e(c['title'])}</h2><div>{e(c['summary'])}</div>"
        )
        for t in c["tables"]:
            parts.append(
                f"<div class='t'>{e(t['title'])}</div><div class='wrap'><table><tr>"
                + "".join(f"<th>{e(str(x))}</th>" for x in t["columns"])
                + "</tr>"
            )
            for r in t["rows"]:
                parts.append(
                    "<tr>" + "".join(f"<td>{e(str(x))}</td>" for x in r) + "</tr>"
                )
            parts.append("</table></div>")
        if c["lines"]:
            parts.append(
                "<ul>" + "".join(f"<li>{e(l)}</li>" for l in c["lines"]) + "</ul>"
            )
        for r in c["recommendations"]:
            parts.append(f"<div class='rec'>&rarr; {e(r)}</div>")
        parts.append("</div>")
    parts.append(
        "<div class=card><h2>Audit settings</h2>"
        + e(json.dumps(rep["options"], ensure_ascii=False))
        + "</div></details></body></html>"
    )
    import re

    def mobile(m):
        labels = re.findall(r"<th>(.*?)</th>", m[0], re.S)
        from itertools import cycle

        names = cycle(labels)
        return re.sub(r"<td>", lambda _: f'<td data-name="{next(names)}">', m[0])

    return re.sub(r"<table>.*?</table>", mobile, "".join(parts), flags=re.S)


def write_all(rep: dict, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    paths = {
        "json": os.path.join(outdir, "report.json"),
        "html": os.path.join(outdir, "report.html"),
        "txt": os.path.join(outdir, "report.txt"),
    }
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, default=str)
    with open(paths["html"], "w", encoding="utf-8") as fh:
        fh.write(render_html(rep))
    with open(paths["txt"], "w", encoding="utf-8") as fh:
        fh.write(render_text(rep, color=False))
    import csv

    paths["csv"] = os.path.join(outdir, "report.csv")
    with open(paths["csv"], "w", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(k for r in rep["files"] for k in r)) or [
            "split",
            "path",
            "issues",
        ]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for row in rep["files"]:
            writer.writerow(
                {
                    k: (
                        "'" + v
                        if isinstance(v, str)
                        and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v
                    )
                    for k, v in row.items()
                }
            )
    return paths
