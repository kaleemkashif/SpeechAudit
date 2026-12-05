"""Build the independent static web edition and its synthetic example."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
from speechaudit.brief import brief
from speechaudit.demo import build_asvspoof_like
from speechaudit.audit import Options, run_audit


def build():
    with TemporaryDirectory() as d:
        build_asvspoof_like(d, n=12)
        r = run_audit(
            dict(
                train=f"{d}/train/flac::{d}/train_protocol.txt",
                eval=f"{d}/eval/flac::{d}/trial_metadata.txt",
            ),
            Options(workers=1, quiet=True),
        )
        r["synthetic"] = True
        r["options"]["profile"] = "Synthetic example · full Python edition"
        r["brief"] = brief(r)
        example = (
            json.dumps(r, default=str).replace(d, "example").replace("<", r"\u003c")
        )
    src = Path("speechaudit/index.html").read_text()
    head = (
        src[: src.index("<form")]
        .replace("Local workspace", "Browser edition")
        .replace(
            "Check audio quality, compare splits and find potential leakage before training. Your recordings stay on this computer.",
            "Check sampling rates, edge silence, clipping and byte-identical recordings. All processing stays in this tab.",
        )
        .replace("Explore synthetic demo", "Explore full engine demo")
    )
    head += """<style>.upload{min-width:0;padding:16px;border:1px dashed #83a6af;border-radius:12px}.upload small{display:block;margin:10px 0}.upload input{font-size:13px;padding:8px}.upload button{font-size:13px;padding:6px 12px}</style>
    <form id="form"><section class="card"><h2>Quick scan</h2><p>Select WAV or FLAC files, choose a folder or drop individual files into a split. Browser codec support varies. Maximum 64 MiB per recording, 8–96 kHz.</p><div class="grid" id="splits"></div><button style="margin-top:16px" type="button" id="add">＋ Add split</button></section>
    <div class="card actions"><label>Maximum edge silence (seconds)<input id="limit" required type="number" min="0" step=".01" value=".25"></label><button class="primary">Run quick scan →</button></div></form>
    <section class="card"><h2>Full research edition</h2><p>Use the local Python app for protocol checks, label conflicts, near duplicates, speaker and transcript comparisons, and optional Silero VAD. The demo shows an example from this edition.</p><a href="./SpeechAudit-local.zip" download>Download local app</a></section></div>"""
    head += (
        src[src.index('<section id="busy"') : src.index("<dialog")]
        + "</main><script>\n"
    )
    js = (
        src[src.index("const $=") : src.index("async function api")]
        + src[src.index("function err") : src.index("let extra=")]
    )
    js += "const example=" + example + ";\n" + Path("browser.js").read_text()
    ui = src[src.index("function table(") : src.index("api('/status').then")]
    ui = (
        ui.replace("f.sha_pcm?", "f.file&&f.sha_file?")
        .replace(
            "a.src='/audio/'+b.dataset.id",
            "if(previewUrl)URL.revokeObjectURL(previewUrl);a.src=previewUrl=URL.createObjectURL(all[+b.dataset.id].file)",
        )
        .replace(" · First 30 seconds", " · Browser playback")
    )
    ui = ui.replace(
        "Reports include local paths. Review them before sharing.",
        "Review filenames and metadata before sharing.",
    ).replace(
        "r.synthetic?'Synthetic demo'", "r.synthetic?'Synthetic demo · Python edition'"
    )
    Path("public").mkdir(exist_ok=True)
    Path("public/index.html").write_text(head + js + ui + "</script></html>")


if __name__ == "__main__":
    build()
