"""Single-user desktop web application. Keep this service on loopback."""

import io, json, multiprocessing as mp, os, secrets, shutil, tempfile, threading, webbrowser
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, Response
from . import audit
from .report import write_all, brief

PORT = int(os.getenv("SPEECHAUDIT_PORT", "8765"))
BASE = f"http://127.0.0.1:{PORT}"
KEY = secrets.token_urlsafe(32)
job = None
tmp = None


def worker(folder, payload):
    root = Path(folder)

    def post(state, description, percent=0):
        path = root / "step.tmp"
        path.write_text(
            json.dumps(dict(state=state, description=description, percent=percent))
        )
        path.replace(root / "step.json")

    try:
        specs = payload.get("splits", {})
        if payload.get("demo"):
            from .demo import build_asvspoof_like

            build_asvspoof_like(str(root))
            specs = {
                "train": f"{root}/train/flac::{root}/train_protocol.txt",
                "eval": f"{root}/eval/flac::{root}/trial_metadata.txt",
            }
        if not specs:
            raise ValueError("Select a folder or manifest first.")
        opts = audit.Options(
            **dict(payload.get("options", {}), workers=1, quiet=True, embeddings=False)
        )
        audit.progress = lambda n, t: post(
            "running", f"Analyzing audio · {n:,} / {t:,}", int(90 * n / t)
        )
        post("running", "Reading metadata and headers")
        result = audit.run_audit(specs, opts)
        post("running", "Preparing downloads", 95)
        result["synthetic"] = bool(payload.get("demo"))
        result["options"]["synthetic_demo"] = result["synthetic"]
        write_all(result, root)
        result["brief"] = brief(result)
        rows = result.pop("files")
        (root / "summary.json").write_text(json.dumps(result, default=str))
        import sqlite3

        with sqlite3.connect(root / "files.db") as db:
            db.execute(
                "create table files (id integer primary key, path text, issues text, split text, info text)"
            )
            db.executemany(
                "insert into files values(?,?,?,?,?)",
                (
                    (i, r["path"], r["issues"], r["split"], json.dumps(r, default=str))
                    for i, r in enumerate(rows)
                ),
            )
        post("done", "Audit complete", 100)
    except Exception as e:
        post("error", f"{type(e).__name__} · {e}")


def clear():
    global job, tmp
    if job:
        if job.is_alive():
            job.terminate()
        job.join()
        job = None
    if tmp:
        tmp.cleanup()
        tmp = None


@asynccontextmanager
async def lifespan(app):
    yield
    clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def local(request: Request, call_next):
    h = request.headers
    if (
        h.get("host") != BASE.split("//")[1]
        or h.get("origin", BASE) != BASE
        or (
            request.url.path != "/"
            and h.get("x-audit") != KEY
            and h.get("cookie", "").find("audit=" + KEY) < 0
        )
    ):
        return Response(status_code=403)
    if request.method == "POST" and h.get("x-audit") != KEY:
        return Response(status_code=403)
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Frame-Options"] = "DENY"
    return resp


@app.get("/")
def index():
    resp = HTMLResponse(
        Path(__file__).with_name("index.html").read_text(encoding="utf-8").replace("__KEY__", KEY)
    )
    resp.set_cookie("audit", KEY, httponly=True, samesite="strict")
    return resp


@app.get("/browse")
def browse(path: str = ""):
    try:
        folder = Path(path or "~").expanduser().resolve()
        if not folder.is_dir():
            folder = folder.parent
        entries = sorted(
            (
                p
                for p in folder.iterdir()
                if not p.name.startswith(".")
                and (
                    p.is_dir()
                    or p.suffix.lower()
                    in {
                        ".txt",
                        ".trl",
                        ".trn",
                        ".csv",
                        ".tsv",
                        ".json",
                        ".jsonl",
                        ".scp",
                    }
                )
            ),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        return dict(
            folder=str(folder),
            parent=str(folder.parent),
            entries=[[p.name, str(p), p.is_dir()] for p in entries],
        )
    except OSError as e:
        raise HTTPException(400, str(e))


@app.post("/start")
async def start(payload: dict):
    global tmp, job
    if job and job.is_alive():
        raise HTTPException(409, "An audit is running.")
    clear()
    tmp = tempfile.TemporaryDirectory(prefix="speechaudit-")
    job = mp.get_context("spawn").Process(target=worker, args=(tmp.name, payload))
    job.start()
    return {"state": "running"}


@app.post("/cancel")
async def cancel():
    clear()
    return {"state": "cancelled"}


@app.get("/status")
def status():
    if not tmp:
        return dict(state="idle")
    p = Path(tmp.name) / "step.json"
    data = (
        json.loads(p.read_text())
        if p.exists()
        else dict(state="running", percent=0, description="Starting local engine")
    )
    if data["state"] == "running" and job.exitcode is not None:
        return dict(
            state="error",
            description="Worker stopped unexpectedly. Try a smaller sample.",
        )
    return data


def current():
    if not tmp or status()["state"] != "done":
        raise HTTPException(404, "Run an audit first.")
    return Path(tmp.name)


@app.get("/summary")
def summary():
    return FileResponse(current() / "summary.json")


@app.get("/download/{ext}")
def download(ext: str):
    if ext not in ("json", "csv", "html", "txt"):
        raise HTTPException(404)
    return FileResponse(current() / ("report." + ext), filename="SpeechAudit." + ext)


def database():
    import sqlite3

    return sqlite3.connect(current() / "files.db")


@app.get("/records")
def records(q: str = "", page: int = 0, issues: bool = False, split: str = ""):
    with database() as db:
        where = (
            " where (instr(lower(path),lower(?)) or instr(lower(issues),lower(?))) and (?='' or split=?)"
            + (" and issues!='' and issues!='Not sampled'" if issues else "")
        )
        args = (q, q, split, split)
        count = db.execute("select count(*) from files" + where, args).fetchone()[0]
        rows = db.execute(
            "select id,info from files" + where + " limit 20 offset ?",
            args + (max(page, 0) * 20,),
        )
        return dict(
            count=count, rows=[dict(json.loads(data), id=i) for i, data in rows]
        )


@app.get("/audio/{idx}")
def preview(idx: int):
    import soundfile as sf

    with database() as db:
        row = db.execute("select path,info from files where id=?", (idx,)).fetchone()
    if not row or not json.loads(row[1]).get("sha_pcm"):
        raise HTTPException(404)
    with sf.SoundFile(row[0]) as f:
        buf = io.BytesIO()
        sf.write(buf, f.read(f.samplerate * 30), f.samplerate, format="WAV")
        return Response(buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    import uvicorn

    print("Open " + BASE, flush=True)
    if not os.getenv("NO_BROWSER"):
        threading.Timer(1.3, lambda: webbrowser.open(BASE)).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
