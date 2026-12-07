"""Cactus Whistle API for Render — speech to text only.

Endpoints
  GET  /                browser test bench
  GET  /health          instant
  POST /transcribe      audio -> text + language + word timings
  POST /run             alias for /transcribe (n8n friendly)

Audio handling
  - any container/codec ffmpeg can read: mp3, m4a, wav, ogg, flac, webm
  - converted to 16 kHz mono WAV before inference (what Whistle expects)
  - 25 MB upload cap; temp files deleted in a finally block

Runtime
  - weights baked into the image (no download at boot, no cold-start fetch)
  - one transcription at a time, blocking work off the event loop, so /health
    always answers inside Render's 5 s health-check window
"""

import asyncio
import os
import subprocess
import tempfile
import time
import traceback
from collections import deque
from contextlib import contextmanager

import cactus
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI(title="Cactus Whistle", version="2.0.0")

MAX_UPLOAD = 25 * 1024 * 1024  # 25 MB
_lock = asyncio.Lock()

STARTED = time.time()
EVENTS = deque(maxlen=40)


def _log(msg: str):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    EVENTS.append(line)
    print(line, flush=True)

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whistle test bench</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font:15px/1.6 system-ui,Segoe UI,Roboto,sans-serif; background:#0b1220; color:#e6edf7; }
  header { padding:24px 20px 8px; max-width:840px; }
  h1 { margin:0 0 4px; font-size:20px; }
  header p { margin:0; color:#8fa3bf; font-size:13px; }
  main { max-width:840px; padding:14px 20px 60px; }
  section { background:#121c2e; border:1px solid #22314a; border-radius:12px; padding:18px; }
  input[type=file] { width:100%; margin:0 0 10px; font-size:13px; }
  input[type=text] { width:100%; box-sizing:border-box; margin:0 0 10px; padding:9px 11px; border-radius:8px;
                     border:1px solid #2a3b57; background:#0b1424; color:#e6edf7; font-size:13px; }
  button { padding:10px 16px; border:0; border-radius:8px; background:#0da3cf; color:#04121f;
           font-weight:600; font-size:14px; cursor:pointer; }
  button:disabled { opacity:.55; cursor:default; }
  pre { margin:14px 0 0; padding:12px; min-height:70px; max-height:440px; overflow:auto; white-space:pre-wrap;
        word-break:break-word; background:#0a121f; border:1px solid #1d2a41; border-radius:8px;
        font:12px/1.5 ui-monospace,Consolas,monospace; color:#b7c8e0; }
  pre.bad { border-color:#5a2530; color:#ffb3bd; }
  .hint { color:#7f93ad; font-size:12px; margin:0 0 12px; }
  .label { font-size:12px; color:#8fa3bf; margin:0 0 6px; letter-spacing:.04em; text-transform:uppercase; }
</style>
</head>
<body>
<header>
  <h1>Whistle test bench</h1>
  <p>Speech to text on Render free, one call at a time. Warm calls take ~2 min for a short clip.</p>
</header>
<main>
  <section>
    <p class="label">Audio file</p>
    <input type="file" id="file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac,.webm">
    <p class="label">Keywords (optional)</p>
    <input type="text" id="keywords" placeholder="Britcall, Pemlix, Pronest, Protalk">
    <button id="btn" onclick="send()">Transcribe</button>
    <pre id="out">No result yet.</pre>
  </section>
</main>
<script>
function human(b) { return b > 1048576 ? (b / 1048576).toFixed(1) + ' MB' : Math.round(b / 1024) + ' KB'; }
async function send() {
  const fileEl = document.getElementById('file');
  const out = document.getElementById('out');
  const btn = document.getElementById('btn');
  const file = fileEl.files[0];
  out.classList.remove('bad');
  if (!file) { out.textContent = 'Pick an audio file first.'; return; }
  if (file.size > 25 * 1048576) { out.classList.add('bad'); out.textContent = 'File is ' + human(file.size) + ' — limit is 25 MB.'; return; }

  const fd = new FormData();
  fd.append('file', file);
  fd.append('word_timestamps', 'true');
  const kw = document.getElementById('keywords').value.trim();
  if (kw) fd.append('keywords', kw);

  btn.disabled = true;
  const t0 = Date.now();
  const tick = () => { out.textContent = 'Working… ' + Math.round((Date.now() - t0) / 1000) + 's  (' + human(file.size) + ')\\n\\nFree CPU is slow. Leave this tab open.'; };
  tick();
  const timer = setInterval(tick, 1000);

  try {
    const r = await fetch('/transcribe', { method: 'POST', body: fd });
    const txt = await r.text();
    let j = null; try { j = JSON.parse(txt); } catch (e) {}
    clearInterval(timer);
    out.classList.toggle('bad', !r.ok);

    if (r.ok && j && j.result) {
      const res = j.result;
      const words = (res.words || []).map(w => w.word).join(' ');
      const lines = [
        (r.status + ' · ' + ((Date.now() - t0) / 1000).toFixed(1) + 's'),
        '',
        'TEXT',
        res.text || '(silence)',
        '',
        'LANGUAGE  ' + (res.language || '?'),
        'WORDS     ' + (res.words ? res.words.length : 0),
      ];
      if (words && words !== res.text) lines.push('', 'TIMED', words);
      out.textContent = lines.join('\\n') + '\\n\\n--- raw ---\\n' + JSON.stringify(res, null, 2).slice(0, 4000);
    } else {
      out.textContent = (r.status + ' · ' + ((Date.now() - t0) / 1000).toFixed(1) + 's') + '\\n\\n' + txt;
    }
  } catch (e) {
    clearInterval(timer);
    out.classList.add('bad');
    out.textContent = 'Request failed: ' + e.message + '\\n\\nIf it was a cold start, try once more.';
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>"""


@contextmanager
def _temp_bytes(data: bytes):
    fd, path = tempfile.mkstemp()
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except Exception:
        try:
            os.remove(path)
        except OSError:
            pass
        raise
    try:
        yield path
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _read_upload(upload: UploadFile) -> bytes:
    data = upload.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail=f"file is {len(data)//1024} KB, limit is 25 MB")
    return data


def _to_wav16k_sync(src: str) -> str:
    dst = tempfile.mktemp(suffix=".wav")
    _log(f"ffmpeg start in={os.path.getsize(src)}B")
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", src, "-ar", "16000", "-ac", "1", dst],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
        )
    except subprocess.TimeoutExpired:
        _log("ffmpeg TIMEOUT 60s")
        raise HTTPException(status_code=400, detail="ffmpeg timed out decoding this audio")
    _log(f"ffmpeg exit={proc.returncode} out={os.path.getsize(dst) if os.path.exists(dst) else 'none'}B")
    if proc.returncode != 0 or not os.path.exists(dst) or os.path.getsize(dst) < 1000:
        msg = (proc.stderr or b"").decode("utf-8", "ignore").strip()[-400:]
        try:
            os.remove(dst)
        except OSError:
            pass
        raise HTTPException(status_code=400, detail=f"ffmpeg could not decode this audio: {msg or 'unknown error'}")
    return dst


def _csv(value):
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or None


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/health")
def health():
    return {
        "ok": True,
        "engine": "whistle",
        "cactus": getattr(cactus, "__version__", "unknown"),
    }


@app.get("/debug")
def debug():
    try:
        tasks = len(asyncio.all_tasks(asyncio.get_running_loop()))
    except RuntimeError:
        tasks = None
    return {
        "pid": os.getpid(),
        "uptime_s": int(time.time() - STARTED),
        "lock": "busy" if _lock.locked() else "free",
        "tasks": tasks,
        "events": list(EVENTS),
    }


@app.post("/transcribe")
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form(""),
    keywords: str = Form(""),
    word_timestamps: str = Form("false"),
):
    data = _read_upload(file)
    q = request.query_params.get("word_timestamps", "")
    raw = f"{word_timestamps} {q}".strip().lower()
    want_times = any(v in raw.split() for v in {"1", "true", "yes", "on"})
    kwargs = {"word_timestamps": want_times}
    if language.strip():
        kwargs["language"] = language.strip()
    if _csv(keywords):
        kwargs["keywords"] = _csv(keywords)

    _log(f"transcribe in {len(data)}B lock={'busy' if _lock.locked() else 'free'}")
    async with _lock:
        _log("lock acquired")
        with _temp_bytes(data) as src:
            dst = await asyncio.to_thread(_to_wav16k_sync, src)
            try:
                _log("model start")
                result = await asyncio.to_thread(cactus.transcribe, dst, **kwargs)
                _log("model done")
            except Exception as e:
                traceback.print_exc()
                _log(f"model error {type(e).__name__}")
                raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
            finally:
                try:
                    os.remove(dst)
                except OSError:
                    pass

    return JSONResponse(
        {
            "model": "whistle",
            "result": result,
            "input": {"bytes": len(data), "filename": file.filename},
        }
    )


@app.post("/run")
async def run(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form(""),
    keywords: str = Form(""),
    word_timestamps: str = Form("false"),
):
    return await transcribe(
        request=request,
        file=file,
        language=language,
        keywords=keywords,
        word_timestamps=word_timestamps,
    )


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": type(exc).__name__, "detail": str(exc)})
