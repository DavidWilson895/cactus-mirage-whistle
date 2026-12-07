"""Cactus API for Render — Mirage (vision) + Whistle (speech), one model at a time.

Endpoints
  GET  /                browser test bench
  GET  /health          instant, never touches a model
  POST /describe        image -> Mirage JSON
  POST /extract         image + JSON schema -> Mirage form decision
  POST /transcribe      audio -> Whistle JSON (any format, converted to 16 kHz mono)
  POST /unload          free the loaded model

Robustness
  - images are decoded with Pillow, EXIF-rotated, downscaled to 1280 px, sent as RGB
  - audio is converted with ffmpeg to 16 kHz mono WAV, so mp3/m4a/44.1 kHz all work
  - every failure returns JSON: {"error": "...", "detail": "..."} (never a bare 500 body)
  - one inference at a time; blocking work runs off the event loop
"""

import asyncio
import gc
import io
import json
import os
import subprocess
import tempfile
import traceback
from contextlib import contextmanager

import cactus
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageOps

app = FastAPI(title="Cactus Mirage + Whistle", version="1.4.0")

MAX_UPLOAD = 25 * 1024 * 1024      # 25 MB
MAX_IMAGE_SIDE = 1280              # Mirage works at 512 px internally; feed it sane pixels
_state = {"name": None, "model": None}
_lock = asyncio.Lock()
_unload_lock = asyncio.Lock()

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cactus test bench</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif; background:#0b1220; color:#e6edf7; }
  header { padding:22px 20px 6px; }
  h1 { margin:0 0 4px; font-size:20px; }
  header p { margin:0; color:#8fa3bf; font-size:13px; }
  main { display:grid; gap:16px; padding:18px 20px 40px; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); }
  section { background:#121c2e; border:1px solid #22314a; border-radius:12px; padding:16px; }
  h2 { margin:0 0 10px; font-size:15px; letter-spacing:.02em; }
  h2 span { color:#0da3cf; }
  input[type=file] { width:100%; margin:0 0 8px; font-size:13px; }
  input[type=text] { width:100%; box-sizing:border-box; margin:0 0 8px; padding:8px 10px; border-radius:8px;
                     border:1px solid #2a3b57; background:#0b1424; color:#e6edf7; font-size:13px; }
  button { padding:9px 14px; border:0; border-radius:8px; background:#0da3cf; color:#04121f;
           font-weight:600; font-size:13px; cursor:pointer; }
  button:disabled { opacity:.55; cursor:default; }
  pre { margin:12px 0 0; padding:10px; min-height:60px; max-height:420px; overflow:auto; white-space:pre-wrap;
        word-break:break-word; background:#0a121f; border:1px solid #1d2a41; border-radius:8px;
        font:12px/1.45 ui-monospace,Consolas,monospace; color:#b7c8e0; }
  pre.bad { border-color:#5a2530; color:#ffb3bd; }
  .hint { color:#7f93ad; font-size:12px; margin:0 0 10px; }
</style>
</head>
<body>
<header>
  <h1>Cactus test bench</h1>
  <p>Mirage (image) and Whistle (speech) on Render free. One call at a time; free CPU ≈ 2–4 min per request.</p>
</header>
<main>
  <section>
    <h2><span>Mirage</span> · image → JSON</h2>
    <p class="hint">Any common image (jpg, png, webp, heic). Auto-resized before inference.</p>
    <input type="file" id="image-file" accept="image/*">
    <button id="image-btn" onclick="send('image')">Describe image</button>
    <pre id="image-out">No result yet.</pre>
  </section>

  <section>
    <h2><span>Whistle</span> · audio → transcript</h2>
    <p class="hint">Any format — mp3, m4a, wav, ogg. Converted to 16 kHz mono on the server.</p>
    <input type="file" id="audio-file" accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac">
    <input type="text" id="audio-keywords" placeholder="Keywords (optional) — e.g. Britcall, Pemlix">
    <button id="audio-btn" onclick="send('audio')">Transcribe audio</button>
    <pre id="audio-out">No result yet.</pre>
  </section>
</main>
<script>
function human(bytes) {
  if (bytes > 1048576) return (bytes / 1048576).toFixed(1) + ' MB';
  return Math.round(bytes / 1024) + ' KB';
}
async function send(kind) {
  const fileEl = document.getElementById(kind + '-file');
  const out = document.getElementById(kind + '-out');
  const btn = document.getElementById(kind + '-btn');
  const file = fileEl.files[0];
  out.classList.remove('bad');
  if (!file) { out.textContent = 'Pick a file first.'; return; }
  if (file.size > 25 * 1048576) { out.classList.add('bad'); out.textContent = 'File is ' + human(file.size) + ' — limit is 25 MB.'; return; }

  const fd = new FormData();
  fd.append('file', file);
  if (kind === 'audio') {
    fd.append('word_timestamps', 'true');
    const kw = document.getElementById('audio-keywords').value.trim();
    if (kw) fd.append('keywords', kw);
  }

  btn.disabled = true;
  const t0 = Date.now();
  const tick = () => {
    out.textContent = 'Working… ' + Math.round((Date.now() - t0) / 1000) + 's  (' + human(file.size) + ')\\n\\nFree tier is slow; warm calls take 2–4 min. Leave the tab open.';
  };
  tick();
  const timer = setInterval(tick, 1000);

  try {
    const r = await fetch(kind === 'image' ? '/describe' : '/transcribe', { method: 'POST', body: fd });
    const txt = await r.text();
    let pretty = txt;
    try { pretty = JSON.stringify(JSON.parse(txt), null, 2); } catch (e) {}
    clearInterval(timer);
    out.classList.toggle('bad', !r.ok);
    out.textContent = r.status + ' · ' + ((Date.now() - t0) / 1000).toFixed(1) + 's' + (r.ok ? '' : ' (failed)') + '\\n\\n' + pretty;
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


# ---------------------------------------------------------------- model slot


def _unload_sync():
    _state["model"] = None
    _state["name"] = None
    gc.collect()


async def _unload():
    async with _unload_lock:
        await asyncio.to_thread(_unload_sync)


def _mirage_sync():
    if _state["name"] == "mirage" and _state["model"] is not None:
        return _state["model"]
    _unload_sync()
    _state["model"] = cactus.Mirage()
    _state["name"] = "mirage"
    return _state["model"]


async def _mirage():
    return await asyncio.to_thread(_mirage_sync)


# ------------------------------------------------------------- temp handling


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


@contextmanager
def _temp_upload(upload: UploadFile, fallback_suffix: str):
    data = upload.file.read()
    suffix = os.path.splitext(upload.filename or "")[1] or fallback_suffix
    fd, path = tempfile.mkstemp(suffix=suffix)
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


def _csv(value):
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or None


def _read_upload(upload: UploadFile) -> bytes:
    data = upload.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail=f"file is {len(data)//1024} KB, limit is 25 MB")
    return data


def _prepare_image_sync(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"could not read image ({type(e).__name__}). Send jpg, png or webp; iPhone HEIC must be exported first.",
        )
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    return img


def _to_wav16k_sync(src: str) -> str:
    dst = tempfile.mktemp(suffix=".wav")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", "16000", "-ac", "1", dst],
        capture_output=True, timeout=180,
    )
    if proc.returncode != 0 or not os.path.exists(dst) or os.path.getsize(dst) < 1000:
        msg = (proc.stderr or b"").decode("utf-8", "ignore").strip()[-400:]
        try:
            os.remove(dst)
        except OSError:
            pass
        raise HTTPException(status_code=400, detail=f"ffmpeg could not decode this audio: {msg or 'unknown error'}")
    return dst


# ------------------------------------------------------------------ endpoints


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/health")
def health():
    return {
        "ok": True,
        "loaded": _state["name"],
        "models": ["mirage", "whistle"],
        "cactus": getattr(cactus, "__version__", "unknown"),
    }


@app.post("/unload")
async def unload():
    await _unload()
    return {"ok": True, "loaded": None}


@app.post("/describe")
async def describe(
    file: UploadFile = File(...),
    language: str = Form(""),
    sections: str = Form(""),
    fields: str = Form(""),
    mask_format: str = Form(""),
    max_objects: int = Form(0),
):
    data = _read_upload(file)
    kwargs = {}
    if language.strip():
        kwargs["language"] = language.strip()
    if _csv(sections):
        kwargs["sections"] = _csv(sections)
    if _csv(fields):
        kwargs["fields"] = _csv(fields)
    if mask_format.strip():
        kwargs["mask_format"] = mask_format.strip()
    if max_objects > 0:
        kwargs["max_objects"] = max_objects

    async with _lock:
        try:
            img = await asyncio.to_thread(_prepare_image_sync, data)
            vision = await _mirage()
            result = await asyncio.to_thread(vision.describe, img, **kwargs)
        except HTTPException:
            raise
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return JSONResponse({"model": "mirage", "result": result, "image": {"w": img.size[0], "h": img.size[1]}})


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    schema: str = Form(...),
    language: str = Form(""),
):
    try:
        parsed = json.loads(schema)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"schema is not valid JSON: {e}")

    data = _read_upload(file)
    kwargs = {"language": language.strip()} if language.strip() else {}
    async with _lock:
        try:
            img = await asyncio.to_thread(_prepare_image_sync, data)
            vision = await _mirage()
            result = await asyncio.to_thread(vision.extract, img, parsed, **kwargs)
        except HTTPException:
            raise
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
    return JSONResponse({"model": "mirage", "result": result})


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    keywords: str = Form(""),
    word_timestamps: bool = Form(False),
):
    data = _read_upload(file)
    kwargs = {"word_timestamps": word_timestamps}
    if language.strip():
        kwargs["language"] = language.strip()
    if _csv(keywords):
        kwargs["keywords"] = _csv(keywords)

    async with _lock:
        await _unload()  # speech uses the module API; keep RAM flat
        with _temp_bytes(data) as src:
            dst = await asyncio.to_thread(_to_wav16k_sync, src)
            try:
                result = await asyncio.to_thread(cactus.transcribe, dst, **kwargs)
            except Exception as e:
                traceback.print_exc()
                raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
            finally:
                try:
                    os.remove(dst)
                except OSError:
                    pass
    return JSONResponse({"model": "whistle", "result": result})


@app.post("/run")
async def run(
    model: str = Form(...),
    file: UploadFile = File(None),
    prompt: str = Form(""),
    language: str = Form(""),
):
    name = model.strip().lower()
    if name in {"mirage", "describe", "vision"}:
        if file is None:
            raise HTTPException(status_code=400, detail="describe needs an image file")
        return await describe(
            file=file, language=language, sections="", fields="", mask_format="", max_objects=0
        )
    if name in {"whistle", "transcribe", "audio"}:
        if file is None:
            raise HTTPException(status_code=400, detail="transcribe needs an audio file")
        return await transcribe(
            file=file, language=language, keywords="", word_timestamps=False
        )
    raise HTTPException(status_code=400, detail="model must be mirage/describe or whistle/transcribe")


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": type(exc).__name__, "detail": str(exc)})
