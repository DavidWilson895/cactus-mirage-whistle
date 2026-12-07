"""Cactus API for Render — Mirage (vision) + Whistle (speech), one model at a time.

Endpoints
  GET  /health          instant, never touches a model (safe for Render health checks)
  POST /describe        image -> Mirage JSON
  POST /extract         image + JSON schema -> Mirage form decision
  POST /transcribe      audio -> Whistle JSON
  POST /unload          free the loaded model

Memory / CPU contract
  - only one model is resident; switching unloads the previous one first
  - one inference runs at a time (semaphore) so 512 MB never stacks requests
  - blocking cactus calls run in a worker thread, so /health stays fast and
    Render's 5 s health check cannot kill the instance mid-inference
  - uploaded "case files" are deleted in a finally block; weights stay on disk
"""

import asyncio
import gc
import json
import os
import tempfile
from contextlib import contextmanager

import cactus
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

app = FastAPI(title="Cactus Mirage + Whistle", version="1.2.0")

_state = {"name": None, "model": None}
_lock = asyncio.Lock()
_unload_lock = asyncio.Lock()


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


@app.get("/health")
def health():
    # Deliberately sync, trivial, no model access: must answer in milliseconds
    # even while a inference thread is busy on a 0.1 vCPU free instance.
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
        vision = await _mirage()
        with _temp_upload(file, ".jpg") as path:
            result = await asyncio.to_thread(vision.describe, path, **kwargs)
    return JSONResponse({"model": "mirage", "result": result})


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

    kwargs = {"language": language.strip()} if language.strip() else {}
    async with _lock:
        vision = await _mirage()
        with _temp_upload(file, ".jpg") as path:
            result = await asyncio.to_thread(vision.extract, path, parsed, **kwargs)
    return JSONResponse({"model": "mirage", "result": result})


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    keywords: str = Form(""),
    word_timestamps: bool = Form(False),
):
    kwargs = {"word_timestamps": word_timestamps}
    if language.strip():
        kwargs["language"] = language.strip()
    if _csv(keywords):
        kwargs["keywords"] = _csv(keywords)

    async with _lock:
        await _unload()  # speech uses the module API; keep RAM flat
        with _temp_upload(file, ".wav") as path:
            result = await asyncio.to_thread(cactus.transcribe, path, **kwargs)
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
