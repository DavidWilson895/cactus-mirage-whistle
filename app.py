"""Cactus API for Render — Mirage (vision) + Whistle (speech), one model at a time.

Endpoints
  GET  /health          loaded model + versions
  POST /describe        image -> Mirage JSON   (multipart: file, optional language/sections/fields/mask_format)
  POST /transcribe      audio -> Whistle JSON  (multipart: file, optional language/keywords/word_timestamps)
  POST /extract         image + schema -> Mirage form decision (multipart/json)
  POST /unload          free the loaded model

Memory contract
  only one model is resident at a time; switching unloads the previous one first.
  uploaded "case files" are written to a temp path and deleted in a finally block.
  weights stay on disk (baked into the image) so nothing is re-downloaded.
"""

import gc
import json
import os
import tempfile
from contextlib import contextmanager

import cactus
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

app = FastAPI(title="Cactus Mirage + Whistle", version="1.1.0")

# ---------------------------------------------------------------- model slot

_state = {"name": None, "model": None}


def _unload():
    _state["model"] = None
    _state["name"] = None
    gc.collect()


def _mirage():
    """Return the resident Mirage instance, loading it if needed."""
    if _state["name"] == "mirage" and _state["model"] is not None:
        return _state["model"]
    _unload()  # evict whatever else is loaded before allocating a new model
    _state["model"] = cactus.Mirage()
    _state["name"] = "mirage"
    return _state["model"]


# ------------------------------------------------------------- temp handling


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
            os.remove(path)  # case file cleaned up, always
        except OSError:
            pass


def _csv(value):
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts or None


# ------------------------------------------------------------------ endpoints


@app.get("/health")
def health():
    return {
        "ok": True,
        "loaded": _state["name"],
        "models": ["mirage", "whistle"],
        "cactus": getattr(cactus, "__version__", "unknown"),
    }


@app.post("/unload")
def unload():
    _unload()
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
    vision = _mirage()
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

    with _temp_upload(file, ".jpg") as path:
        result = vision.describe(path, **kwargs)
    return JSONResponse({"model": "mirage", "result": result})


@app.post("/extract")
async def extract(
    file: UploadFile = File(...),
    schema: str = Form(...),
    language: str = Form(""),
):
    """schema is a JSON object, e.g. {"sign":{"enum":["stop","yield"]}}"""
    try:
        parsed = json.loads(schema)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"schema is not valid JSON: {e}")

    vision = _mirage()
    kwargs = {"language": language.strip()} if language.strip() else {}
    with _temp_upload(file, ".jpg") as path:
        result = vision.extract(path, parsed, **kwargs)
    return JSONResponse({"model": "mirage", "result": result})


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    keywords: str = Form(""),
    word_timestamps: bool = Form(False),
):
    _unload()  # speech runs through the module API, keep RAM free for it
    kwargs = {"word_timestamps": word_timestamps}
    if language.strip():
        kwargs["language"] = language.strip()
    if _csv(keywords):
        kwargs["keywords"] = _csv(keywords)

    with _temp_upload(file, ".wav") as path:
        result = cactus.transcribe(path, **kwargs)
    return JSONResponse({"model": "whistle", "result": result})


@app.post("/run")
async def run(
    model: str = Form(...),
    file: UploadFile = File(None),
    prompt: str = Form(""),
    language: str = Form(""),
):
    """Single dispatch endpoint. model=describe|transcribe."""
    name = model.strip().lower()
    if name in {"mirage", "describe", "vision"}:
        if file is None:
            raise HTTPException(status_code=400, detail="describe needs an image file")
        return await describe(file=file, language=language, sections="", fields="", mask_format="", max_objects=0)
    if name in {"whistle", "transcribe", "audio"}:
        if file is None:
            raise HTTPException(status_code=400, detail="transcribe needs an audio file")
        return await transcribe(file=file, language=language, keywords="", word_timestamps=False)
    raise HTTPException(status_code=400, detail="model must be mirage/describe or whistle/transcribe")
