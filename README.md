# Cactus on Render — Mirage + Whistle only

One free Render web service, no card. Mirage (image understanding) and Whistle (speech to text). One model resident at a time; uploaded files deleted after every call.

## Files

| File | What it is |
|---|---|
| `app.py` | FastAPI: `/describe`, `/transcribe`, `/extract`, `/health`, `/unload` |
| `Dockerfile` | Bakes Mirage + Whistle weights at build (no re-download on boot) |
| `render.yaml` | Blueprint: Docker, `plan: free`, health check `/health` |
| `requirements.txt` | deps |

## Deploy (new Render account, no card)

1. Put this folder in a GitHub repo (this folder as repo root is fine).
2. Render dashboard → **New +** → **Blueprint** → pick the repo (uses `render.yaml`).
   - Or **New +** → **Web Service** → Runtime **Docker** → Instance **Free** → Health check `/health`.
3. Deploy. Build pulls weights once (~1–3 min). Free service sleeps when idle.

## Endpoints

Health:
```bash
curl https://YOUR-SERVICE.onrender.com/health
```

Mirage — scene / objects / OCR / relations JSON:
```bash
curl -X POST https://YOUR-SERVICE.onrender.com/describe \
  -F "file=@photo.jpg"
```

Mirage — only what you need (fewer tokens, faster):
```bash
curl -X POST https://YOUR-SERVICE.onrender.com/describe \
  -F "file=@photo.jpg" \
  -F "sections=objects,text" \
  -F "fields=bbox,score" \
  -F "mask_format=polygons" \
  -F "language=de"
```

Mirage — force a decision from fixed labels:
```bash
curl -X POST https://YOUR-SERVICE.onrender.com/extract \
  -F "file=@photo.jpg" \
  -F 'schema={"damage":{"enum":["none","minor","major"]}}'
```

Whistle — transcript + language + timings:
```bash
curl -X POST https://YOUR-SERVICE.onrender.com/transcribe \
  -F "file=@clip.wav" \
  -F "word_timestamps=true"
```

Whistle wants **16 kHz mono WAV**. Convert first:
```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 clip.wav
```

Free RAM right away (optional):
```bash
curl -X POST https://YOUR-SERVICE.onrender.com/unload
```

## Why one model at a time

```
Mirage   ~22 MB weights · 512 px input · 107 ms on a phone CPU
Whistle  ~17 MB weights · 16 kHz mono · 11 ms to first token on an M4 Pro
Render free  512 MB RAM, shared CPU, sleeps when idle
```

Both fit alone with room for Python. Loading both is unnecessary — the API evicts the previous model on a switch, so RAM never stacks.

## Expected feel on free tier

| Task | Expect |
|---|---|
| Mirage, one image | ~1–4 s warm; first call after sleep pays cold start (20–60 s) |
| Whistle, 10–30 s clip | ~1–3 s warm |
| Cold start | container boot + model load; weights are local, not downloaded |

## Notes

- 2-bit quants mean Mirage OCR is Latin-script only.
- `cactus.transcribe` window-handles audio longer than 30 s.
- Weights live in `/opt/cactus-cache` inside the image; container restarts don't re-download.
- If a request needs more RAM later, drop `sections`/`fields`/`max_objects` to shrink Mirage output.
