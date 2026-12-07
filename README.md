# Whistle on Render — speech to text, free tier, no card

One Render web service running Cactus Whistle (16.9 MB ASR model). Any common audio format in, transcript + word timings out.

## Files

| File | What it is |
|---|---|
| `app.py` | FastAPI: `/` test bench, `/health`, `/transcribe`, `/run` |
| `Dockerfile` | bakes Whistle weights + ffmpeg into the image |
| `render.yaml` | Blueprint: Docker, `plan: free`, health check `/health` |

## Deploy

1. Repo: `github.com/DavidWilson895/cactus-mirage-whistle` (name kept from the first build; only Whistle is deployed now).
2. Render → **New +** → **Blueprint** → pick the repo.
   Manual path: **New + → Web Service → Docker → Free instance → Health check `/health`**.
3. Build ~2 min. Free service sleeps when idle.

## Endpoints

```bash
GET  /health          {"ok":true,"engine":"whistle","cactus":"4.3.1"}

POST /transcribe      multipart: file, [keywords], [language], [word_timestamps]
POST /run             same as /transcribe (n8n friendly)
```

Example:

```bash
curl -X POST https://cactus-mirage-whistle.onrender.com/transcribe \
  -F "file=@call.mp3" \
  -F "keywords=Britcall,Pemlix,Pronest,Protalk" \
  -F "word_timestamps=true"
```

Response:

```json
{"model":"whistle","result":{"text":"…","language":"en","words":[{"word":"Hi","start":0.1,"end":0.3,"probability":0.99}]},"input":{"bytes":129819,"filename":"call.mp3"}}
```

## What it handles

```
Formats    mp3, m4a, wav, ogg, flac, webm — anything ffmpeg reads
Conversion 16 kHz mono WAV on the server (what Whistle expects)
Limit      25 MB per upload
Cleanup    temp files removed after every call
Languages  English, German, French, Spanish, Italian, Dutch, Polish (auto-detected)
Keywords   biases decoding toward brand names: "Britcall" instead of "Brett Call"
Silence    returns an empty transcript, not an error
```

## Speed on Render free (0.1 vCPU)

```
7 s clip    ~130 s wall
30 s clip   ~5–6 min
cold start  20–60 s (service sleeps when idle)
```

Batch-capable, not interactive. Same container on your PC runs it in a couple of seconds.

## Notes

- Weights are baked at build into `/opt/cactus-cache`, so restarts never re-download.
- One transcription at a time (`asyncio.Lock`), so 512 MB never holds two decodes.
- Blocking ffmpeg/cactus work runs in worker threads; `/health` answers instantly and Render's 5 s health check cannot kill a running job.
- Errors come back as JSON `{"detail": "…"}` with 400 (bad audio) or 500 (engine bug).

## If you later want Mirage back

Mirage (vision) was removed on request. The earlier version lives in git history:

```bash
git log --oneline            # find the commit before "Whistle only"
git show <sha>:app.py        # recover the vision endpoints
```
