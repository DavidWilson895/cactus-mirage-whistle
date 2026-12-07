FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CACTUS_CACHE=/opt/cactus-cache

WORKDIR /app

# ffmpeg: turns any uploaded audio into 16 kHz mono for Whistle.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      ffmpeg \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Bake Mirage (22 MB) + Whistle (17 MB) weights into the image once, at build.
RUN mkdir -p /opt/cactus-cache && python -c "import cactus; cactus.Mirage(); cactus.Whistle()" \
  && chmod -R a+rX /opt/cactus-cache

COPY app.py .

ENV PORT=10000
EXPOSE 10000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000} --timeout-keep-alive 75"]
