FROM python:3.11-slim
ARG EXTRAS=0
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /srv
RUN if [ "$EXTRAS" = "1" ]; then apt-get update && apt-get install -y --no-install-recommends tesseract-ocr espeak-ng ffmpeg && rm -rf /var/lib/apt/lists/*; fi
COPY requirements.txt requirements-optional.txt ./
RUN pip install -r requirements.txt && if [ "$EXTRAS" = "1" ]; then pip install celery redis pytesseract pillow faster-whisper pyttsx3; fi
COPY app ./app
COPY ui ./ui
COPY scripts ./scripts
RUN useradd -m app && mkdir -p /data /models && chown -R app /data /models
USER app
ENV DATA_DIR=/data
EXPOSE 8000 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
