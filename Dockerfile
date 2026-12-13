FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=1 \
    ORT_INTER_OP_NUM_THREADS=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODEL_DIR=/opt/model \
    CASES_PATH=/opt/test/cases.json

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libgomp1 libraqm0 fonts-noto-core fonts-dejavu-core tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/test
COPY requirements.txt fetch_artifacts.py run_benchmark.py cases.json ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python fetch_artifacts.py \
    && tesseract --list-langs | grep -qx ara \
    && tesseract --list-langs | grep -qx eng \
    && ffmpeg -version >/dev/null && ffprobe -version >/dev/null \
    && test -r /usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf \
    && test -r /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf

EXPOSE 10000
CMD ["python", "/opt/test/run_benchmark.py"]
