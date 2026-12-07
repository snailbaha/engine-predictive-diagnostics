# syntax=docker/dockerfile:1
# Рабочий образ сервиса диагностики. В образ попадают только numpy, onnxruntime
# и веб-сервер: PyTorch нужен лишь на этапе обучения и сюда не входит.
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELS_DIR=/app/models \
    CLASSIFIER=student_int8.onnx \
    ORT_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .

# артефакты модели: только то, что нужно для вывода
COPY models/meta.json models/norm.json models/drift_reference.json ./models/
COPY models/student_int8.onnx models/student_fp32.onnx models/autoencoder_fp32.onnx ./models/

RUN useradd --uid 10001 --no-create-home appuser
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "engine_diag.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
