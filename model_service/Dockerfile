FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data

WORKDIR /app

COPY model_service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY model_service/app.py model_service/inference.py model_service/store.py ./
COPY model_service/model.onnx model_service/model_config.json ./

RUN mkdir -p /data/images

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
