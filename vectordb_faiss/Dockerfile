# Dockerfile for VectorDB FAISS
FROM python:3.11-slim

WORKDIR /app

# Скопировать requirements и установить
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Скопировать код
COPY . .

# Создать директорию для данных
RUN mkdir -p /data

EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]

