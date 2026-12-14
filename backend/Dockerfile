FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

COPY entrypoint.sh /entrypoint.sh

RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin appuser && \
    mkdir -p /data/jobs && \
    chown -R appuser:appuser /app /data/jobs && \
    chmod +x /entrypoint.sh

# Starts as root only to take ownership of the mounted job folder; the server
# itself runs as appuser (see entrypoint.sh).
EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
