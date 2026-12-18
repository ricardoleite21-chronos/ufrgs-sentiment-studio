FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && groupadd --gid 10001 app \
    && useradd --create-home --uid 10001 --gid 10001 app
COPY pyproject.toml .
COPY src src
RUN python -m pip install --no-cache-dir --no-deps -e .
COPY artifacts artifacts
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=30s --retries=6 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/health\", timeout=2).read()"]
CMD ["python","-m","uvicorn","sentiment.api:create_app","--factory","--host","0.0.0.0","--port","8000"]
