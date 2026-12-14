FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt && useradd --uid 10001 --create-home appuser
COPY app app
COPY models models
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=4).read()"]
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--limit-concurrency","16","--timeout-keep-alive","5","--no-access-log"]
