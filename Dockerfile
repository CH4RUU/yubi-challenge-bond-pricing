# Reproducible build: pinned interpreter + pinned wheels (requirements.txt), no network use at run time.
FROM python:3.12.6-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY pytest.ini ./
# default: end-to-end run on the sample evaluation data (≈40 s); `docker run yubi-bond pytest` runs the test-suite
CMD ["python", "-m", "bondengine", "run"]
