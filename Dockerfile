# Non-root container image for Web-deface-detect
# Installs pinned playwright and its exact matching Chromium browser binary.
# NOTE: Model weights (*.h5) and operator data are excluded via .dockerignore.
# Mount final_model.h5 read-only only if optional ML observation is required.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    WEB_DEFACE_DATA_DIR=/data

WORKDIR /app

COPY pyproject.toml requirements-core.txt ./
RUN pip install --no-cache-dir -r requirements-core.txt \
    && python -m playwright install --with-deps chromium \
    && chmod -R a+rX /ms-playwright

COPY src ./src
COPY checker.py config.example.yaml ./

# Create unprivileged runtime user and data directory
RUN groupadd -g 10001 monitor \
    && useradd -u 10001 -g monitor -m -s /usr/sbin/nologin monitor \
    && mkdir -p /data \
    && chown -R monitor:monitor /app /data

USER monitor

VOLUME ["/data"]

ENTRYPOINT ["python", "checker.py"]
CMD ["doctor"]
