# Alpha Factory runtime image.
# Build:  docker build -t alpha-factory .
# Test:   docker run --rm alpha-factory pytest --ignore=tests/test_public_files.py
# Run:    docker run --rm --env-file .env \
#           -v ~/.alpha_factory:/root/.alpha_factory \
#           alpha-factory alpha-factory --help
# Private platform files and the run database stay on the host volume, never in the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Pinned dependencies first, so code edits reuse this layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE factory.yaml ./
COPY src ./src
COPY tests ./tests
RUN pip install -e . --no-deps

CMD ["alpha-factory", "--help"]
