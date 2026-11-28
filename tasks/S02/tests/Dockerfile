FROM python:3.12-slim-bookworm@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock /opt/requirements.lock
RUN python -m pip install --only-binary=:all: --no-cache-dir -r /opt/requirements.lock
RUN useradd -m -u 1000 solver
COPY test.sh grade.py score.py contact_quality.py public.sha256 /tests/
RUN chmod 700 /tests
