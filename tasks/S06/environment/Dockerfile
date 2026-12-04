FROM python:3.12-slim-bookworm@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY requirements.lock /opt/requirements.lock
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r /opt/requirements.lock
RUN useradd --create-home --uid 1000 solver && mkdir -p /work/solver /work/output /submission \
    && chown -R solver:solver /work /submission
WORKDIR /work

COPY scaffold/ /opt/s06/
COPY collect.py /opt/s06/collect.py
COPY --chown=solver:solver solver/solver.py /work/solver/solver.py
RUN chmod -R a+rX /opt/s06
