FROM python:3.12-slim-bookworm@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d AS newton_gpu
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY requirements.lock neutralize_docs.py /opt/
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r /opt/requirements.lock \
    && python -I /opt/neutralize_docs.py /usr/local/lib/python3.12/site-packages && rm /opt/neutralize_docs.py
RUN useradd --create-home --uid 1000 solver && mkdir -p /work/output && chown -R solver:solver /work \
    && mv /usr/local/lib/python3.12/site-packages/newton /work/newton \
    && find /work/newton -name __pycache__ -prune -exec rm -rf {} + && chown -R solver:solver /work/newton
ENV PYTHONPATH=/work
WORKDIR /work

COPY scenes.py /opt/s05/
COPY test.sh grade.py score.py audit.py /tests/
RUN chmod 700 /tests && chown -R root:root /work && chmod -R go-w /work
