FROM debian:bookworm-slim@sha256:311f7a192fd9a92b165a86b32fa3aae9005b11849bfb1db2d4fd784559ee464f
WORKDIR /app
RUN useradd --create-home --uid 1000 solver && printf '0\n' > answer.txt && chown solver:solver answer.txt
