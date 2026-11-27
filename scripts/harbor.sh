#!/usr/bin/env bash
set -euo pipefail

project_env="$HOME/.local/share/solver-rl-env"
docker_bin="$project_env/docker-29.10.1/bin"
harbor_bin="$project_env/harbor-0.27.0/bin"
export PATH="$harbor_bin:$docker_bin:$PATH"
export DOCKER_CONFIG="$project_env/docker-config"
export DOCKER_HOST="unix://${XDG_RUNTIME_DIR:?WSL user systemd session required}/solver-harbor.sock"
export HARBOR_TELEMETRY=0

if ! docker info >/dev/null 2>&1; then
    if ! systemctl --user is-active --quiet solver-harbor-docker.service; then
        systemd-run --user --unit=solver-harbor-docker --collect -p Delegate=yes \
            --setenv="PATH=$docker_bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
            --setenv="DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR=$XDG_RUNTIME_DIR/solver-harbor-rootlesskit" \
            "$docker_bin/dockerd-rootless.sh" --host="$DOCKER_HOST" \
            --data-root="$project_env/docker-data" --exec-root="$XDG_RUNTIME_DIR/solver-harbor-exec" \
            --pidfile="$XDG_RUNTIME_DIR/solver-harbor.pid" || systemctl --user is-active --quiet solver-harbor-docker.service
    fi
    for ((attempt=0; attempt<30; attempt++)); do
        if docker info >/dev/null 2>&1; then break; fi
        sleep 1
    done
    docker info >/dev/null
fi
exec "$harbor_bin/harbor" "$@"
