#!/usr/bin/env bash
# Build e teste REAL do contêiner. Falha se o daemon estiver indisponível.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
image="${SENTIMENT_IMAGE:-sentiment-lab-br:ci}"
container="sentiment-lab-ci-$$"
mkdir -p outputs
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker CLI indisponível" >&2
  exit 1
fi
docker info >/dev/null
cleanup() {
  local status=$?
  if docker inspect "$container" >/dev/null 2>&1; then
    docker logs "$container" > outputs/docker-container.log 2>&1 || true
    docker rm -f "$container" >/dev/null 2>&1 || true
  fi
  exit "$status"
}
trap cleanup EXIT
docker build --pull --tag "$image" . 2>&1 | tee outputs/docker-build.log
# Porta de host dinâmica e ligada apenas ao loopback.
docker run --detach --name "$container" --init --publish 127.0.0.1::8000 "$image"
port="$(docker port "$container" 8000/tcp | awk -F: 'NR == 1 {print $NF}')"
test -n "$port"
test "$(docker exec "$container" id -u)" = 10001
python scripts/smoke_api.py --base-url "http://127.0.0.1:$port" --wait 90 | tee outputs/docker-smoke.log
# O healthcheck existe no Dockerfile e deve ficar healthy.
for _ in $(seq 1 30); do
  if [ "$(docker inspect --format '{{.State.Health.Status}}' "$container")" = healthy ]; then
    echo "PASS healthcheck Docker e execução sem root (UID 10001)" | tee -a outputs/docker-smoke.log
    exit 0
  fi
  sleep 2
done
echo "Healthcheck Docker não ficou healthy" >&2
exit 1
