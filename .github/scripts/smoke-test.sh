#!/usr/bin/env bash
# Start a freshly built image and check that it answers. Used by ci.yml and deploy.yml.
#   usage: smoke-test.sh <image>
set -euo pipefail
image="$1"

# No backend here: training fails and is retried later, but the service must still answer.
docker run -d --name smoke-app -p 8000:8000 "$image"

# Wait up to 60 seconds for the container to answer; print its log if it never does.
for _ in $(seq 30); do
  if curl -fsS http://localhost:8000/health 2>/dev/null | jq -e '.status == "ok"' >/dev/null; then
    echo "The image starts and answers."
    exit 0
  fi
  sleep 2
done
echo "::error::The image did not start correctly. Its log:"
docker logs smoke-app
exit 1
