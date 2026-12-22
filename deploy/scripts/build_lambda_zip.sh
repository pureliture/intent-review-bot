#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output_dir="${1:-${repo_root}/deploy/terraform/dist}"
if ! command -v uv >/dev/null 2>&1; then
  printf 'Error: uv is required on the host to export locked build inputs.\n' >&2
  exit 1
fi
mkdir -p "${output_dir}"
reqs_dir="$(mktemp -d)"
trap 'rm -rf "${reqs_dir}"' EXIT
uv export --project "${repo_root}" --frozen --no-emit-project --only-group build \
  --format requirements-txt -o "${reqs_dir}/build-requirements.txt"
uv export --project "${repo_root}" --frozen --no-emit-project --only-group lambda-runtime \
  --format requirements-txt -o "${reqs_dir}/lambda-requirements.txt"
uv export --project "${repo_root}" --frozen --no-emit-project --no-default-groups \
  --group lambda-runtime --format requirements-txt -o "${reqs_dir}/worker-requirements.txt"

docker run --rm --platform linux/amd64 \
  --volume "${repo_root}:/src:ro" \
  --volume "${output_dir}:/out:rw" \
  --volume "${reqs_dir}:/reqs:ro" \
  --workdir /src \
  --entrypoint /bin/bash \
  public.ecr.aws/lambda/python:3.11@sha256:0140f355eecd3de698dac44b989644e37ac1eb0638859eb1183f77763f6b2157 \
  -euo pipefail -c '
    rm -rf /out/package /out/wheels /out/wheel /out/lambda.zip /out/review_bot.whl
    mkdir -p /out/package /out/wheel
    install -m 0644 /reqs/worker-requirements.txt /out/wheel/worker-requirements.txt
    python -m venv /tmp/build-venv
    /tmp/build-venv/bin/pip install --no-cache-dir --require-hashes --no-deps \
      --only-binary :all: -r /reqs/build-requirements.txt
    /tmp/build-venv/bin/pip wheel --no-deps --no-build-isolation --wheel-dir /out/wheel /src
    wheel="$(find /out/wheel -maxdepth 1 -type f -name "*.whl" -print -quit)"
    test -n "${wheel}"
    python -m pip install --no-cache-dir --no-deps --target /out/package "${wheel}"
    python -m pip install --no-cache-dir --require-hashes --no-deps --only-binary :all: \
      --target /out/package -r /reqs/lambda-requirements.txt
    cd /out
    PYTHONPATH=/out/package python -c "import review_bot.runtime.aws_lambda; print(\"aws_lambda import OK\")"
    python -c "import zipfile; from pathlib import Path; root=Path(\"/out/package\"); archive=zipfile.ZipFile(\"/out/lambda.zip\", \"w\", zipfile.ZIP_DEFLATED); [archive.write(path, path.relative_to(root).as_posix()) for path in sorted(root.rglob(\"*\")) if path.is_file() and \"__pycache__\" not in path.parts and path.suffix != \".pyc\"]; archive.close()"
  '

printf 'Lambda ZIP: %s\n' "${output_dir}/lambda.zip"
printf 'Application wheel directory: %s\n' "${output_dir}/wheel/"
