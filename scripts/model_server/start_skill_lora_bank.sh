#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
VLA_ROOT="${VLA_ROOT:-${REPO_ROOT}/training/vla}"

export OPENPI_CONFIG="${OPENPI_CONFIG:-pi05_base_skill_lora_bank}"
export OPENPI_PYTHON="${OPENPI_PYTHON:-${VLA_ROOT}/.venv/bin/python}"
export OPENPI_MAX_BATCH_SIZE="${OPENPI_MAX_BATCH_SIZE:-1}"
export OPENPI_BATCH_WAIT_MS="${OPENPI_BATCH_WAIT_MS:-0}"

if [[ -z "${OPENPI_CHECKPOINT:-}" ]]; then
    echo "OPENPI_CHECKPOINT must point to a built LoRA bank with expert_manifest.json." >&2
    exit 2
fi
if [[ ! -x "${OPENPI_PYTHON}" ]]; then
    echo "OpenPI Python is not executable: ${OPENPI_PYTHON}" >&2
    exit 2
fi

exec bash "${REPO_ROOT}/scripts/model_server/start_external_model_servers.sh" \
    --services openpi "$@"
