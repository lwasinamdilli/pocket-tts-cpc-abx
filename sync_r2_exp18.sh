#!/bin/bash
# Periodic Cloudflare R2 backup for Exp 18 checkpoints, logs, and code.
# Uses credentials stored outside git in /root/.config/rclone/rclone.conf.
set -uo pipefail

BUCKET_PREFIX="${R2_DEST:-r2:tts-v3-model-artifacts/AWA-CODEC}"
EXP18_DIR="/dev/shm/abx_runs/exp18_scale_25hz_cpc"
EXP19_DIR="/dev/shm/abx_runs/exp19_universal"
INTERVAL="${SYNC_INTERVAL_SEC:-300}"

sync_once() {
    local ts
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    if [ -d "$EXP18_DIR" ]; then
        rclone copy "$EXP18_DIR" "$BUCKET_PREFIX/exp18_scale_25hz_cpc" \
            --exclude "wandb/**" \
            --exclude "**/*.tmp" \
            --no-update-modtime \
            --transfers 4 \
            --checkers 8 \
            --retries 3 \
            --log-level NOTICE
        echo "[$ts] Synced exp18_scale_25hz_cpc -> $BUCKET_PREFIX/exp18_scale_25hz_cpc (exit=$?)"
    fi
    if [ -d "$EXP19_DIR" ]; then
        rclone copy "$EXP19_DIR" "$BUCKET_PREFIX/exp19_universal" \
            --exclude "wandb/**" \
            --exclude "**/*.tmp" \
            --no-update-modtime \
            --transfers 4 \
            --checkers 8 \
            --retries 3 \
            --log-level NOTICE
        echo "[$ts] Synced exp19_universal -> $BUCKET_PREFIX/exp19_universal (exit=$?)"
    fi
    if [ -d "/root/abx" ]; then
        rclone copy "/root/abx" "$BUCKET_PREFIX/code" \
            --exclude ".git/**" \
            --exclude "**/__pycache__/**" \
            --exclude "*.pyc" \
            --no-update-modtime \
            --transfers 4 \
            --retries 3 \
            --log-level NOTICE
    fi
}

if [ "${1:-}" = "--once" ]; then
    sync_once
    exit 0
fi

echo "[r2-sync] Starting periodic R2 backup loop every ${INTERVAL}s -> ${BUCKET_PREFIX}"
while true; do
    sync_once
    sleep "$INTERVAL"
done
