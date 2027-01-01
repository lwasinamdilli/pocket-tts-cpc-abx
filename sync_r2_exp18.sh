#!/bin/bash
# Periodic Cloudflare R2 backup for Exp 18 checkpoints, logs, and code.
# Uses credentials stored outside git in /root/.config/rclone/rclone.conf.
set -uo pipefail

BUCKET_PREFIX="${R2_DEST:-r2:tts-v3-model-artifacts/AWA-CODEC}"
EXP18_DIR="/dev/shm/abx_runs/exp18_scale_25hz_cpc"
EXP19_DIR="/dev/shm/abx_runs/exp19_universal"
EXP20_DIR="/dev/shm/abx_runs/exp20_universal_64d"
EXP21_DIR="/dev/shm/abx_runs/exp21_combo_64d"
EXP22_DIR="/dev/shm/abx_runs/exp22_scale_universal_64d"
INTERVAL="${SYNC_INTERVAL_SEC:-300}"

sync_once() {
    local ts
    ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
    for pair in \
        "$EXP18_DIR:exp18_scale_25hz_cpc" \
        "$EXP19_DIR:exp19_universal" \
        "$EXP20_DIR:exp20_universal_64d" \
        "$EXP21_DIR:exp21_combo_64d" \
        "$EXP22_DIR:exp22_scale_universal_64d"
    do
        local src="${pair%%:*}"
        local dst="${pair##*:}"
        if [ -d "$src" ]; then
            rclone copy "$src" "$BUCKET_PREFIX/$dst" \
                --exclude "wandb/**" \
                --exclude "**/*.tmp" \
                --no-update-modtime \
                --transfers 4 \
                --checkers 8 \
                --retries 3 \
                --log-level NOTICE
            echo "[$ts] Synced $dst -> $BUCKET_PREFIX/$dst (exit=$?)"
        fi
    done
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
