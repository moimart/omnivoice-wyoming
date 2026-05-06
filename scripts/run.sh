#!/usr/bin/env bash
set -e

VOICES_DIR="${VOICES_DIR:-/app/voices}"
DEFAULT_VOICE="${DEFAULT_VOICE:-}"
MODEL_ID="${MODEL_ID:-k2-fsa/OmniVoice}"
DEVICE="${DEVICE:-cuda:0}"
DTYPE="${DTYPE:-float16}"
URI="${URI:-tcp://0.0.0.0:10300}"
DEBUG="${DEBUG:-false}"

# Generation quality parameters
NUM_STEP="${NUM_STEP:-32}"
SPEED="${SPEED:-1.0}"

# Ensure voices directory exists
mkdir -p "${VOICES_DIR}"

# Check for at least one WAV file
WAV_COUNT=$(ls -1 "${VOICES_DIR}"/*.wav 2>/dev/null | wc -l)
if [ "${WAV_COUNT}" -eq 0 ]; then
    echo "No .wav files found in ${VOICES_DIR}"
    echo "Generating a placeholder voice..."
    echo "WARNING: For proper voice cloning, mount real voice WAV files to ${VOICES_DIR}/"
    python3 -c "
import wave
with wave.open('${VOICES_DIR}/default.wav', 'wb') as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(24000)
    w.writeframes(b'\x00' * 24000 * 2 * 3)
"
    echo "Generated placeholder at ${VOICES_DIR}/default.wav"
fi

echo "Voices in ${VOICES_DIR}:"
ls -1 "${VOICES_DIR}"/*.wav 2>/dev/null || true

ARGS=(
    --voices-dir "${VOICES_DIR}"
    --model-id "${MODEL_ID}"
    --device "${DEVICE}"
    --dtype "${DTYPE}"
    --uri "${URI}"
    --num-step "${NUM_STEP}"
    --speed "${SPEED}"
)

if [ -n "${DEFAULT_VOICE}" ]; then
    ARGS+=(--default-voice "${DEFAULT_VOICE}")
fi

if [ "${DEBUG}" = "true" ]; then
    ARGS+=(--debug)
fi

echo "Starting Wyoming OmniVoice server..."
echo "  Voices dir: ${VOICES_DIR}"
echo "  Default voice: ${DEFAULT_VOICE:-<first found>}"
echo "  Model: ${MODEL_ID}"
echo "  Device: ${DEVICE}"
echo "  Dtype: ${DTYPE}"
echo "  URI: ${URI}"

exec python3 -m wyoming_omnivoice "${ARGS[@]}"
