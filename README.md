# Wyoming OmniVoice - Multilingual Voice Cloning TTS for Home Assistant

A Docker service implementing the [Wyoming protocol](https://github.com/OHF-voice/wyoming) for Home Assistant, powered by [OmniVoice](https://github.com/k2-fsa/OmniVoice) - a massively multilingual (600+ languages) zero-shot voice cloning TTS from k2-fsa.

Drop any number of voice WAV clips into a directory and they each become a selectable voice in Home Assistant's TTS dropdown.

## Project Structure

```
tts-omnivoice/
├── Dockerfile
├── docker-compose.yml
├── voices/                      # Drop your .wav files here
│   ├── morgan.wav               # Each file = a selectable voice
│   ├── morgan.txt               # (Optional) reference transcript
│   └── sarah.wav
├── scripts/
│   └── run.sh                   # Container entrypoint
└── wyoming_omnivoice/
    ├── __init__.py
    ├── __main__.py              # Wyoming server setup
    └── handler.py               # TTS synthesis handler
```

## How It Works

- Implements the **Wyoming protocol** (TCP on port 10300) so Home Assistant discovers it as a TTS provider
- Uses **OmniVoice** for zero-shot voice cloning - give it any reference WAV and it synthesizes speech in that voice
- All `.wav` files in the voices directory are automatically registered as selectable voices
- Optional matching `.txt` files provide reference transcriptions; if absent, OmniVoice runs Whisper internally to auto-transcribe
- The TTS model is preloaded at startup so the first request is fast (no cold start)
- Model weights are auto-downloaded from HuggingFace on first run and persisted in a Docker volume

## Quick Start

1. **Add your voice files** to the `voices/` directory (3-10 second WAV clips work best for OmniVoice):
   ```
   voices/
   ├── morgan.wav
   ├── morgan.txt              # (optional) "Hello, this is Morgan speaking..."
   └── sarah.wav
   ```

2. **Build and run:**
   ```bash
   docker compose up -d
   ```

3. **Add to Home Assistant** via Settings > Devices & Services > Add Integration > Wyoming Protocol, entering your host IP and port `10300`

4. **Select a voice** in Settings > Voice Assistants > pick your pipeline > TTS voice dropdown

## Configuration

All configuration is done via environment variables in `docker-compose.yml`:

| Variable | Default | Description |
|---|---|---|
| `VOICES_DIR` | `/app/voices` | Directory containing reference voice WAV files |
| `DEFAULT_VOICE` | *(first found)* | Default voice name (filename without `.wav`) |
| `MODEL_ID` | `k2-fsa/OmniVoice` | HuggingFace model id |
| `DEVICE` | `cuda:0` | Torch device (`cuda:0`, `cpu`, `mps`, ...) |
| `DTYPE` | `float16` | Model dtype (`float16`, `float32`, `bfloat16`) |
| `NUM_STEP` | `32` | Diffusion steps (lower = faster, e.g. `16`) |
| `SPEED` | `1.0` | Speaking-rate multiplier |
| `DEBUG` | `false` | Verbose logging |

### Adding or Changing Voices

Drop new `.wav` files into `voices/` and restart:

```bash
docker compose restart
```

The filename (without `.wav`) becomes the voice name in Home Assistant. For example, `voices/morgan.wav` appears as "morgan" in the voice dropdown.

To skip Whisper auto-transcription (and speed up the first call for that voice), drop a matching `.txt` file containing the transcription of the WAV:

```
voices/
├── morgan.wav
└── morgan.txt    # contains the exact words spoken in morgan.wav
```

To set a specific default voice:

```yaml
environment:
  - DEFAULT_VOICE=morgan
```

## Requirements

- NVIDIA GPU with CUDA 12.8+ support
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed
