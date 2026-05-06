#!/usr/bin/env python3
"""Wyoming server for OmniVoice voice cloning TTS."""

import argparse
import asyncio
import logging
import signal
from functools import partial
from pathlib import Path

from wyoming.info import Attribution, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncServer

from . import __version__
from .handler import OmniVoiceEventHandler

_LOGGER = logging.getLogger(__name__)


def discover_voices(voices_dir: Path) -> dict[str, dict]:
    """Scan a directory for .wav files and return {name: {audio, text}} mapping.

    A matching .txt file (same stem) is read as the reference transcription;
    if absent, OmniVoice will Whisper-transcribe the audio at inference time.
    """
    voices: dict[str, dict] = {}
    for wav in sorted(voices_dir.glob("*.wav")):
        ref_text = None
        txt_path = wav.with_suffix(".txt")
        if txt_path.is_file():
            ref_text = txt_path.read_text(encoding="utf-8").strip() or None
        voices[wav.stem] = {"audio": wav, "text": ref_text}
    return voices


async def main() -> None:
    parser = argparse.ArgumentParser(description="Wyoming OmniVoice Server")
    parser.add_argument(
        "--voices-dir",
        required=True,
        help="Directory containing reference voice WAV files",
    )
    parser.add_argument(
        "--default-voice",
        default=None,
        help="Default voice name (filename stem) when none is specified by client",
    )
    parser.add_argument(
        "--model-id",
        default="k2-fsa/OmniVoice",
        help="HuggingFace model id for OmniVoice (default: k2-fsa/OmniVoice)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device (e.g. cuda:0, cpu, mps)",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "float32", "bfloat16"],
        help="Model dtype (default: float16)",
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10300",
        help="Server URI (default: tcp://0.0.0.0:10300)",
    )
    parser.add_argument("--samples-per-chunk", type=int, default=4096)
    # Generation quality parameters
    parser.add_argument("--num-step", type=int, default=32, help="Diffusion steps (default: 32)")
    parser.add_argument("--speed", type=float, default=1.0, help="Speaking-rate multiplier (default: 1.0)")
    parser.add_argument("--debug", action="store_true", help="Log DEBUG messages")
    parser.add_argument(
        "--version", action="version", version=__version__, help="Print version"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    voices_dir = Path(args.voices_dir)
    if not voices_dir.is_dir():
        raise FileNotFoundError(f"Voices directory not found: {voices_dir}")

    voice_map = discover_voices(voices_dir)
    if not voice_map:
        raise FileNotFoundError(f"No .wav files found in {voices_dir}")

    default_voice = args.default_voice or next(iter(voice_map))
    if default_voice not in voice_map:
        raise ValueError(f"Default voice '{default_voice}' not found. Available: {list(voice_map.keys())}")

    _LOGGER.info("Discovered %d voice(s): %s", len(voice_map), list(voice_map.keys()))
    _LOGGER.info("Default voice: %s", default_voice)
    _LOGGER.info("Model: %s on %s (%s)", args.model_id, args.device, args.dtype)

    wyoming_info = Info(
        tts=[
            TtsProgram(
                name="omnivoice",
                description="OmniVoice multilingual zero-shot voice cloning TTS",
                attribution=Attribution(
                    name="k2-fsa",
                    url="https://github.com/k2-fsa/OmniVoice",
                ),
                installed=True,
                voices=[
                    TtsVoice(
                        name=name,
                        description=f"Cloned voice from {info['audio'].name}",
                        attribution=Attribution(
                            name="custom",
                            url="",
                        ),
                        installed=True,
                        version=__version__,
                        # OmniVoice supports 600+ languages; advertise the common ones
                        languages=["en", "zh", "es", "fr", "de", "ja", "ko"],
                    )
                    for name, info in voice_map.items()
                ],
                version=__version__,
            )
        ],
    )

    generation_kwargs = {
        "num_step": args.num_step,
        "speed": args.speed,
    }
    _LOGGER.info("Generation params: %s", generation_kwargs)

    # Preload model at startup to eliminate cold-start on first request
    from .handler import get_tts_model
    _LOGGER.info("Loading TTS model (this may take a while)...")
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        None,
        partial(get_tts_model, args.model_id, args.device, args.dtype),
    )
    _LOGGER.info("TTS model loaded")

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Ready")

    server_task = asyncio.create_task(
        server.run(
            partial(
                OmniVoiceEventHandler,
                wyoming_info,
                voice_map,
                default_voice,
                args.model_id,
                args.device,
                args.dtype,
                args.samples_per_chunk,
                generation_kwargs,
            )
        )
    )

    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGINT, server_task.cancel)
    loop.add_signal_handler(signal.SIGTERM, server_task.cancel)

    try:
        await server_task
    except asyncio.CancelledError:
        _LOGGER.info("Server stopped")


def run():
    asyncio.run(main())


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        pass
