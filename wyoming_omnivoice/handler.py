"""Event handler for Wyoming OmniVoice server."""

import asyncio
import io
import logging
import math
import wave
from functools import partial
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler
from wyoming.tts import Synthesize

_LOGGER = logging.getLogger(__name__)

_TTS_MODEL = None
_TTS_LOCK = asyncio.Lock()

# OmniVoice always emits audio at 24 kHz, mono, float32 in [-1, 1]
_OMNI_SAMPLE_RATE = 24000

_DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def get_tts_model(model_id: str, device: str, dtype: str):
    global _TTS_MODEL
    if _TTS_MODEL is not None:
        return _TTS_MODEL

    from omnivoice import OmniVoice

    torch_dtype = _DTYPE_MAP.get(dtype, torch.float16)
    _TTS_MODEL = OmniVoice.from_pretrained(
        model_id,
        device_map=device,
        dtype=torch_dtype,
    )
    return _TTS_MODEL


def _audio_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert OmniVoice float32 mono output to little-endian 16-bit PCM."""
    if audio.ndim > 1:
        audio = audio.squeeze()
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype("<i2").tobytes()


class OmniVoiceEventHandler(AsyncEventHandler):
    def __init__(
        self,
        wyoming_info: Info,
        voice_map: Dict[str, dict],
        default_voice: str,
        model_id: str,
        device: str,
        dtype: str,
        samples_per_chunk: int,
        generation_kwargs: dict,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info_event = wyoming_info.event()
        self.voice_map = voice_map
        self.default_voice = default_voice
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.samples_per_chunk = samples_per_chunk
        self.generation_kwargs = generation_kwargs

    def _resolve_voice(self, synthesize: Synthesize) -> dict:
        """Pick the voice entry from the request, falling back to default."""
        voice_name = None
        if synthesize.voice and synthesize.voice.name:
            voice_name = synthesize.voice.name

        if voice_name and voice_name in self.voice_map:
            return self.voice_map[voice_name]

        if voice_name:
            _LOGGER.warning("Unknown voice '%s', using default '%s'", voice_name, self.default_voice)

        return self.voice_map[self.default_voice]

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent info")
            return True

        if not Synthesize.is_type(event.type):
            _LOGGER.debug("Unexpected event: %s", event.type)
            return True

        synthesize = Synthesize.from_event(event)
        voice = self._resolve_voice(synthesize)
        voice_path: Path = voice["audio"]
        ref_text = voice["text"]
        _LOGGER.debug(
            "Synthesize: voice='%s', ref_text=%s, text='%s'",
            voice_path.stem,
            "<provided>" if ref_text else "<auto-transcribe>",
            synthesize.text,
        )

        raw_text = synthesize.text
        text = " ".join(raw_text.strip().splitlines())

        if not text:
            _LOGGER.warning("Empty text, skipping synthesis")
            return True

        loop = asyncio.get_running_loop()

        async with _TTS_LOCK:
            tts = get_tts_model(self.model_id, self.device, self.dtype)
            generate_kwargs = {
                "text": text,
                "ref_audio": str(voice_path),
                **self.generation_kwargs,
            }
            if ref_text:
                generate_kwargs["ref_text"] = ref_text

            audio_list = await loop.run_in_executor(
                None,
                partial(tts.generate, **generate_kwargs),
            )

        # OmniVoice returns a list of np.ndarray at 24kHz; concatenate in case
        # the model returns multiple segments.
        if isinstance(audio_list, (list, tuple)):
            audio_np = np.concatenate([np.asarray(a).squeeze() for a in audio_list])
        else:
            audio_np = np.asarray(audio_list).squeeze()

        rate = _OMNI_SAMPLE_RATE
        width = 2  # 16-bit PCM
        channels = 1
        audio_bytes = _audio_to_pcm16(audio_np)

        await self.write_event(
            AudioStart(rate=rate, width=width, channels=channels).event()
        )

        bytes_per_sample = width * channels
        bytes_per_chunk = bytes_per_sample * self.samples_per_chunk
        num_chunks = int(math.ceil(len(audio_bytes) / bytes_per_chunk)) if audio_bytes else 0

        for i in range(num_chunks):
            offset = i * bytes_per_chunk
            chunk = audio_bytes[offset : offset + bytes_per_chunk]
            await self.write_event(
                AudioChunk(
                    audio=chunk, rate=rate, width=width, channels=channels
                ).event()
            )

        await self.write_event(AudioStop().event())

        _LOGGER.info(
            "Synthesized %d bytes for voice '%s': %s",
            len(audio_bytes),
            voice_path.stem,
            text[:50],
        )
        return True
