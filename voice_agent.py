import asyncio
import logging
from typing import AsyncGenerator

import numpy as np
from kokoro_onnx import Kokoro

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)
from pipecat.workers.runner import WorkerRunner

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("voice-agent")


class KokoroONNXTTSService(TTSService):
    def __init__(
        self,
        model_path: str = "kokoro-v1.0.onnx",
        voices_path: str = "voices-v1.0.bin",
        voice: str = "af_heart",
        speed: float = 1.1,
        **kwargs,
    ):
        super().__init__(
            sample_rate=24000,
            settings=TTSSettings(model="kokoro-onnx", voice=voice, language="en-US"),
            **kwargs,
        )
        self._kokoro = Kokoro(model_path, voices_path)
        self._voice = voice
        self._speed = speed

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        try:
            yield TTSStartedFrame()

            samples, sample_rate = await asyncio.to_thread(
                self._kokoro.create,
                text,
                voice=self._voice,
                speed=self._speed,
                lang="en-us",
            )
            samples = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
            audio_int16 = (samples * 32767).astype(np.int16)

            chunk_size = int(sample_rate * 0.1)
            for start in range(0, len(audio_int16), chunk_size):
                yield TTSAudioRawFrame(
                    audio=audio_int16[start : start + chunk_size].tobytes(),
                    sample_rate=sample_rate,
                    num_channels=1,
                )

            yield TTSStoppedFrame()
        except Exception as e:
            logger.exception("Kokoro TTS failed")
            yield TTSStoppedFrame()
            raise RuntimeError(f"Kokoro TTS error: {e}") from e


async def main():
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
        )
    )

    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(confidence=0.65, min_volume=0.3, stop_secs=0.35),
        )
    )

    stt = WhisperSTTService(
        trailing_silence_secs=0.2,
        settings=WhisperSTTService.Settings(model="tiny.en"))

    llm = OLLamaLLMService(
        base_url="http://localhost:11434/v1",
        settings=OLLamaLLMService.Settings(model="qwen2.5:1.5b"),
    )

    tts = KokoroONNXTTSService(
        model_path="kokoro-v1.0.onnx",
        voices_path="voices-v1.0.bin",
        voice="af_heart",
        speed=1.1,
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a fast, helpful voice assistant. Reply in 1-2 short, "
                "natural spoken sentences. Plain text only, no special symbols or lists or bold words , means no styl also"
            ),
        }
    ]

    context = LLMContext(messages)
    context_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            vad,
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(allow_interruptions=True),
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)

    print("Voice agent ready. Start speaking...")
    await runner.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nVoice agent stopped.")