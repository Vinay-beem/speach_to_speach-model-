import asyncio
import logging
import math
import time
from typing import AsyncGenerator

import numpy as np
from kokoro_onnx import Kokoro

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.loggers.debug_log_observer import DebugLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)
from pipecat.workers.runner import WorkerRunner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("voice-agent")

#INPUT_DEVICE = 1    # Jabra MME mic. Try 14 (WASAPI) if this fails to open at 16 kHz
#OUTPUT_DEVICE = 4   # Jabra earphone


class KokoroONNXTTSService(TTSService):
    def __init__(
        self,
        model_path: str = "kokoro-v1.0.onnx",
        voices_path: str = "voices-v1.0.bin",
        voice: str = "af_heart",
        speed: float = 1.0,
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
            logger.info("[TTS] %s", text)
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
            logger.exception("[TTS] Kokoro failed")
            yield TTSStoppedFrame()
            raise RuntimeError(f"Kokoro TTS error: {e}") from e


class MicLevelProbe(FrameProcessor):
    """Prints the mic RMS level once a second so you can confirm audio is arriving."""

    def __init__(self):
        super().__init__()
        self._last = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            now = time.monotonic()
            if now - self._last >= 1.0:
                self._last = now
                a = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32)
                rms = math.sqrt(float(np.mean(a * a))) if a.size else 0.0
                print(f"[mic] rms={rms:7.1f} rate={frame.sample_rate}")
        await self.push_frame(frame, direction)


async def main():
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,   # Silero supports only 8k/16k
            audio_out_sample_rate=44100,
            #input_device_index=INPUT_DEVICE,
            #output_device_index=OUTPUT_DEVICE,
            # NOTE: no vad_analyzer here. Pipecat 1.x removed it from transport params.
        )
    )

    # VAD now runs as its own processor right after the input transport.
    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(confidence=0.6, min_volume=0.3, stop_secs=0.5),
        )
    )

    stt = WhisperSTTService(settings=WhisperSTTService.Settings(model="base.en"))

    llm = OLLamaLLMService(
        base_url="http://localhost:11434/v1",
        settings=OLLamaLLMService.Settings(model="qwen2.5:1.5b"),
    )

    tts = KokoroONNXTTSService(
        model_path="kokoro-v1.0.onnx",
        voices_path="voices-v1.0.bin",
        voice="af_heart",
        speed=1.0,
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful real-time voice assistant. "
                "Keep responses short and clear. Plain spoken sentences only, "
                "no markdown, no lists, no emojis."
            ),
        }
    ]

    context = LLMContext(messages)
    context_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            MicLevelProbe(),
            vad,                          # emits VADUserStarted/StoppedSpeakingFrame
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    debug_observer = DebugLogObserver(
        frame_types=(
            VADUserStartedSpeakingFrame,
            VADUserStoppedSpeakingFrame,
            UserStartedSpeakingFrame,
            UserStoppedSpeakingFrame,
            InterimTranscriptionFrame,
            TranscriptionFrame,
            LLMTextFrame,
            TTSStartedFrame,
            TTSStoppedFrame,
        )
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(allow_interruptions=True),
        observers=[debug_observer],
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)

    logger.info("Voice agent ready. Start speaking...")
    await runner.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nVoice agent stopped.")