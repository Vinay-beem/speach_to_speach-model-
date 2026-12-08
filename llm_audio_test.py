import asyncio
import logging
from typing import AsyncGenerator

import numpy as np
from kokoro_onnx import Kokoro

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.loggers.debug_log_observer import DebugLogObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm-tts-test")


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
            settings=TTSSettings(
                model="kokoro-onnx",
                voice=voice,
                language="en-US",
            ),
            **kwargs,
        )
        self._kokoro = Kokoro(model_path, voices_path)
        self._voice = voice
        self._speed = speed

    async def run_tts(
        self,
        text: str,
        context_id: str,
    ) -> AsyncGenerator[Frame, None]:
        try:
            logger.info("[TTS] Generating speech for: %s", text)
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
                chunk = audio_int16[start : start + chunk_size]
                yield TTSAudioRawFrame(
                    audio=chunk.tobytes(),
                    sample_rate=sample_rate,
                    num_channels=1,
                )

            yield TTSStoppedFrame()
        except Exception as e:
            logger.exception("[TTS] Kokoro failed")
            yield TTSStoppedFrame()
            raise RuntimeError(f"Kokoro TTS error: {e}") from e


async def terminal_input_loop(worker: PipelineWorker):
    """Reads text from terminal and pushes simulated STT frames into the pipeline."""
    # Give the pipeline 1 second to finish StartFrame setup
    await asyncio.sleep(1.5)
    print("\n✅ Ready! Type a message and press Enter (type 'exit' to quit):\n")

    while True:
        user_text = await asyncio.to_thread(input, "YOU > ")
        user_text = user_text.strip()
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}: #exit and quit
            await worker.cancel()
            break

        # Simulate what VAD + WhisperSTT push downstream
        await worker.queue_frames(
            [
                UserStartedSpeakingFrame(),
                TranscriptionFrame(
                    text=user_text,
                    user_id="local-user",
                    timestamp=time_now_iso8601(),
                ),
                UserStoppedSpeakingFrame(),
            ]
        )


async def main():
    # Output-only transport (no mic input needed for this test)
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=False,
            audio_out_enabled=True,
            audio_out_sample_rate=44100,
            output_device_index=4,  # Jabra Earphone from your device list
        )
    )

    llm = OLLamaLLMService(
        base_url="http://localhost:11434/v1",
        system_instruction=(
            "You are an expert computer scientist with deep mastery across "
            "operating systems, networking, cybersecurity, algorithms, data structures, "
            "databases, distributed systems, computer architecture, and software engineering. "
            "You are speaking in a real-time voice conversation. "
            "Follow these rules strictly: "
            "1. Give clear, accurate, senior-level technical answers in 2 to 4 short sentences. "
            "2. Write in plain spoken English only. Never use markdown, bullet points, asterisks, "
            "backticks, emojis,special symbols, or raw code blocks but only plain text, because your response will be read aloud by text-to-speech. "
            "3. Spell out technical symbols naturally when needed, such as saying 'forward slash' or 'dash'. "
            "4. If a topic is broad, give the core explanation first and ask if the user wants to go deeper."
        ),
        settings=OLLamaLLMService.Settings(
            model="qwen2.5:1.5b",  
            extra={
                "extra_body": {"think": False},
            },
        ),
    )

    tts = KokoroONNXTTSService(
        model_path="kokoro-v1.0.onnx",
        voices_path="voices-v1.0.bin",
        voice="af_heart",
        speed=1.0,
    )

    context = LLMContext()
    context_aggregator = LLMContextAggregatorPair(context)

    # Pipeline without mic/STT: User Aggregator -> Ollama -> Kokoro -> Speaker -> Assistant Aggregator
    pipeline = Pipeline(
        [
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    debug_observer = DebugLogObserver(
        frame_types=(
            TranscriptionFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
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

    # Run the pipeline and terminal input concurrently
    await asyncio.gather(
        runner.run(),
        terminal_input_loop(worker),
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")