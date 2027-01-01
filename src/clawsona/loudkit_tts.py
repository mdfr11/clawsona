import wave
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from clawsona.local_speech import LocalPCMVoice

REPOSITORY = "loudreader/loudr-1-turbo"
REVISION = "27624590ec595822b9c2425b6c22c973dc6f7863"


def load_loudkit():
    try:
        import loudkit
    except ImportError as exc:
        raise RuntimeError("Установите LoudKit через uv sync --extra loudkit") from exc
    return loudkit


def prepare_loudkit(path: Path, backend="onnx"):
    load_loudkit()
    from loudkit.hub import download

    download(REPOSITORY, revision=REVISION, backend=backend, local_dir=path)


def check_loudkit(path: Path, voice_name: str, backend="onnx"):
    kit = load_loudkit()
    if backend == "coreml" and find_spec("coremltools") is None:
        raise RuntimeError("Установите CoreML через uv sync --extra loudkit-coreml")
    checkpoint = path / "loudr-1-turbo.safetensors"
    if not checkpoint.is_file() or not (path / backend).is_dir():
        extra = "loudkit-coreml" if backend == "coreml" else "loudkit"
        raise FileNotFoundError(
            f"Подготовьте LoudKit через TTS_PROVIDER=loudkit LOUDKIT_BACKEND={backend} "
            f"uv run --extra {extra} clawsona setup --only tts"
        )
    voice = kit.voice(str(path / "voices" / f"{voice_name}.safetensors"))
    if voice.language != "en":
        raise ValueError(f"Выберите английский голос LoudKit вместо {voice_name}")
    return voice


class LoudKitTTS(LocalPCMVoice):
    def __init__(self, path: Path, voice_name: str, device=None, *, backend="onnx"):
        self._voice = check_loudkit(path, voice_name, backend)
        from loudkit.execution import ExecutionConfig

        execution = (
            ExecutionConfig(onnx_provider="cpu", num_threads=4)
            if backend == "onnx"
            else None
        )
        self._engine = load_loudkit().load(
            str(path),
            device=backend,
            execution=execution,
        )
        super().__init__(
            "loudkit", voice_name, self._engine.algorithm.sample_rate, device
        )

    def _pcm_chunks(self, text):
        for part in self._engine.stream(
            text, self._voice, seed=7, should_cancel=self._cancelled.is_set
        ):
            yield np.rint(np.clip(part.audio, -1, 1) * 32767).astype(np.int16)

    def synthesize_wav(self, text: str, wav: wave.Wave_write) -> None:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(self.sample_rate)
        for pcm in self._pcm_chunks(text):
            wav.writeframes(pcm.tobytes())
