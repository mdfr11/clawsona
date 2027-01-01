# Third-party components and models

The [ClawSona license](../LICENSE) covers the project's original code. It does
not replace the licenses of dependencies, model weights, datasets or services.
Dependencies are installed separately. `setup` downloads the speech models.
The source distribution and wheel include the small Russian stop-word classifier.

## Main components

| Component | Upstream / license |
| --- | --- |
| OpenClaw | [Repository](https://github.com/openclaw/openclaw), MIT |
| faster-whisper | [Repository](https://github.com/SYSTRAN/faster-whisper), MIT |
| TinyASR | [Python binding](https://pypi.org/project/tinyasr/0.2.0/) and [engine and models](https://github.com/dkaraush/tinyasr), GPL-3.0-or-later. The binding includes notices for the training data and Silero VAD. |
| Whisper models | [OpenAI Whisper](https://github.com/openai/whisper), MIT; converted models come from the configured faster-whisper repository |
| Silero VAD | [Repository](https://github.com/snakers4/silero-vad), MIT; ONNX model provided by faster-whisper |
| Piper (`piper-tts`) | [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl), GPL-3.0-or-later; see [COPYING](https://github.com/OHF-Voice/piper1-gpl/blob/main/COPYING) |
| sounddevice | [Repository](https://github.com/spatialaudio/python-sounddevice), MIT; PortAudio is a separate native dependency |
| aiohttp | [Repository](https://github.com/aio-libs/aiohttp), Apache-2.0 / MIT components |
| Lucide icons | [Lucide 0.468.0](https://github.com/lucide-icons/lucide/tree/0.468.0), ISC with portions from Feather (MIT). The display bundles seven icons and the [upstream notice](../src/clawsona/display_assets/LUCIDE-LICENSE). |

This table is an overview, not a complete dependency license inventory. Installed
packages include their own metadata and license files. Optional integrations
and transitive/native libraries also retain their licenses. Include the relevant
notices and comply with their terms when redistributing a complete installation.

## Optional music playback

Music playback uses the separately installed [mpv player](https://mpv.io),
with its own [license and build notices](https://github.com/mpv-player/mpv/blob/master/Copyright).
It is not bundled with the Python wheel. The Python client controls only its own
local mpv process; no additional music-control cloud service is used.

## Russian stop-word classifier

The bundled `stop_ru.npz` contains learned parameters only. Training used
synthetic Russian examples from Piper voices Denis, Dmitri, Irina and Ruslan,
with changes in speed, gain, noise and reflections. No user recordings are included.

Additional training examples came from [speech_commands_ru](https://huggingface.co/datasets/gosha222/speech_commands_ru)
by gosha222 (MIT, synthetic «Стоп») and the Russian portion of
[Multilingual Speech Commands Dataset](https://huggingface.co/datasets/artur-muratov/multilingual-speech-commands-3lang-raw)
curated by Artur Muratov ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The latter supplied contrasting examples from the `ru/stop` folder. Its speech
recognizers transcribed the samples as «Стой», so those samples were excluded
from the «Стоп» accuracy count.

Russian dataset citation — Askat Kuzdeuov and Huseyin Atakan Varol,
*Multilingual Speech Command Recognition for Voice Controlled Robots and Smart Systems*,
2025 11th International Conference on Control, Automation and Robotics (ICCAR).

## Piper voices

Do not infer a voice model's terms solely from the repository's top-level
license. Check the per-voice `MODEL_CARD`, dataset terms and any linked license.
`setup --only tts` saves the upstream card next to each voice as
`<voice>.MODEL_CARD`. Preparing an existing model also fetches its card if missing.

The default voices reference these cards:

- [`ru_RU-denis-medium`](https://huggingface.co/rhasspy/piper-voices/blob/main/ru/ru_RU/denis/medium/MODEL_CARD): the card identifies a CC0 dataset.
- [`en_US-ljspeech-medium`](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD): the card identifies the public-domain LJ Speech dataset.

Other voices can have different restrictions. For example,
[`en_US-ryan-medium`](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ryan/medium/MODEL_CARD)
identifies a CC BY-NC-SA 4.0 dataset. An existing personal voice selection is
preserved; it is not a promise that the selected model permits every use.
Verify upstream terms before commercial use or redistributing weights.

## Hosted services

DeepSeek, ElevenLabs and Yandex Music are independent providers.
Their API/account/subscription terms, usage limits and pricing apply separately.
An open-source ClawSona license does not include free hosted API credits,
music rights or a provider subscription. Yandex Music uses an unofficial client
and is an experimental integration.
