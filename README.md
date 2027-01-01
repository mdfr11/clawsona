<p align="center">
  <img src="docs/assets/cover.svg" alt="ClawSona — Give your OpenClaw a voice. Local speech. Your chosen name. An OpenClaw brain." width="100%">
</p>

<p align="center">
  <strong>A voice companion for your mini-PC, built around <a href="https://openclaw.ai">OpenClaw</a>.</strong><br>
  Talk things through. Learn something new. Put your OpenClaw tools to use.
</p>

<p align="center">
  <a href="#quick-start">Get started</a> ·
  <a href="https://github.com/mdfr11/clawsona">GitHub</a> ·
  <a href="#hear-the-voice">Hear the voices</a> ·
  <a href="#local-display">See the screen</a> ·
  <a href="docs/README.ru.md">Русская документация</a> ·
  <a href="https://mdfr11.github.io/clawsona/">Project page</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

<p align="center"><strong>Local speech</strong> &nbsp; / &nbsp; <strong>RU + EN</strong> &nbsp; / &nbsp; <strong>Any name</strong> &nbsp; / &nbsp; <strong>GPL-3.0-or-later</strong></p>

## One name. A conversation.

Call your companion once, then keep talking. Give it a name you like, choose a
voice, and let OpenClaw manage the conversation, context and tools.

| Talk things through | Learn out loud | Ask about the world | Music & more |
| --- | --- | --- | --- |
| “Mira, explain why the sky is blue.” | “Teach me a little Spanish.” | “What's the weather in Paris?” | “Play some jazz.” |
| Ask a follow-up without repeating the name. | Learn with voice-aware model instructions. Local speech supports RU/EN; other pronunciations need a suitable voice. | OpenClaw searches the web for current information. | Optional Yandex Music is experimental. More actions require the corresponding OpenClaw tools. |

With [file access enabled](#local-files), say “Save a short summary of our
conversation on my desktop and open it.” The [local display](#local-display)
can preview the result and open the saved file.

These are example prompts, not prerecorded model results. Recognition and
responses depend on your device, selected model and providers.

## Hear the voice

Real ElevenLabs samples synthesized from public demo text:

| Language | Voice | Sample |
| --- | --- | --- |
| Russian | ElevenLabs / Roger | [▶ «Привет! Я Мира. Давай поговорим.»](website/media/hello-ru.mp3) |
| English | ElevenLabs / Roger | [▶ “Hello! I'm Mira. What would you like to do today?”](website/media/hello-en.mp3) |

The [project page](https://mdfr11.github.io/clawsona/) includes an audio player and interactive
conversation examples. Samples are not a live microphone-to-model demo. See
[media provenance](website/media/README.md) or the [live recording outline](docs/DEMO.md).
The samples use optional paid ElevenLabs TTS. Local bilingual Piper is the
default and does not require a speech subscription.

## A voice layer. An OpenClaw brain.

![ClawSona pipeline: local speech, OpenClaw reasoning and tools, spoken reply](docs/assets/pipeline.svg)

- **Local ears:** Silero VAD with faster-whisper, whisper.cpp or streaming TinyASR.
- **Your identity:** configurable name and aliases, plus natural follow-up turns.
- **OpenClaw:** conversation context, web search, optional file and music tools.
- **Your voice:** local bilingual Piper, optional LoudKit for English, or ElevenLabs streaming TTS.
- **Visible performance:** readable timings for recording, recognition, model and playback.

The default setup uses the official DeepSeek API through a separate OpenClaw
profile. Web search uses the same DeepSeek API key. Speech recognition and
synthesis can both run on the device.

See the [architecture](docs/architecture.md) for the implementation boundaries.

## Status and requirements

ClawSona is an early-stage project. The current integration has been tested with
OpenClaw **2026.3.13** on macOS. The CI workflow checks Python on Linux/macOS;
newer OpenClaw releases may require configuration changes. Physical audio and
real provider calls require testing on your device.

You need Python **3.11–3.13**, [uv](https://docs.astral.sh/uv/getting-started/installation/),
a microphone, speakers and [OpenClaw](https://docs.openclaw.ai/install) on `PATH`.
Follow OpenClaw's instructions for the Node.js version required by your release.
Linux and macOS are the target platforms; native Windows has not been validated.

Whisper `small` with four CPU threads is the starting configuration. Speed and
recognition accuracy depend on the device, microphone and background noise.
The companion currently supports Russian and English.

## Quick start

Run these commands from a checkout of this repository:

```bash
git clone https://github.com/mdfr11/clawsona.git
cd clawsona

# Debian/Ubuntu
sudo apt install libportaudio2
# macOS alternative: brew install portaudio

uv python install 3.12
uv sync --python 3.12 --frozen
cp -n .env.example .env
```

Edit `.env` and set your own `DEEPSEEK_API_KEY`. Choose the name and spellings
you want to use, for example:

```dotenv
ASSISTANT_NAME=Мира
ASSISTANT_ALIASES=Mira
```

```bash
uv run clawsona setup             # Download local speech models once
uv run clawsona openclaw-setup    # Configure the dedicated OpenClaw profile
uv run clawsona devices          # List audio devices
uv run clawsona doctor           # Check configuration, models and audio
uv run clawsona                  # Start; Ctrl+C to exit
```

On macOS, allow microphone access for the terminal/application you use to run it.
Choose `INPUT_DEVICE` and `OUTPUT_DEVICE` from `devices` if the defaults are wrong.
`setup` requires internet access. Piper and Whisper use `MODELS_DIR`. TinyASR uses its local model cache.

`openclaw-setup` creates `~/.openclaw-clawsona`, configures the `clawsona` agent,
and generates separate local gateway/tool tokens. It manages that dedicated
profile and its workspace; use it only for ClawSona. Your main OpenClaw profile
is separate. Normal startup starts the local tools and, when needed, the gateway.

Say the configured name alone or include a request in the same sentence.
After a reply, continue speaking without the name for up to
`CONVERSATION_TIMEOUT_S=120` seconds. A goodbye closes the active conversation.
`VAD_SILENCE_DURATION_MS=1800` allows pauses within a sentence; increase it for
longer thinking pauses, at the cost of a slower response after you finish.

For voice conversation with search and the local display, run
`CLAWSONA_MODULES=search,display uv run clawsona`. Search is on by default.
OpenClaw runs the search and sends the reply over the same SSE connection.
ClawSona can start speaking as soon as the first sentence is ready.
ClawSona disables thinking in DeepSeek Flash for ordinary voice conversations.
It keeps thinking on for explicit search requests and enables it after a tool
call. Set `DEEPSEEK_FAST_CHAT=false` and restart the ClawSona gateway to use
DeepSeek's default mode for all turns.
Set `DEEPSEEK_DIRECT_CHAT=true` with `OPENCLAW_STREAMING=true` to try direct
DeepSeek SSE for ordinary voice replies. ClawSona checks the current request
and the previous exchange for signs of search or tool use. It sends those
requests to OpenClaw and passes along any intervening dialogue once.
With fast chat enabled, set `DEEPSEEK_CHAT_SESSION_STATUS=false` and restart
the gateway to omit `session_status` from ordinary voice requests. Search,
tool follow-ups and recognized session queries retain access to it.
With search off, OpenClaw streams when no other tool modules are active.
Set `OPENCLAW_STREAMING=false` to wait for the full reply.

## Configuration and optional features

All settings live in `.env`; [.env.example](.env.example) lists the starting values.
Restart after changing them. See the [detailed guide](docs/README.ru.md) for voice
selection, language practice, performance tuning, timings and Linux autostart.

| Setting | Purpose |
| --- | --- |
| `ASSISTANT_NAME`, `ASSISTANT_ALIASES` | Name and optional comma-separated spellings |
| `STT_PROVIDER=local` | Use Whisper, or select `tinyasr` for streaming recognition with a fixed language. |
| `STT_LANGUAGE=auto` | Whisper can detect Russian or English. TinyASR requires `ru` or `en`. |
| `WHISPER_MODEL=small` | Local recognition model; run `setup --only stt` after changing it |
| `WHISPER_BACKEND=faster_whisper` | Set `whisper_cpp` to use an installed `whisper-server` with local GGML weights |
| `TTS_PROVIDER=piper` | Local bilingual TTS; `elevenlabs` enables paid cloud speech |
| `PIPER_VOICE`, `PIPER_ENGLISH_VOICE` | Local RU/EN voices; run `setup --only tts` after changing them |
| `PIPER_ENGLISH_SPEED=1.0` | English Piper speaking speed. Use `0.8` for slower speech |
| `FOLLOW_UP_WITHOUT_NAME=true` | Continue the conversation without repeating the name |
| `VAD_ADAPTIVE_PAUSE=false` | Set to `true` to start local recognition during pauses. This setting gives long follow-ups more time to continue. |
| `VAD_EARLY_REPLY=false` | With TinyASR, adaptive pauses and SSE, prepare a reply during a short pause in an active conversation. Resume speech to cancel. Playback and tools wait for the normal endpoint. Restart the managed gateway after changing this setting. |
| `VAD_SHORT_SILENCE_MS` | Optional cutoff for active turns under two seconds with adaptive pauses on. A pause after the first few words can split a longer utterance. |
| `BARGE_IN_ENABLED=true`, `BARGE_IN_MODE=name` | Interrupt by name or use a short stop command. Use `speech` with headphones |
| `BARGE_IN_ECHO_FILTER=true` | Suppress audio from the assistant's own voice before name recognition in `name` mode |
| `BARGE_IN_CHECK_INTERVAL_MS=1200` | Interval between repeated voice checks |
| `LOG_TRANSCRIPTS=false` | Keep timings without logging recognized phrases |
| `LLM_MAX_TOKENS=384` | Reply output limit; for OpenClaw, rerun `openclaw-setup` and restart the gateway after changing it |
| `MUSIC_PAUSE_DURING_SPEECH=true` | Enable the music policy during spoken replies; `false` disables it |
| `MUSIC_SPEECH_MODE=duck` | Smoothly lower music to 20% of the selected volume; `pause` suspends playback instead |
| `MUSIC_DUCK_RATIO=0.2`, `MUSIC_FADE_DURATION_MS=200` | Relative speech volume and fade duration |
| `MUSIC_AUTO_NEXT=true` | Advance on natural track end; stop when the queue finishes |
| `MUSIC_FOLLOW_UP=commands` | During music, accept only short controls without a name; conversation requires the name |

For local English speech with LoudKit, run `uv sync --extra loudkit` and
`TTS_PROVIDER=loudkit uv run --extra loudkit clawsona setup --only tts`.
The ONNX release of `loudr-1-turbo` needs about 2.5 GB of disk space. Set
`TTS_PROVIDER=loudkit` in `.env` and use `uv run --extra loudkit clawsona`.
Russian spans use Piper. Select an [English voice](https://github.com/loudreader/loudkit/blob/main/VOICES.md)
with `LOUDKIT_VOICE` (default `joe`).

On Apple Silicon, set `LOUDKIT_BACKEND=coreml` and use `--extra loudkit-coreml`
for both `clawsona setup --only tts` and subsequent runs. CoreML uses separate
model packages in the same directory. The default backend is `onnx`.

ElevenLabs requires your API key and voice ID. Use `clawsona elevenlabs-voices`
to list voices, and `clawsona voice-test` to hear your selection. With Piper
fallback enabled, ClawSona waits up to `ELEVENLABS_START_TIMEOUT_S=4` seconds for
the first audio. If ElevenLabs fails before playback, ClawSona uses Piper and
tries ElevenLabs again after 60 seconds. API usage is billed by the provider.

For TinyASR, use Python 3.12 or 3.13 on Apple Silicon (macOS 14+) or Linux x86-64.
Set `STT_PROVIDER=tinyasr` and `STT_LANGUAGE=ru` or `en` in `.env`.
Run `uv run clawsona setup --only stt` once. TinyASR decodes speech during capture.
ClawSona waits for the configured pause before sending the transcript to OpenClaw.

On Apple Silicon, install `whisper-cpp` with Homebrew and set
`WHISPER_BACKEND=whisper_cpp` to try GPU-accelerated recognition with Whisper
Turbo. Run `clawsona setup --only stt` once to download the local weights.
ClawSona starts and stops the recognizer when the voice session runs.

The optional Gmail module can search mail, read conversations, and save drafts
on request. Use a Google Desktop OAuth client to connect an account on the
machine that runs ClawSona. See the [Gmail setup guide](docs/README.ru.md#gmail).

Yandex Music is experimental and disabled by default. It uses an unofficial
client, an additional `music` extra, the local mpv player and a personal account/subscription.
Voice controls include louder/quieter, an exact volume, pause/resume, stop and
next track. Artist requests use an artist catalog queue, matched by artist ID,
with up to 50 distinct tracks. Specific-song searches can include covers by
different performers; liked tracks also form a queue. `next` advances within it.
Explicit short controls, including “Давай следующий трек”, run locally after
name/follow-up validation, without a model request. During audible music,
`MUSIC_FOLLOW_UP=commands` accepts these controls even after the conversation timeout but
requires the configured name for other speech. Paused, muted and stopped music
allow normal follow-ups again if a conversation was already active. Playback
controls do not open or renew a conversation window. `name` requires the name for everything during
music; `all` allows unrestricted follow-ups. Lyrics resembling an exact command
can still trigger it in `commands` mode. Free-form requests use OpenClaw. Tracks advance
automatically on natural completion. Manual stop and playback errors do not
advance the queue. Speech ducking preserves manual pause/stop and restores the
latest user-selected volume after the reply. See the [music guide](docs/README.ru.md#яндекс-музыка-экспериментальная).
Legacy Deepgram/edge-tts support is available in the `cloud-speech` extra.

### Optional modules

List the modules you want in `.env`:

```dotenv
CLAWSONA_MODULES=search,files,display
```

Available modules are `files`, `display`, `music`, and `search`.
OpenClaw handles files, music, and search. An empty
`CLAWSONA_MODULES=` leaves the voice conversation active with all optional
modules off. An explicit list takes precedence over `MUSIC_ENABLED` and
`DISPLAY_ENABLED`. When the list is absent, ClawSona enables search and reads those
two switches. Add `files` to the list to give OpenClaw access to local files.

Restart ClawSona after changing the list. If you run the OpenClaw gateway
separately, restart it as well. Use `clawsona doctor --no-audio` to see the
active modules.

### Local files

Add `files` to `CLAWSONA_MODULES` and restart ClawSona. Ask for the file task in
your own words. OpenClaw selects the action from your request and the conversation.

- “List the files in Downloads” and “Find the file report” show directory entries and matching paths.
- “Open the file ~/Downloads/report.pdf” uses your system's viewer. “Read the file ~/Documents/notes.md” shows a preview of UTF-8 text.
- “Create a file ~/Documents/notes.txt with text First line.” writes a new UTF-8 file. Use “Create an empty file notes.md” for a blank file.
- “Create a document on the desktop” creates a blank `.txt` file with a new name.
- “Summarize the file ~/Documents/notes.md” and “Save a short summary of our conversation on my desktop and open it” send the source text to a separate OpenClaw agent with tools disabled. Conversation notes cover the session since its start or last reset and include the current request.

Use an absolute path or a path starting with `~/` to access any location your user can open. On macOS, searching by name uses Spotlight when available. Set `FILE_EXPORT_DIR` to change the default save folder from `~/Documents/ClawSona`. The display shows the file result when the display module is on.

### Local display

Start voice mode with `uv run clawsona --display`. If you use Yandex Music,
run `uv run --extra music clawsona --display`. Open the address printed at
startup on the same device. The default is [127.0.0.1:18893](http://127.0.0.1:18893/).
If that port or the configured `CLAWSONA_DISPLAY_PORT` is busy, ClawSona
selects a free port and prints its address.

![ClawSona's local display during a spoken reply, with a saved conversation preview and the Interrupt button](docs/assets/display-preview.png)

The screen shows the clock and the voice state. With their modules enabled, it
also shows the current track or a file preview. Use **Interrupt** during a spoken
reply to stop it. The screen also lets you mute the microphone, pause or skip a
track, open the previewed file or enter fullscreen mode.
The RU / EN switch changes the interface language. The speech configuration
continues to control the languages that ClawSona recognizes and speaks.

Add `display` to `CLAWSONA_MODULES` to enable the screen on every voice launch.
If you leave the list unset, `DISPLAY_ENABLED=true` has the same effect.
Set `DISPLAY_SHOW_CAPTIONS=false` to hide both sides of the conversation on
the screen. File previews remain visible until you hide them, reset the
conversation or view another file result. The browser connects to the local
assistant. Track artwork can come from Yandex Music.

## Data and current limitations

- The microphone and default speech processing are local. Recognized requests
  are sent to the configured model; with ElevenLabs, reply text is sent there too.
- During playback, the microphone monitors for interruptions by the configured
  name. The answer stops after recognition confirms the address, then the rest
  of the question is recorded. Saying only the name, “stop”, or “cancel” opens a
  listening window without an acknowledgment. In name mode, the microphone
  filter subtracts audio that matches the assistant's playback. Install
  SpeexDSP for adaptive echo cancellation (`brew install speexdsp` on macOS
  or `sudo apt install libspeexdsp1` on Debian/Ubuntu). ClawSona detects the
  library at startup. Loud speakers, room reflections, and other voices can
  still interfere.
  With Russian TinyASR, a local detector can recognize “Стоп” before the full
  transcript is ready. ClawSona checks this command against its own speech.
  If the reply contains “стоп”, say “Подожди” or use the Interrupt button.
  `BARGE_IN_MODE=speech` interrupts on VAD without waiting for recognition and
  requires headphones. `BARGE_IN_ENABLED=false` closes the mic during playback.
- With `FOLLOW_UP_WITHOUT_NAME=true`, nearby speech may be treated as a follow-up
  while the conversation window is open. This is not speaker verification.
- Rotating logs are local. With `LOG_TRANSCRIPTS=true`, they include recognized
  text and model input. Audio is not saved during normal conversation.
- OpenClaw stores session history in its own profile. Disabling transcript logs
  does not remove that history. Clear or manage it separately in OpenClaw.
- The `files` module lets OpenClaw request local file operations. Text that the
  agent reads or summarizes goes to the configured model. New files use a new
  name or a path you choose. ClawSona keeps existing files intact.
- The generated profile disables shell commands, outgoing messages, and scheduled tasks.
- Model weights are downloaded separately and have their own terms. Read
  [third-party notices](docs/THIRD_PARTY_NOTICES.md) before redistributing them.

## Development

```bash
uv sync --frozen --all-extras
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
node --check openclaw/clawsona-tools/index.js
uv build
uv run python scripts/check_distribution.py dist
```

Unit tests use mocks and local HTTP servers. They need no API keys, models,
OpenClaw installation or physical audio devices. `doctor --check-llm` and
`doctor --check-speech` are separate, opt-in integration checks. See
[CONTRIBUTING](CONTRIBUTING.md) and [security reporting](SECURITY.md).

## License

ClawSona is licensed under [GPL-3.0-or-later](LICENSE). Dependencies, model weights
and third-party services retain their own licenses and terms; see
[THIRD_PARTY_NOTICES](docs/THIRD_PARTY_NOTICES.md).

ClawSona is an independent project built around OpenClaw, not an official
OpenClaw product or an endorsement by any model, voice or music provider.
