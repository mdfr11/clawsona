# Architecture

ClawSona is the voice interface around an OpenClaw agent. The agent manages
model calls, session context and tool selection. The Python application manages
audio, activation, transcription, playback and the local tool HTTP server.

## Voice turn

1. `audio_io.py` captures mono PCM int16 at 16 kHz. `vad.py` uses the local
   Silero ONNX model shipped with faster-whisper to detect speech boundaries.
2. `orchestrator.py` retains pre-roll and records until the configured silence
   interval or utterance limit. It closes the microphone before processing.
3. `local_speech.py` transcribes through faster-whisper. Confidence, no-speech
   and repetition checks reject uncertain results. The language detector uses
   the speech span. Decoding still uses the full recording. In auto mode,
   an active conversation can favor Russian or English when the scores are
   close. Only accepted questions update the preference. It clears when the
   conversation ends.
4. `wakeword.py` checks the configured name/aliases near the start of the phrase.
   During an active follow-up window, another name is not required. This is a
   text-based activation check, not speaker recognition or a dedicated wake model.
   After activation, `music_commands.py` routes explicit short playback controls
   directly to the shared music player. These commands do not call the model.
   While music is audible, the default policy allows only short controls as
   unnamed follow-ups. Other speech needs a direct name address so song lyrics
   do not become model input. Manual pause/mute/stop restores normal follow-ups;
   playback controls preserve an existing chat deadline without starting or
   renewing one; confirmed interruptions retain their activation. Strict-name and unrestricted
   music policies can be configured separately.
   Other requests continue through OpenClaw. Playback acknowledgements preserve
   the language of an active English conversation.
5. `openclaw_client.py` sends requests to OpenClaw. It reuses the conversation
   session and sends only the latest user message with system instructions.
   `prompts.py` supplies the configured identity and voice-dialogue instructions.
6. The final OpenClaw reply is spoken through local bilingual Piper or
   `elevenlabs_tts.py`. ElevenLabs can preconnect while the model thinks; no text
   is sent for synthesis until a reply is available. An optional Piper fallback
   handles failures before playback.
7. `barge_in.py` monitors the microphone only after speech starts. The default
   name mode uses the rendered voice PCM to suppress correlated audio from the
   microphone before VAD and STT. Playback samples and capture times stay in
   memory. The listener checks the configured name and aliases and rejects
   transcripts that match the reply.
   Headphone-only speech mode confirms on VAD instead. On confirmation the
   orchestrator cancels and joins the reply task (producer and TTS), keeps the
   music speech guard active, and finishes recording the new phrase without
   losing its buffered onset. A pending transcript enters the next regular turn
   without reopening the microphone or requiring activation again. Completed
   sentences and an interruption marker enter local history; unspoken text does
   not. A system note tells OpenClaw that its full stored reply was not necessarily
   heard. With interruption disabled the mic stays closed during playback.
   Piper/Whisper workers are joined on cancellation before their state is reused.

After playback, the follow-up window opens. Rejected noise does not extend it.
A goodbye closes the window; a new-conversation command resets the agent
session identifier. Resetting a conversation does not delete saved logs/sessions.

## OpenClaw integration

`openclaw_setup.py` generates the dedicated profile, provider configuration,
workspace instructions, plugin path and local tokens. The default provider is
the official DeepSeek API. It does not modify the primary OpenClaw profile.
Re-running setup rewrites the managed profile; custom edits need to be preserved
separately. Setup takes a configuration backup before replacing an existing file.
The generated agent has an empty skill allowlist. Files, search, and music use its
registered tools directly. Automatic bootstrap creation is disabled. Setup
archives only untouched placeholders matching the installed OpenClaw templates
to `workspace/.clawsona-template-backup`; personalized files remain in place.
`LLM_MAX_TOKENS` also controls the OpenClaw model's output limit.

The application starts a gateway if the configured local address is not already
listening. On exit it terminates only a gateway it started. When using a separately
running gateway, ensure it is the intended profile before starting the application.

`openclaw/clawsona-tools/index.js` registers tools and forwards calls to
`tool_server.py` over authenticated loopback HTTP. `agent_tools.py` validates and
implements web search. `music.py` implements optional Yandex Music and a bounded track queue.
Artist playback resolves an exact artist name, filters the catalog by artist ID
and removes duplicate track IDs. Song search remains a distinct queue kind,
which may contain covers. Queue provenance is returned to the agent.
`music_playback.py` controls a private mpv process over a Unix socket in a mode-0700
temporary directory. The agent receives bounded music actions, never arbitrary
mpv commands or access to the IPC socket. Volume changes do not reload the track.
A persistent IPC observer identifies natural EOF by playlist entry and player
instance, so stale events and manual stops cannot advance another track. Queue
resolution runs outside the control lock; stop/pause remain available while the
provider responds. The queue does not repeat. Speech defaults to a short volume
fade to a configurable fraction of the selected level, then restores the latest
user level. Full speech pause remains available. Both policies preserve manual
pause/stop and share a nested, cancellation-safe speech context.
Tool results are data, not instructions. Network failures must not be reported
as successful actions. The managed profile allows session status and tools for
the selected modules. At startup, ClawSona refreshes its tool entries in the
allowlist and passes the selection to the plugin. The tool server independently
checks the same selection before handling requests.
OpenClaw selects file actions from the request and conversation context.
Its `clawsona_files` tool sends typed actions to the local tool server.
ClawSona reads UTF-8 text, finds and opens files, lists folders, and creates new files.
The display shows file results. A separate agent with all tools disabled
summarizes files and conversations in fresh sessions.

## Configuration, models and observability

- `config.py`: typed `.env` settings, configurable name and explicit name aliases.
- `modules.py`: optional feature names and the mapping to OpenClaw tools.
  `CLAWSONA_MODULES` controls which features ClawSona starts.
- `models.py`: explicit one-time downloads. Normal startup uses local models.
- `diagnostics.py`: configuration checks and opt-in live model/speech checks.
- `timing.py`: monotonic stage measurements and per-turn context. Some stages
  overlap; do not sum them to infer total latency.
- `main.py`: CLI, startup/shutdown, logging and diagnostics dispatch.

Generated credentials, models, logs and session histories are local runtime
state and excluded from source/release artifacts. Voice model cards are
downloaded alongside newly prepared Piper models; their terms are independent
of the application license.

## Testing boundaries

Tests use fake audio/model clients, temporary files and local HTTP servers.
They cover conversation state, VAD boundaries, uncertain transcription,
configuration, cancellation, provider protocols and tool authorization.
CI checks Python versions/platforms, lint, plugin syntax and package contents.
Real microphone behavior, acoustic conditions and hosted service availability
remain device/provider integration checks, not unit test guarantees.
