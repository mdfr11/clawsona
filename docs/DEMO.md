# Record a live ClawSona demo

## Set up the screen

Add `search,files,display` to `CLAWSONA_MODULES` in `.env`. Add `music` to the
list if you have configured Yandex Music. Start ClawSona with the local display.

```bash
uv run clawsona --display
# With Yandex Music:
uv run --extra music clawsona --display
```

Open the address printed at startup and use the fullscreen button. Start a fresh
conversation with public sample content. Practice the interruption on the same
microphone and speakers that you will record with.

## Record a conversation

1. If music is enabled, ask “Mira, play some jazz.” Show the track and say
   “Pause the music.”
2. Ask “Mira, what's the weather like in Tbilisi today?” Follow up with
   “What about tomorrow?” so viewers can see OpenClaw use the same city.
3. Ask “Tell me a little about the history of Tbilisi.” While the reply plays,
   say “Mira, wait. Give me the short version, please.” The **Interrupt** button
   on the screen also stops a reply.
4. Say “Save a short summary of our conversation on my desktop and open it.”
   End on the document so viewers can see the saved result.

Replace Mira with your configured name. Show the real screen and record the
speaker audio. Keep the response delays or label the cuts. If you show the
terminal, keep keys, account details and private transcripts out of the recording.

The project page has example conversations and ElevenLabs voice samples. Its
display screenshot uses sample data. Link to the live recording from the README
when it is available.
