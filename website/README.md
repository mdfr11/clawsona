# ClawSona project page

A static English/Russian page with no framework, hosted model calls, analytics,
remote fonts, package installation or runtime server dependency. Example dialogs
are labeled illustrations. The screen screenshot uses sample data. Audio
controls play actual ElevenLabs samples.

## Preview

From the repository root:

```bash
uv build
uv run python scripts/build_site.py
python3 -m http.server 4173 --directory website/dist --bind 127.0.0.1
```

Open `http://127.0.0.1:4173`. The build copies the static page, shared SVG assets,
public samples and the verified source release into `website/dist`. The archive
includes the Russian stop-word classifier. The build uses only public files.
Build the source release with `uv build` before building the page.

`site-config.json` points to [mdfr11/clawsona](https://github.com/mdfr11/clawsona).
When hosting a fork, change `repository_url` to your real repository URL. The GitHub link
is shown only when that value is valid; source download works independently.

## GitHub Pages

In the public repository, select **Settings → Pages → Source: GitHub Actions**.
Each push to `master` starts the **Project page** workflow (`pages.yml`).
It builds and verifies the source archive, then publishes it with the site
in `website/dist`. You can also run **Project page** manually from the
**Actions** tab. Relative URLs support project subpaths.
Keep API keys and account tokens out of the website.

## Media

`media/hello-ru.mp3` and `media/hello-en.mp3` are generated samples, not microphone
recordings. See [media provenance](media/README.md) and the
[third-party notices](../docs/THIRD_PARTY_NOTICES.md). The site does not request
microphone access. Shared artwork lives in `docs/assets`.
