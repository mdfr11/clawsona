# Preparing a source release

## Local checks

```bash
uv sync --frozen --all-extras
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run pytest -q
node --check openclaw/clawsona-tools/index.js
uv build
uv run python scripts/check_distribution.py dist
```

The distribution checker verifies the plugin, CLI entrypoint, license, source files
and exclusion of environment files, runtime state, models and recordings. Review
the actual source changes too; filename checks do not replace secret scanning.
For a new version, keep `pyproject.toml` and the plugin's `package.json` version
in sync, update `uv.lock`, and build into an empty output directory. Do not
publish files from previous builds by accident.

Physical audio, recognition quality and live provider compatibility need separate
integration checks. State the tested OpenClaw version and outstanding limitations
in release notes. The **CI** workflow runs tests and checks the build.
Package publication requires a separate release step.

## Repository and project page

The public repository is [mdfr11/clawsona](https://github.com/mdfr11/clawsona).
Publish only reviewed source commits. API keys, generated OpenClaw profiles,
accounts, logs and model weights are private runtime state; the intentional
public voice samples are documented in `website/media/README.md`.

Select **Settings → Pages → Source: GitHub Actions** before the first deployment.
Each push to `master` starts the **Project page** workflow. It builds and
verifies the source archive, then publishes the archive and site together.
You can also run **Project page** manually from the **Actions** tab.
The workflow adds the repository URL to the site. The site needs no API keys,
analytics, external fonts or model connection.

For local preview, see [website/README.md](../website/README.md). The source
archive can also be unpacked independently of Git history. Check dependencies,
provider terms and model licenses before redistributing a complete installation;
see [third-party notices](THIRD_PARTY_NOTICES.md).
