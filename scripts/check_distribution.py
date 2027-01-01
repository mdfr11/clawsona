"""Inspect built release archives without importing ClawSona or loading .env."""

import argparse
import configparser
import json
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

_LOCAL_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".preview",
    "build",
    "dist",
    "logs",
    "models",
    "sessions",
}
_LOCAL_SUFFIXES = (
    ".onnx",
    ".onnx.json",
    ".bin",
    ".safetensors",
    ".wav",
    ".mp3",
    ".pcm",
    ".m4a",
    ".mov",
    ".mp4",
    ".mkv",
    ".webm",
    ".whl",
    ".tar.gz",
    ".log",
    ".pyc",
    ".part",
)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_members(names):
    for name in names:
        path = PurePosixPath(name)
        public_sample = path.parts[-3:] in {
            ("website", "media", "hello-ru.mp3"),
            ("website", "media", "hello-en.mp3"),
        }
        require(
            not path.is_absolute() and ".." not in path.parts, f"Unsafe path: {name}"
        )
        require(
            not any(
                part in _LOCAL_DIRECTORIES or part.startswith(".openclaw")
                for part in path.parts
            ),
            f"Runtime state in archive: {name}",
        )
        require(
            path.name == ".env.example"
            or not (path.name == ".env" or path.name.startswith(".env.")),
            f"Private environment file in archive: {name}",
        )
        require(
            path.name not in {"yandex-auth.json", ".DS_Store"}
            and (public_sample or not path.name.endswith(_LOCAL_SUFFIXES))
            and ".log." not in path.name,
            f"Local credential or generated file in archive: {name}",
        )


def check_distribution(directory):
    wheels = list(directory.glob("clawsona-*.whl"))
    sources = list(directory.glob("clawsona-*.tar.gz"))
    require(
        len(wheels) == len(sources) == 1,
        "Expected exactly one ClawSona wheel and source archive",
    )
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        check_members(names)
        required = {
            "clawsona/main.py",
            "clawsona/__main__.py",
            "clawsona/tinyasr_stt.py",
            "clawsona/stop_word.py",
            "clawsona/stop_ru.npz",
            "clawsona/display_assets/index.html",
            "clawsona/display_assets/display.css",
            "clawsona/display_assets/display.js",
            "clawsona/display_assets/mark.svg",
            "clawsona/display_assets/icons.svg",
            "clawsona/display_assets/LUCIDE-LICENSE",
            "clawsona/openclaw_plugin/index.js",
            "clawsona/openclaw_plugin/deepseek.js",
            "clawsona/openclaw_plugin/openclaw.plugin.json",
            "clawsona/openclaw_plugin/package.json",
        }
        require(required <= names, f"Missing runtime files: {sorted(required - names)}")
        info = [n for n in names if n.endswith(".dist-info/METADATA")]
        require(len(info) == 1, "Missing or ambiguous wheel metadata")
        metadata = BytesParser().parsebytes(wheel.read(info[0]))
        require(metadata["Name"] == "clawsona", "Wrong distribution name")
        require(
            metadata["License-Expression"] == "GPL-3.0-or-later",
            "Missing license metadata",
        )
        prefix = info[0].removesuffix("METADATA")
        require(prefix + "licenses/LICENSE" in names, "License text missing from wheel")
        entrypoints = configparser.ConfigParser()
        entrypoints.read_string(wheel.read(prefix + "entry_points.txt").decode())
        require(
            dict(entrypoints["console_scripts"]) == {"clawsona": "clawsona.main:main"},
            "Expected only the clawsona CLI entrypoint",
        )
        require(
            {
                n.split("/")[0]
                for n in names
                if not n.split("/")[0].endswith(".dist-info")
            }
            == {"clawsona"},
            "Unexpected top-level package in wheel",
        )
        manifest = json.loads(
            wheel.read("clawsona/openclaw_plugin/openclaw.plugin.json")
        )
        require(manifest["id"] == "clawsona-tools", "Wrong bundled plugin ID")
        version = metadata["Version"]
    with tarfile.open(sources[0]) as source:
        names = set(source.getnames())
        check_members(names)
        root = f"clawsona-{version}/"
        for required in (
            "LICENSE",
            "README.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "uv.lock",
            ".env.example",
            "src/clawsona/main.py",
            "src/clawsona/tinyasr_stt.py",
            "src/clawsona/stop_word.py",
            "src/clawsona/stop_ru.npz",
            "openclaw/clawsona-tools/index.js",
            "openclaw/clawsona-tools/deepseek.js",
            ".github/workflows/ci.yml",
            "docs/README.ru.md",
            "docs/RELEASING.md",
            "docs/THIRD_PARTY_NOTICES.md",
            "docs/assets/cover.svg",
            "docs/assets/display-preview.png",
            "website/index.html",
            "website/media/hello-ru.mp3",
            "website/media/hello-en.mp3",
            "website/media/README.md",
        ):
            require(
                root + required in names, f"Missing source release file: {required}"
            )
    print(
        f"Verified ClawSona {version}: wheel, source, CLI, plugin, license and runtime exclusions."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("dist"))
    check_distribution(parser.parse_args().directory)
