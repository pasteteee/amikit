"""Render crochet lessons for one or more verified output folders.

    python -m amikit.mesh.video out/hamster out/panda

Node needs esbuild, three and Playwright. Chrome and ffmpeg must be available.
The motion pass is shared. Each project gets its own cards and lesson.mp4.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

_RUNNER = Path(__file__).with_name("lesson") / "render.cjs"


def _environment():
    cwd = Path.cwd()
    paths = [str(cwd / "node_modules"), str(cwd.parent / "node_modules")]
    paths.extend(filter(None, os.environ.get("NODE_PATH", "").split(os.pathsep)))
    return {
        **os.environ,
        "NODE_PATH": os.pathsep.join(dict.fromkeys(paths)),
        "YARNIFY_BROWSER": os.environ.get("YARNIFY_BROWSER") or "chrome",
    }


def render(folders):
    """Render shared hand motion once and reuse it across all requested toys."""
    inputs = list(dict.fromkeys(Path(p).resolve() for p in folders))
    if not inputs:
        raise ValueError("Supply at least one verified output folder")
    for folder in inputs:
        for name in ("plan.json", "pattern.ru.md", "formed.glb"):
            if not (folder / name).is_file():
                raise ValueError(
                    f"Missing {folder / name}. Build with --verify or --points first."
                )
    if not _RUNNER.is_file():
        raise FileNotFoundError(_RUNNER)
    env = _environment()
    with tempfile.TemporaryDirectory(prefix="amikit-lesson-") as cache:
        for mode, folder in [("motion", inputs[0]), *(("pages", p) for p in inputs)]:
            try:
                subprocess.run(
                    ["node", str(_RUNNER), mode, str(folder), cache],
                    check=True,
                    env=env,
                )
            except subprocess.CalledProcessError as exc:
                raise OSError(
                    f"Lesson {mode} failed for {folder} (exit {exc.returncode})"
                ) from exc
    return [folder / "lesson.mp4" for folder in inputs]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", type=Path, nargs="+", metavar="FOLDER")
    args = parser.parse_args(argv)
    try:
        for path in render(args.folders):
            print(path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
