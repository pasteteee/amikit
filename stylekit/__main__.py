"""python -m amikit.stylekit <style> <species> out.json [--palette P] [--build OUT_DIR] [--fast]"""
from __future__ import annotations

import argparse
import subprocess
import sys

from . import build, ids
from .base import save


def main(argv=None):
    ap = argparse.ArgumentParser(prog="amikit.stylekit")
    ap.add_argument("style", help="style id or 'list'")
    ap.add_argument("species", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--palette")
    ap.add_argument("--build")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv)
    if a.style == "list":
        from . import REGISTRY
        for sid in ids():
            print(sid, ":", ", ".join(REGISTRY[sid].species))
        return
    spec = build(a.style, a.species, palette=a.palette)
    p = save(spec, a.out)
    print(p)
    if a.build:
        cmd = [sys.executable, "-m", "amikit.build", str(p), a.build] + (["--fast"] if a.fast else [])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
