"""Run the project's Yarnify3D smoke test and audit stitch IDs and fitted shape."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .core import validate
from .export import yarnify


def numbering(plan):
    """Global rendered stitch IDs. Magic-circle separators have no geometry."""
    parts = {}
    # The very first chain starts at ID zero. A leading magic
    # circle occupies that ID without producing a rendered stitch.
    cursor = 0
    for p in plan["pieces"]:
        strip = p["kind"] == "strip"
        cursor += int(not strip)
        rows = parts[p["name"]] = []
        for r, row in enumerate(p["rows"]):
            n = len(row["colors"]) + int(strip and r >= 2)
            rows.append(list(range(cursor, cursor + n)))
            cursor += n
    return parts


def audit(plan, points):
    parts = numbering(plan)
    expected = {i for rows in parts.values() for row in rows for i in row}
    actual = set(map(int, points))
    if expected != actual:
        raise ValueError(
            f"Yarnify IDs: {len(expected - actual)} missing, {len(actual - expected)} unexpected"
        )

    def pts(ids):
        return np.array([points[str(i)] for i in ids], float)

    def position(ref):
        name, r, s = ref
        return pts([parts[name][r - 1][s - 1]])[0]

    coords = pts(sorted(actual))
    if coords.shape != (len(expected), 3) or not np.isfinite(coords).all():
        raise ValueError("non-finite simulation")
    if not plan.get("eyes"):
        return {"stitches": len(actual), "pieces": len(parts)}
    eyes = np.array(list(map(position, plan["eyes"]["refs"])))
    # Measure in the frame of the body. The whole assembly can tip over in
    # the editor. Local girth estimates do not rely on the camera pose.
    body = parts["Body"]
    up = pts(body[-1]).mean(0) - pts(body[0]).mean(0)
    up /= np.linalg.norm(up)
    gauge = plan["gauge"][0]
    scale = gauge / (0.5 * 1.305)
    info = {
        "stitches": len(actual),
        "pieces": len(parts),
        "eye_distance_cm": float(np.linalg.norm(eyes[1] - eyes[0]) * scale),
        "eye_level_difference_mm": float(abs((eyes[1] - eyes[0]) @ up) * scale * 10),
        "height_cm": float(np.ptp(coords @ up) * scale),
        "profiles": {},
    }
    for p in plan["pieces"]:
        if "target_counts" not in p:
            continue
        diameters = []
        for row in parts[p["name"]]:
            xyz = pts(row)
            diameters.append(
                2 * np.linalg.norm(xyz - xyz.mean(0), axis=1).mean() * scale
            )
        desired = np.array(p["target_counts"]) * gauge / np.pi
        info["profiles"][p["name"]] = {
            "mean_abs_diameter_error_cm": float(np.abs(diameters - desired).mean()),
            "simulated_cm": np.round(diameters, 2).tolist(),
            "target_cm": desired.round(2).tolist(),
        }
    return info


def check(
    folder,
    prefix,
    existing=False,
    timeout=240,
    *,
    runner=None,
    points_path=None,
    variant="full",
):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if variant in ("wear", "toy"):
        from .api import subset

        plan = subset(plan, variant == "wear")
    elif variant != "full":
        raise ValueError("Unknown pattern variant")
    validate(plan)
    txt = folder / (variant + ".yarnify.txt")
    pattern = txt.read_text(encoding="utf-8")
    if pattern != yarnify(plan):
        raise ValueError("Stale export. Regenerate before rendering.")
    if not existing and points_path is None:
        runner = runner or os.getenv("YARNIFY_RUNNER")
        if not runner or not Path(runner).is_file():
            raise ValueError("Set YARNIFY_RUNNER to the local yshot.cjs script")
        parts = numbering(plan)
        eyes = (plan.get("eyes") or {}).get("refs", [])
        row = parts[eyes[0][0]][eyes[0][1] - 1] if eyes else []
        env = dict(
            os.environ,
            EXPECT=str(sum(len(row) for rows in parts.values() for row in rows)),
            HEAD=f"{row[0]}-{row[-1]}" if row else "",
            EDITOR_SHOT="1",
            STITCH_RANGES=json.dumps(
                [[rows[0][0], rows[-1][-1]] for rows in parts.values()]
            ),
            VIEWS=os.environ.get("VIEWS", "0,90,180,270,45,135,225,315"),
            POLES=os.environ.get("POLES", "1"),
            FRONT=",".join(str(parts[n][r - 1][s - 1]) for n, r, s in eyes),
            MAXWAIT=str(timeout),
            MINWAIT="65",
        )
        subprocess.run(
            ["node", runner, txt, prefix], env=env, check=True, timeout=timeout + 230
        )
    points_path = points_path or Path(str(prefix) + ".pts.json")
    points = json.loads(points_path.read_text(encoding="utf-8"))
    info = audit(plan, points)
    capture = Path(str(prefix) + ".capture.json")
    if capture.exists() and points_path == Path(str(prefix) + ".pts.json"):
        status = json.loads(capture.read_text("utf8"))
        digest = status.get("patternSha256")
        if digest is not None and digest != hashlib.sha256(pattern.encode()).hexdigest():
            raise ValueError("Editor capture belongs to a different pattern")
        xyz = np.array(list(points.values()))
        if status["count"] != len(points) or not np.allclose(
            [xyz.min(0), xyz.max(0)], [status["lo"], status["hi"]], rtol=0, atol=1e-6
        ):
            raise ValueError("Editor bounds do not match the saved frame")
        info["capture"] = status
    if plan.get("scan", {}).get("method", "").startswith("seated"):
        from .scan_feedback import measure

        info["pose"] = measure(plan, points, numbering(plan))
        if variant == "full" and (folder / "target.npz").exists():
            from .surface_compare import compare_editor

            info["surface_reference"] = compare_editor(folder, points_path)
    Path(str(prefix) + ".audit.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(json.dumps(info, ensure_ascii=False))
    return info


def tune_eyes(folder, dest, timeout):
    """Verify a baseline and optionally try one correction in an empty directory."""
    from .api import write
    from .scan_feedback import compare_eyes, fit_eyes

    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("Use an empty candidate folder")
    baseline = check(folder, folder / "check", timeout=timeout)
    if not baseline.get("capture", {}).get("settled") or not baseline.get("pose"):
        return "Skipped because the baseline is not a settled seated scan"
    if baseline["pose"]["eye_height_delta_mm"] < 2:
        return "No eye correction needed"
    plan = json.loads((folder / "plan.json").read_text("utf8"))
    points = json.loads((folder / "check.pts.json").read_text("utf8"))
    revised = fit_eyes(plan, points, numbering(plan))
    if revised is None:
        return "No better eye anchors within one stitch"
    write(revised, dest)
    candidate = check(dest, dest / "check", timeout=timeout)
    accepted = compare_eyes(baseline, candidate)
    (dest / "selection.json").write_text(json.dumps({"accepted": accepted}), "utf8")
    return "Candidate accepted" if accepted else "Keep the original pattern"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prefix")
    parser.add_argument("--variant", choices=("full", "toy", "wear"), default="full")
    parser.add_argument(
        "--existing", action="store_true", help="Measure an existing simulation"
    )
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--tune-eyes", type=Path, metavar="EMPTY_FOLDER")
    args = parser.parse_args()
    if args.tune_eyes:
        if args.existing or args.variant != "full" or args.prefix:
            parser.error(
                "Tuning requires a new full simulation with the default prefix"
            )
        print(tune_eyes(args.folder, args.tune_eyes, args.timeout))
        raise SystemExit(0)
    basename = args.prefix or ("check" if args.variant == "full" else args.variant)
    check(
        args.folder,
        args.folder / basename,
        args.existing,
        args.timeout,
        variant=args.variant,
    )
