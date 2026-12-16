"""Compile a fused seated scan, single-piece GLB or labelled mesh into crochet instructions. Runs offline unless --verify is set."""

import argparse
from pathlib import Path

from .api import generate
from .core import validate


def main(argv=None, *, runner=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--target-only",
        action="store_true",
        help="Trace the input GLB directly into target.glb without compiling a pattern",
    )
    parser.add_argument(
        "--anatomy",
        choices=("auto", "single", "seated", "seated-scarf"),
        default="auto",
        help="Try a fused seated toy on branched GLBs, or select the anatomy explicitly",
    )
    parser.add_argument("--size", type=float, help="Overall target height in cm")
    parser.add_argument(
        "--gauge",
        type=float,
        nargs=2,
        default=(0.5, 0.445),
        metavar=("SC_CM", "ROW_CM"),
    )
    parser.add_argument(
        "--concept", type=Path, help="Front image with white background"
    )
    parser.add_argument(
        "--portrait", type=Path, help="Feature measurements from portrait_input"
    )
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument(
        "--points",
        type=Path,
        help="Reuse saved Yarnify points beside an identical full.yarnify.txt",
    )
    verify.add_argument(
        "--verify",
        action="store_true",
        help="Send the exported pattern to Yarnify3D for simulation and build model.glb",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Render lesson.mp4 after building the verified model (labelled jobs need --verify or --points)",
    )
    parser.add_argument(
        "--calibrate-from",
        type=Path,
        help="Adjust GLB row and stitch counts using a previous verification folder",
    )
    args = parser.parse_args(argv)
    direct = args.config.suffix.lower() == ".glb"
    if args.target_only:
        if not direct or args.verify or args.points or args.video:
            parser.error("--target-only requires a GLB and no simulation or video")
        from .surface_yarn import build

        info = build(
            args.config, args.output, 14 if args.size is None else args.size, args.gauge
        )
        print(
            f"target.glb   {info['posts']} surface posts, {info['exported_size_mm']} mm"
        )
        return 0
    if args.video and not (args.verify or args.points or direct):
        parser.error("--video requires --verify or --points")
    try:
        # Snapshot before generating in case we are reusing the same output directory.
        original = (
            (args.points.parent / "full.yarnify.txt").read_text(encoding="utf8")
            if args.points
            else None
        )
        plan = generate(
            args.config,
            args.output,
            args.size,
            args.gauge,
            args.concept,
            expected_pattern=original,
            calibrate_from=args.calibrate_from,
            portrait=args.portrait,
            anatomy=args.anatomy,
        )
        print(
            f"{args.output}  {len(plan['pieces'])} parts, {validate(plan)} stitches (turning chains excluded)"
        )
        if direct:
            print("target.glb   original mesh in yarn | formed.glb   assembled pattern")
        if direct and not (args.verify or args.points):
            from .model import generate as make_glb
            from .silhouette import compare

            make_glb(args.output, None, args.output / "formed.glb", form_to_mesh=True)
            result = compare(args.config, args.output, formed=True)
            print(
                f"Template overlap: front {result['front_iou']:.1%}, side {result['side_iou']:.1%}"
            )
        if args.verify or args.points:
            from .model import generate as make_glb
            from .verify import check

            check(
                args.output,
                args.output / "check",
                runner=runner,
                points_path=args.points,
            )
            make_glb(
                args.output,
                args.points or args.output / "check.pts.json",
                args.output / "model.glb",
            )
            make_glb(
                args.output,
                args.points or args.output / "check.pts.json",
                args.output / "formed.glb",
                form_to_mesh=True,
            )
            from .silhouette import compare

            compare(args.config, args.output, formed=True)
            result = compare(args.config, args.output)
            print(
                f"Silhouette overlap: front {result['front_iou']:.1%}, side {result['side_iou']:.1%}"
            )
        if plan.get("scan"):
            from .scan_audit import audit

            stats = audit(args.config, args.output / "plan.json", args.output)
            print(
                "Source to stitch surfaces: "
                + ", ".join(
                    f"{view} {values['iou']:.1%}"
                    for view, values in stats["views"].items()
                )
            )
        if args.video:
            from .video import render

            render([args.output])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
