"""Compile a labelled mesh into a validated stitch plan and written patterns."""

import json
from collections import Counter
from pathlib import Path

from .blocking import chart as blocking_chart
from .boundaries import _triangles, interfaces
from .chart import chart
from .core import validate
from .design import build
from .export import russian, yarnify
from .sections import Sections
from .surface import load


def subset(plan, wear):
    parts = [p for p in plan["pieces"] if (p["group"] == "wear") == wear]
    names = {p["name"] for p in parts}
    return dict(
        plan,
        pieces=parts,
        eyes=None if wear else plan["eyes"],
        embroidery=[m for m in plan["embroidery"] if m["refs"][0][0] in names],
        joins=[
            j
            for j in plan["joins"]
            if not j["preview"] and j["pairs"][0][0][0] in names
        ],
    )


def generate(
    config,
    dest,
    size=None,
    gauge=(0.5, 0.445),
    concept=None,
    *,
    expected_pattern=None,
    calibrate_from=None,
    portrait=None,
    anatomy="auto",
    surface_target=True,
):
    w, h = gauge
    if not (0.35 <= w <= 0.65 and 0.70 <= h / w <= 1.05):
        raise ValueError("Expected 3.5–6.5 mm sc width and 0.70–1.05 row/width ratio")
    if anatomy not in ("auto", "single", "seated", "seated-scarf"):
        raise ValueError("Unknown GLB anatomy")
    direct = Path(config).suffix.lower() == ".glb"
    if not direct and anatomy != "auto":
        raise ValueError("Anatomy selection requires a GLB")
    if anatomy in ("seated", "seated-scarf") and (portrait or calibrate_from):
        raise ValueError("A seated scan requires a GLB and optional front image only")
    vertex_labels = None
    if direct:
        from .scan import build as from_scan
        from .shell import BranchedSurface
        from .shell import build as from_mesh

        info = (
            json.loads(Path(portrait).read_text(encoding="utf8")) if portrait else None
        )
        height = 14 if size is None else size
        if surface_target:
            # Freeze the original surface before segmentation, pose fitting
            # or stitch quantisation. The pattern cannot write to this asset.
            from .surface_yarn import build as build_target

            build_target(config, dest, height, gauge)
        if anatomy in ("seated", "seated-scarf"):
            plan, vertex_labels = from_scan(
                config, height, gauge, concept, require_scarf=anatomy == "seated-scarf"
            )
        else:
            try:
                plan = from_mesh(config, height, gauge, calibrate_from, portrait=info)
            except BranchedSurface as exc:
                if anatomy != "auto" or portrait or calibrate_from:
                    raise
                try:
                    plan, vertex_labels = from_scan(config, height, gauge, concept)
                except ValueError as reason:
                    raise ValueError(
                        f"{exc}. Seated scan rejected: {reason}"
                    ) from reason
    else:
        if portrait:
            raise ValueError("Portrait marks require a direct GLB")
        if calibrate_from:
            raise ValueError("Calibration is available only for direct GLB input")
        xyz, rgb, labels = load(config, size)
        if {100, 101, 186} <= set(labels):
            panda = True
        elif {100, 104, 105, 149, 155} <= set(labels):
            panda = False
        else:
            raise ValueError(
                "Unknown segmentation. Expected the hamster or red panda label layout."
            )
        if concept is not None and not Path(concept).is_file():
            raise FileNotFoundError(concept)
        faces = _triangles(config, len(xyz))
        sections = Sections(xyz, faces, labels, w)
        plan = build(
            xyz,
            rgb,
            labels,
            concept,
            panda,
            gauge,
            interfaces(config, xyz, labels, faces=faces),
            sections=sections,
        )
        plan["sections"] = sections.report
    write(plan, dest, expected_pattern)
    if vertex_labels is not None:
        import numpy as np

        np.save(Path(dest) / "segments.npy", vertex_labels, allow_pickle=False)
    return plan


def solid_foundation(plan):
    """Work each magic ring, foundation chain and first strip row in one yarn.

    A multicolour scan can paint a few posts of the first row in a second
    colour (a striped scarf end). Nobody changes yarn inside a magic ring or
    a chain, so those posts take the row's main colour. Returns the number of
    recoloured posts.
    """
    changed = 0
    for p in plan["pieces"]:
        firsts = 2 if p.get("kind") == "strip" else 1
        for row in p["rows"][:firsts]:
            colors = row["colors"]
            if len(set(colors)) > 1:
                main = Counter(colors).most_common(1)[0][0]
                changed += sum(c != main for c in colors)
                row["colors"] = [main] * len(colors)
    return changed


def write(plan, dest, expected_pattern=None):
    solid_foundation(plan)
    validate(plan)
    files = {
        "pattern.ru.md": russian(plan),
        "colors.svg": chart(plan),
        "blocking.svg": blocking_chart(plan),
        "plan.json": json.dumps(plan, ensure_ascii=False, indent=1),
    }
    for label, variant in [
        ("full", plan),
        ("toy", subset(plan, False)),
        *(
            [("wear", subset(plan, True))]
            if any(p["group"] == "wear" for p in plan["pieces"])
            else []
        ),
    ]:
        validate(variant)
        files[label + ".yarnify.txt"] = yarnify(variant)
    if expected_pattern is not None and files["full.yarnify.txt"] != expected_pattern:
        raise ValueError("Saved simulation uses a different pattern")
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    for name, text in files.items():
        (dest / name).write_text(text, encoding="utf-8")
    return plan
