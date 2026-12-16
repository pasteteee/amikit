"""Compare a seated stitch plan to the corresponding Yarnify3D stitch centres.

All views share one rigid frame per assembly, defined by its torso and legs.
The projected footprints are stitch-centre approximations, not photographs.
"""

import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from .scan_colour_audit import measure_colours


def _unit(v):
    d = np.linalg.norm(v)
    if d < 1e-7:
        raise ValueError("Degenerate pose axis")
    return v / d


def _axis(rows):
    return _unit(np.vstack(rows[-2:]).mean(0) - np.vstack(rows[:2]).mean(0))


def _angle(v, w):
    return float(np.degrees(np.arccos(np.clip(_unit(v) @ _unit(w), -1, 1))))


def _frame(data):
    origin = np.vstack(data["Body"]).mean(0)
    y = _axis(data["Body"])
    feet = np.vstack(data["Foot L"] + data["Foot R"]).mean(0)
    x = _unit(np.cross(y, feet - origin))
    basis = np.column_stack([x, y, np.cross(x, y)])
    return {k: [(r - origin) @ basis for r in rows] for k, rows in data.items()}


def _footprint(xy, pitch, lo, size):
    mask = np.zeros(size, bool)
    mask[tuple(np.rint(xy / pitch * 4 - lo).astype(int).T)] = True
    return binary_fill_holes(distance_transform_edt(~mask) <= 3.1)


def _views(a, b, pitch):
    out = {}
    for deg in [0, 45, 90, 135, 180, 225, 270, 315, "top", "bottom"]:
        if isinstance(deg, int):
            theta = np.radians(deg)
            basis = np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0]]).T
        else:
            basis = np.array([[1, 0, 0], [0, 0, 1 if deg == "top" else -1]]).T
        u, v = a @ basis, b @ basis
        combined = np.vstack((u, v)) * 4 / pitch
        lo = np.floor(combined.min(0)) - 5
        size = np.ceil(combined.max(0) - lo + 6).astype(int)
        if size.max() > 1800:
            raise ValueError("Out-of-range stitch coordinates")
        x, y = (_footprint(c, pitch, lo, size) for c in [u, v])
        out[str(deg)] = round(float(np.sum(x & y) / np.sum(x | y)), 4)
    return out


def measure(plan, points, numbering):
    if not {"Body", "Head", "Foot L", "Foot R", "Arm L", "Arm R"} <= numbering.keys():
        return {}
    if not plan.get("eyes") or not all("surface_cm" in p for p in plan["pieces"]):
        return {}
    pitch = plan["gauge"][0]
    real = {}
    raw = {}
    for p in plan["pieces"]:
        k = p["name"]
        raw[k] = [np.asarray(r, float) for r in p["surface_cm"]]
        real[k] = [
            np.array([points[str(i)] for i in ids[-len(row) :]]) * pitch / (0.5 * 1.305)
            for ids, row in zip(numbering[k], raw[k], strict=True)
        ]
    goal, site = _frame(raw), _frame(real)

    def facial(x, refs):
        pair = np.array([x[k][i - 1][j - 1] for k, i, j in refs])
        center = np.mean([x[k][i - 1].mean(0) for k, i, j in refs], axis=0)
        direction = _unit(pair.mean(0) - center)
        return np.degrees(np.arcsin(direction[1])), pair

    # When comparing a trial adjustment the original goal must stay fixed.
    refs = plan["eyes"]["refs"]
    baseline = plan.get("scan", {}).get("eye_target_refs", refs)
    a, ea = facial(goal, baseline)
    b, eb = facial(site, refs)
    # Check both eyes against the original positions relative to the skull.
    # The silhouette contains no hardware, so two shifted eyes can otherwise
    # score perfectly just by having the right height relative to each other.
    ta = ea[:, :2] - np.vstack(goal["Head"]).mean(0)[:2]
    tb = eb[:, :2] - np.vstack(site["Head"]).mean(0)[:2]
    diff = {
        "pitch_delta_deg": round(float(b - a), 2),
        "eye_pair_rms_mm": round(
            float(np.sqrt(np.mean(np.sum((ta - tb) ** 2, axis=1))) * 10), 2
        ),
        "eye_spacing_delta_mm": round(
            float((np.linalg.norm(tb[1] - tb[0]) - np.linalg.norm(ta[1] - ta[0])) * 10),
            2,
        ),
        "eye_height_delta_mm": round(
            float(np.abs(np.diff(eb[:, 1] - ea[:, 1])[0]) * 10), 2
        ),
    }
    if "Nose" in real:

        def offset(data, eyes):
            return eyes.mean(0) - np.vstack(data["Nose"]).mean(0)

        diff["nose_drop_delta_mm"] = round(
            float((offset(site, eb) - offset(goal, ea))[1] * 10), 2
        )
    for label, data in [("target", goal), ("editor", site)]:
        diff["foot_spread_" + label + "_deg"] = round(
            _angle(_axis(data["Foot L"]), _axis(data["Foot R"])), 2
        )
    for side in "LR":
        key = "Arm " + side
        diff["wrist_" + side + "_mm"] = round(
            float(10 * np.linalg.norm(goal[key][0].mean(0) - site[key][0].mean(0))), 2
        )
        key = "Foot " + side
        diff["foot_" + side + "_deg"] = round(
            _angle(_axis(goal[key]), _axis(site[key])), 2
        )

    def cloud(data):
        return np.vstack([np.vstack(v) for v in data.values()])

    diff["projected_stitch_iou"] = _views(cloud(goal), cloud(site), pitch)
    diff["colours"] = measure_colours(plan, goal, site, pitch)
    return diff


def fit_eyes(plan, points, ids):
    """Propose a paired eye placement on the *simulated* head, one step at most.

    Return a separate plan so the original stays usable if the second simulation
    is worse. Only existing stitches can hold hardware.
    """
    from copy import deepcopy
    from itertools import product

    eyes = plan.get("eyes")
    if not eyes or len(eyes["refs"]) != 2 or any(r[0] != "Head" for r in eyes["refs"]):
        return None
    pitch = plan["gauge"][0]
    names = ("Body", "Head", "Foot L", "Foot R")
    raw = {
        p["name"]: [np.asarray(r, float) for r in p["surface_cm"]]
        for p in plan["pieces"]
        if p["name"] in names and p.get("surface_cm")
    }
    if any(k not in raw or k not in ids for k in names):
        return None
    target = np.vstack(_frame(raw)["Head"])
    scale = pitch / (0.5 * 1.305)
    cloud = {
        name: [np.asarray([points[str(i)] for i in row]) * scale for row in ids[name]]
        for name in names
    }
    actual = np.vstack(_frame(cloud)["Head"])
    refs = [
        ["Head", r, s]
        for r, row in enumerate(ids["Head"], 1)
        for s in range(1, len(row) + 1)
    ]
    old = [refs.index(r) for r in eyes["refs"]]
    baseline = plan.get("scan", {}).get("eye_target_refs", eyes["refs"])
    initial = [refs.index(r) for r in baseline]
    source = target[initial, :2] - np.mean(target, 0)[:2]
    xy = actual[:, :2] - np.mean(actual, 0)[:2]
    # Preserve the chosen face and keep the hardware out of the back of the skull.
    neighbours = [
        np.flatnonzero(
            (np.linalg.norm(target - target[i], axis=1) < 1.35 * pitch)
            & (np.linalg.norm(target - target[j], axis=1) < 1.35 * pitch)
            & (actual[:, 2] > np.median(actual[:, 2]))
        )
        for i, j in zip(old, initial, strict=True)
    ]

    def score(pos):
        error = (xy[list(pos)] - source) / pitch
        return float(np.sum(error**2) + 1.5 * (error[0, 1] - error[1, 1]) ** 2)

    proposals = [
        pair
        for pair in product(*neighbours)
        if pair[0] != pair[1]
        and np.linalg.norm(xy[pair[0]] - xy[pair[1]]) > eyes["mm"] * 0.12
    ]
    if not proposals:
        return None
    pair = min(proposals, key=score)
    if score(old) - score(pair) < 0.45:
        return None
    result = deepcopy(plan)
    result.setdefault("scan", {}).setdefault("eye_target_refs", deepcopy(eyes["refs"]))
    result["eyes"]["refs"] = [refs[i] for i in pair]
    result["eyes"]["xy_cm"] = np.vstack(raw["Head"])[list(pair), :2].round(5).tolist()
    return result


def compare_eyes(old, new):
    """Only accept a tested correction that improves eye alignment without sacrificing pose."""
    if not all(
        s.get("capture", {}).get("settled") and s.get("pose") for s in (old, new)
    ):
        return False
    a, b = old["pose"], new["pose"]
    # Allow a small amount of numerical drift between settled runs. A missing
    # metric or view cannot establish that an adjustment preserved that part.
    limits = {
        "eye_pair_rms_mm": 0.2,
        "eye_spacing_delta_mm": 0.5,
        "wrist_L_mm": 1.0,
        "wrist_R_mm": 1.0,
        "foot_L_deg": 2.0,
        "foot_R_deg": 2.0,
    }
    if "nose_drop_delta_mm" in a or "nose_drop_delta_mm" in b:
        limits["nose_drop_delta_mm"] = 0.5
    if not all(
        k in a and k in b and abs(b[k]) <= abs(a[k]) + tol for k, tol in limits.items()
    ):
        return False
    if (
        not a.get("projected_stitch_iou")
        or a["projected_stitch_iou"].keys() != b.get("projected_stitch_iou", {}).keys()
    ):
        return False
    for view, score in a.get("colours", {}).get("view_iou", {}).items():
        trial = b.get("colours", {}).get("view_iou", {}).get(view)
        if trial is None or trial + 0.02 < score:
            return False
    return (
        b["eye_height_delta_mm"] + 0.2 < a["eye_height_delta_mm"]
        and abs(b["pitch_delta_deg"]) <= max(5, abs(a["pitch_delta_deg"]))
        and all(
            v + 0.01 >= a["projected_stitch_iou"][k]
            for k, v in b["projected_stitch_iou"].items()
        )
    )
