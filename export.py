"""Scene meshes -> GLB (vertex colours with baked ambient occlusion and stitch-groove shading, per-material
primitives), for the browser viewer/editor."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .piece import RIB_CODE
from .toy import vertex_normals


def _smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _wound_normals(part):
    """The normals on the side the faces are wound to. The turned-up rounds of a folded cuff have them the other way
    (Toy.build: towards the one who looks at the hat), but a viewer turns those of a face seen from behind itself."""
    if getattr(part.get("inst"), "fold_from", None) is None:
        return part["N"]
    wound = vertex_normals(part["V"], part["F"])
    return np.where((np.einsum("ij,ij->i", wound, part["N"]) < 0)[:, None], -part["N"], part["N"])


# glTF material name and roughness per material code (toy.MAT; 4 = the painted glints of the eyes)
GLTF_LOOK = {0: ("Cotton", .93), 1: ("Resin", .19), 2: ("Floss", .74), 3: ("Felt", .99), 4: ("Catchlight", 1.),
             5: ("Wood", .55), 6: ("Metal", .24), 7: ("Button", .30)}


def wood_tone(part):
    """The wood's own light and dark rings at each vertex: the grain of render.py without the pores, which no mesh can
    carry."""
    x, y, z = np.asarray(part["NB"], float).T
    wide = 0.45 * np.sin(0.21 * x + 0.31 * y) + 0.25 * np.sin(0.47 * x - 0.63 * z + 1.7) + 0.6
    year = np.hypot(y + 8.0 + 3.4 * wide, 0.7 * z + 21.0 + 3.4 * wide)
    late = 0.62 * (0.5 + 0.5 * np.sin(3.1 * year))[:, None] ** 2.6
    tone = 1.05 * (1.0 - late) + late * np.array([0.76, 0.64, 0.52])
    return 1.0 + (tone - 1.0) * np.asarray(part["H"], float)[:, None]


def _linear_colours(part, ao):
    """Portable part of the studio shader. Leave light direction and exposure to the viewer."""
    c = np.clip(np.asarray(part["C"], dtype=np.float32), 0, 1)
    rgb = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    if part["mat"] == 5:
        rgb = rgb * wood_tone(part)
    eye = part.get("EYE")
    if eye:
        # The iris, when present, is already in the mesh. A plain bead has
        # a faint warm crescent underneath it in render.py.
        n = int(eye["n_dome"])
        if eye.get("iris") is None and "rho" in eye:
            uv = part["UV"][:n]
            rho = eye["rho"]
            low = np.clip(.5 - .5 * uv[:, 1] / np.maximum(np.linalg.norm(uv, axis=1), 1e-4), 0, 1)
            bead = _smoothstep(.60, .88, rho) * (1 - _smoothstep(.92, .98, rho)) * low**2.2
            rgb[:n] += bead[:, None] * np.array([.050, .026, .012])
        if ao is not None:
            rgb[:n] *= .75 + .25 * ao[:n, None]
    else:
        if ao is not None:
            # Same multi-bounce AO polynomial as the renderer. Bake only the
            # portion common to ambient, key and fill, never a fixed cast shadow.
            a = ao[:, None]
            bounce = (((2.0404 * rgb - .3324) * a - 4.7951 * rgb + .6417) * a + 2.7552 * rgb + .6903) * a
            rgb *= .52 + .48 * np.maximum(a, bounce)
        if part["mat"] == 0:
            # Mesh samples are coarser than per-pixel relief. Interpolate
            # the groove contribution gently so small stitches stay legible.
            crown = _smoothstep(.16, .78, np.asarray(part["H"], np.float32))
            cav = .60 + .40 * crown if "AMP" in part else .85 + .15 * crown
            if part.get("chenille"):
                cav = .48 + .52 * crown
            saturation = 1 - rgb / np.maximum(rgb.max(axis=1, keepdims=True), .001)
            rgb *= cav[:, None] ** (1 + .80 * saturation)
    # Normalized u16 avoids quantizing the near-black iris and dark wool
    # into the same few linear levels. VEC4 keeps 4-byte vertex alignment.
    rgba = np.full((len(rgb), 4), 65535, dtype="<u2")
    rgba[:, :3] = np.rint(np.clip(rgb, 0, 1) * 65535)
    return rgba


# fibre meshes (a brushed fringe's fans, a brushed coat's halo) carry FIBRES: one row per fibre tube
# [first vertex, rings, sides, extra vertices after the rings (end caps), 1 = always keep (a strand's root)]. The renders draw every fibre; a GLB
# for the browser would carry tens of MB of them, so the export keeps a share of the fibres, each a thicker
# three-sided tube with FIBRE_RINGS rings, one more for every FIBRE_BEND degrees it turns beyond what those show (a lock
# of curls is made of curls, not of shreds), inside FIBRE_BUDGET vertices for the whole toy.
FIBRE_BUDGET = 36000
FIBRE_RINGS, FIBRE_BEND = (4, 11), 38.0


# the curls of a boucle coat (toy._curls) are too many for a GLB and too small to thin out: they become bumps of the
# fabric under them, NUB_GAP apart (what the mesh of a piece can carry), dark between them
NUB_GAP, NUB_RADIUS, NUB_DARK = 2.1, 1.35, 0.74


def _nubbed(m, curls, shade, own=None):
    """The mesh m of a piece in boucle yarn with its curls as bumps of its own surface: (mesh, its AO or None).
    shade: the AO of the curls' vertices (the fabric's own is that of the dark under them, which counts where no curls grow,
    as on the smooth face of a sheep)."""
    F_ = np.asarray(curls["FIBRES"], np.int64)
    first, n = F_[:, 0], int(F_[0, 1] * F_[0, 2])
    P = curls["V"][first[:, None] + np.arange(n)[None]].mean(axis=1)
    tree = cKDTree(P)
    keep = np.ones(len(P), bool)
    for i, near in enumerate(tree.query_ball_point(P, NUB_GAP)):
        if keep[i]:
            keep[[j for j in near if j > i]] = False
    light = None if shade is None else shade[first[:, None] + np.arange(n)[None]].mean(axis=1)
    base = m["V"] - m["ROFF"] if "ROFF" in m else m["V"]
    N = m.get("NB", m["N"])
    d, i = cKDTree(P[keep]).query(base, k=4)
    v = P[keep][i] - base[:, None]
    flat = np.linalg.norm(v - np.einsum("ijk,ik->ij", v, N)[..., None] * N[:, None], axis=2)
    dome = np.sqrt(np.clip(1.0 - (flat / NUB_RADIUS) ** 2, 0.0, 1.0)).max(axis=1)
    dome = dome * (d[:, 0] < 2.6 * NUB_GAP)                     # (no curls grow there: under a patch, round an eye)
    there = np.clip(2.6 - d[:, 0] / NUB_GAP, 0.0, 1.0)          # (and the dark between them ends with them)
    out = {k: v for k, v in m.items() if k not in ("AMP", "ROFF", "NB")}
    out["V"] = base + N * (dome * NUB_RADIUS * 0.9)[:, None]
    out["N"] = vertex_normals(out["V"], m["F"])
    out["C"] = m["C"] * (1.0 + there * (NUB_DARK + (1.04 - NUB_DARK) * dome ** 0.7 - 1.0))[:, None]
    out["H"] = np.ones(len(base))
    if light is None:
        return out, None
    # (each curl stands in its neighbours' shade: without them the fabric is as bright as the brightest of them)
    light = np.clip(light * 0.93 / max(float(np.percentile(light, 85)), 0.2), 0.0, 1.0)
    light = light[tree.query(base)[1]]
    return out, light if own is None else own + there * (light - own)


def _curls_to_nubs(parts, ao, aspect):
    """(parts, ao, aspect) with every boucle coat turned into the bumps of the piece under it."""
    curls = {p["name"][len("fringe@"):-len("~fluff")]: k for k, p in enumerate(parts)
             if p.get("fluff") and p.get("yarn") == "teddy" and p.get("FIBRES") is not None and len(p["FIBRES"])}
    if not curls:
        return parts, ao, aspect
    ends = np.cumsum([0] + [len(p["V"]) for p in parts])
    cut = {}
    for key, a in (("ao", ao), ("aspect", aspect)):
        a = None if a is None else np.asarray(a, np.float32).reshape(-1)
        # (one slice a part, and the floor's vertices after the last part)
        cut[key] = None if a is None else [a[ends[k]:ends[k + 1]] for k in range(len(parts))] + [a[ends[-1]:]]
    out = []
    for k, p in enumerate(parts):
        c = curls.get(p["name"]) if p.get("inst") is not None else None
        if c is not None:
            p, light = _nubbed(p, parts[c], *((cut["ao"][c], cut["ao"][k]) if cut["ao"] else (None,)))
            if light is not None:
                cut["ao"][k] = light
        if k not in curls.values():
            out.append(p)
    left = [k for k in range(len(parts) + 1) if k not in curls.values()]
    return (out,) + tuple(None if cut[key] is None else np.concatenate([cut[key][k] for k in left]) for key in ("ao", "aspect"))


def _fibre_rings(part):
    """How many rings of every fibre of a part a light copy of it keeps: enough to follow its bends."""
    F_, out = np.asarray(part["FIBRES"], np.int64), np.zeros(len(part["FIBRES"]), int)
    for rings, sides in np.unique(F_[:, 1:3], axis=0):
        same = np.nonzero((F_[:, 1] == rings) & (F_[:, 2] == sides))[0]
        line = part["V"][F_[same, 0][:, None] + np.arange(rings * sides)]
        line = line.reshape(len(same), rings, sides, 3).mean(axis=2)
        step = np.diff(line, axis=1)
        step /= np.maximum(np.linalg.norm(step, axis=2, keepdims=True), 1e-9)
        turn = np.degrees(np.arccos(np.clip((step[:, 1:] * step[:, :-1]).sum(axis=2), -1.0, 1.0))).sum(axis=1)
        out[same] = np.minimum(np.clip(1 + np.ceil(turn / FIBRE_BEND), *FIBRE_RINGS), rings)
    return out


def light_fibres(parts, ao=None, aspect=None, budget=FIBRE_BUDGET):
    """(parts, ao, aspect) with every FIBRES mesh thinned for export; AO / aspect stay aligned per vertex."""
    parts, ao, aspect = _curls_to_nubs(parts, ao, aspect)
    fib = {id(p): _fibre_rings(p) for p in parts if p.get("FIBRES") is not None and len(p["FIBRES"])}
    if not fib:
        return parts, ao, aspect
    keep = min(1.0, budget / max(3 * sum(int(rings.sum()) for rings in fib.values()), 1))
    widen = float(np.clip(keep ** -0.5, 1.0, 2.4))
    ao = None if ao is None else np.asarray(ao, np.float32).reshape(-1)
    aspect = None if aspect is None else np.asarray(aspect, np.float32).reshape(-1)
    out, ao_out, asp_out, off = [], [], [], 0
    for p in parts:
        n = len(p["V"])
        sl = slice(off, off + n)
        off += n
        if p.get("FIBRES") is None or not len(p["FIBRES"]):
            out.append(p)
            if ao is not None:
                ao_out.append(ao[sl])
            if aspect is not None:
                asp_out.append(aspect[sl])
            continue
        F_ = np.asarray(p["FIBRES"], np.int64)
        rng = np.random.default_rng(7)
        always = F_[:, 4] > 0 if F_.shape[1] > 4 else np.zeros(len(F_), bool)
        pick = (rng.random(len(F_)) < keep) | always if keep < 1 else np.ones(len(F_), bool)
        Vs, Ns, Cs, Hs, Fs, Ao, As, base = [], [], [], [], [], [], [], 0
        a3 = np.linspace(0, 2 * np.pi, 3, endpoint=False)
        for (v0, rings, sides, *_), n_rings in zip(F_[pick], fib[id(p)][pick]):
            idx = v0 + np.arange(rings * sides).reshape(rings, sides)
            r_sel = np.unique(np.linspace(0, rings - 1, n_rings).round().astype(int))
            idx = idx[r_sel]
            if len(idx) < 2:
                continue
            ring = p["V"][idx]                       # (m, sides, 3)
            c = ring.mean(axis=1)
            rad = np.linalg.norm(ring - c[:, None, :], axis=2).mean(axis=1) * widen
            T = np.gradient(c, axis=0)
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            # (carried from ring to ring: a frame of its own at each would wring the tube where it bends)
            e1, v = np.empty_like(T), np.eye(3)[np.argmin(np.abs(T[0]))]
            for k, t in enumerate(T):
                v = v - t * (v @ t)
                e1[k] = v = v / max(float(np.sqrt(v @ v)), 1e-9)
            e2 = np.cross(T, e1)
            dirs = np.cos(a3)[None, :, None] * e1[:, None, :] + np.sin(a3)[None, :, None] * e2[:, None, :]
            m = len(c)
            Vs.append((c[:, None, :] + rad[:, None, None] * dirs).reshape(-1, 3))
            nrm = p["N"][idx].mean(axis=1)
            nrm = 0.5 * dirs + 0.5 * (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9))[:, None, :]
            Ns.append((nrm / np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-9)).reshape(-1, 3))
            Cs.append(np.repeat(p["C"][idx].mean(axis=1), 3, axis=0))
            Hs.append(np.repeat(np.asarray(p["H"])[idx].mean(axis=1), 3))
            if ao is not None:
                Ao.append(np.repeat(ao[sl][idx].mean(axis=1), 3))
            if aspect is not None:
                As.append(np.repeat(aspect[sl][idx].mean(axis=1), 3))
            i = np.arange(m - 1)[:, None] * 3
            j = np.arange(3)[None, :]
            a0, a1 = i + j, i + (j + 1) % 3
            Fs.append(np.concatenate([np.stack([a0, a1 + 3, a0 + 3], -1).reshape(-1, 3),
                                      np.stack([a0, a1, a1 + 3], -1).reshape(-1, 3),
                                      # (closed at its ends)
                                      [[0, 2, 1], [3 * m - 3, 3 * m - 2, 3 * m - 1]]]) + base)
            base += m * 3
        if p.get("SOLID"):                            # what the fibres stand on (a pompom's packed core)
            v0, F0 = int(p["SOLID"]), np.asarray(p["F"])
            Vs.append(p["V"][v0:]); Ns.append(p["N"][v0:]); Cs.append(p["C"][v0:]); Hs.append(np.asarray(p["H"])[v0:])
            if ao is not None:
                Ao.append(ao[sl][v0:])
            if aspect is not None:
                As.append(aspect[sl][v0:])
            Fs.append(F0[(F0 >= v0).all(axis=1)] - v0 + base)
            base += n - v0
        if not Vs:
            continue
        q = {k: v for k, v in p.items()
             if k not in ("V", "N", "C", "H", "F", "UV", "FIBRES", "AMP", "NB", "ROFF", "SOLID")}
        q.update(V=np.vstack(Vs), N=np.vstack(Ns), C=np.vstack(Cs), H=np.concatenate(Hs), F=np.vstack(Fs),
                 UV=np.zeros((base, 2)))
        out.append(q)
        if ao is not None:
            ao_out.append(np.concatenate(Ao))
        if aspect is not None:
            asp_out.append(np.concatenate(As))
    if ao is not None:
        ao_out.append(ao[off:])                       # Renderer.AO's floor vertices after the last part
    if aspect is not None:
        asp_out.append(aspect[off:])
    return (out, None if ao is None else np.concatenate(ao_out),
            None if aspect is None else np.concatenate(asp_out))


def _quality_glb(parts, path, ao, stitch_aspect, site_srgb):
    scene = trimesh.Scene()
    kinds = {}
    chenille = any(p.get("chenille", False) for p in parts)
    if ao is not None:
        ao = np.asarray(ao, dtype=np.float32).reshape(-1)
    offset = 0

    def add(part, name, kind, colours, start, end, faces, normals):
        unique = name
        suffix = 1
        while unique in kinds:
            suffix += 1
            unique = f"{name}#{suffix}"
        kinds[unique] = kind
        mesh = trimesh.Trimesh(vertices=part["V"][start:end], faces=faces - start,
                               vertex_normals=normals[start:end], process=False)
        mesh.metadata.update(name=unique, material=int(part["mat"]), **_yarn_kind(part))
        mesh.vertex_attributes["_LINEAR"] = colours[start:end]
        # Generic glTF viewers use the baked colour and normal. The studio can
        # reconstruct individual yarn plies from the actual stitch coordinates.
        # (a loose strand of yarn has no stitches: AMP < 0, toy.yarn_strand)
        if kind == 0 and stitch_aspect is not None and all(k in part for k in ("AMP", "UV", "NB")) \
                and np.max(part["AMP"], initial=0.0) > 0:
            span = slice(offset - n + start, offset - n + end)
            uv = part["UV"][start:end]
            yarn = np.column_stack((uv, part["AMP"][start:end], stitch_aspect[span]))
            mesh.vertex_attributes["_STITCH"] = yarn.astype("<f4")
            base = np.column_stack((part["NB"][start:end] * .5 + .5, part["H"][start:end]))
            mesh.vertex_attributes["_BASE"] = np.rint(np.clip(base, 0, 1) * 255).astype(np.uint8)
        scene.add_geometry(mesh, node_name=unique, geom_name=unique)

    for part in parts:
        n = len(part["V"])
        if ao is not None and offset + n > len(ao):
            raise ValueError("AO has fewer entries than the exported vertices")
        occ = None if ao is None else np.clip(ao[offset:offset + n], 0, 1)
        offset += n  # Renderer.AO may have extra floor vertices after the last part.
        rgba = _linear_colours(part, occ)
        if site_srgb:
            # amikit-model/1 viewers already linearize the colour once, and
            # expect highlights to share the parent mesh's name for picking.
            rgb = rgba[:, :3].astype(np.float32) / 65535.
            srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
            rgba = np.full((n, 4), 255, np.uint8)
            rgba[:, :3] = np.rint(np.clip(srgb, 0, 1) * 255)
        faces = np.asarray(part["F"])
        normals = _wound_normals(part)
        name = part["name"]
        dome = n if site_srgb else int((part.get("EYE") or {}).get("n_dome", n))
        if dome < n:
            # toy._eye appends separate shells for the geometric highlights.
            glint = faces[:, 0] >= dome
            add(part, name + " highlight", 4, rgba, dome, n, faces[glint], normals)
            faces = faces[~glint]
        add(part, name, int(part["mat"]), rgba, 0, dome, faces, normals)

    def finish(tree):
        # Trimesh's standard ColorVisuals converts to 8-bit. Promote our
        # custom attribute to the standard COLOR_0 after packing instead.
        materials = tree["materials"] = []
        indices = {}
        for mesh in tree["meshes"]:
            kind = kinds[mesh["name"]]
            if kind not in indices:
                label, rough = GLTF_LOOK[kind]
                mat = dict(name=label, doubleSided=True,
                           pbrMetallicRoughness=dict(metallicFactor=float(label == "Metal"), roughnessFactor=rough))
                if kind == 0 and chenille:
                    mat["name"] = "Chenille"
                    mat["pbrMetallicRoughness"]["roughnessFactor"] = 1.
                    mat["extensions"] = {"KHR_materials_sheen": {
                        "sheenColorFactor": [.085, .075, .06], "sheenRoughnessFactor": .85}}
                    if "KHR_materials_sheen" not in tree.setdefault("extensionsUsed", []):
                        tree["extensionsUsed"].append("KHR_materials_sheen")
                if kind == 4:
                    mat["emissiveFactor"] = [1., 1., 1.]
                indices[kind] = len(materials)
                materials.append(mat)
            for prim in mesh["primitives"]:
                prim["material"] = indices[kind]
                attrs = prim["attributes"]
                attrs["COLOR_0"] = attrs.pop("_LINEAR")
                tree["accessors"][attrs["COLOR_0"]]["normalized"] = True
                if "_BASE" in attrs:
                    tree["accessors"][attrs["_BASE"]]["normalized"] = True

    data = trimesh.exchange.gltf.export_glb(scene, include_normals=True, tree_postprocessor=finish)
    Path(path).write_bytes(data)
    return path


# `_YARN`, four floats a vertex: what the site's viewer needs to draw the yarn of a mesh that is no grid of crocheted
# rounds (those it reads from the mesh itself). The last one says what the others are, plus half of the groove shading
# in the colour there (a viewer that draws the strands itself takes it out again):
#   YARN_ROWS    a crochet chain (a strap, a cord, an edging's braid): the stitch along the row, the row, and a
#                stitch's width over its height;
#   YARN_TURNED  the same, worked flat: every other row shows its other side;
#   YARN_STRAND  a strand of yarn or floss: the phase of its plies (turns), the mm along it, 0.
YARN_ROWS, YARN_TURNED, YARN_STRAND = 1.0, 2.0, 3.0


def _yarn_kind(part):
    """What a crocheted mesh is made of, for the viewer: its yarn (yarns.KINDS; cotton goes without saying), which of its
    rounds, from 0, are of tall stitches standing on posts, which of those are ribbing, [round, posts] where a popcorn shows
    several, and the first round of a cuff that is turned up."""
    out, kind = {}, part.get("yarn")
    if part["mat"] == 0 and kind and kind != "cotton":
        out["yarn"] = kind
    if part.get("TALL") is not None:
        out["tall"] = [int(i) for i in part["TALL"]]
        marked = [(int(r), round(r % 1 * 16)) for r in np.unique(part["CNT"][:, 0]) if r % 1 > 0]     # (render.stitch_yarn)
        for name, found in (("popcorn", [[r, 1 + k] for r, k in marked if k < RIB_CODE]),
                            ("rib", [r for r, k in marked if k >= RIB_CODE])):
            if found:
                out[name] = found
        fold = getattr(part.get("inst"), "fold_from", None)
        if fold is not None:
            out["fold"] = int(fold)
    return out


def _groove_shade(part):
    """How light the yarn is at each vertex: grooves between stitches and between plies are darker."""
    return 0.72 + 0.28 * np.clip(part["H"], 0, 1) if part["mat"] == 0 else np.ones(len(part["V"]))


def yarn_coords(part):
    """The `_YARN` attribute of a part, or None: a crocheted piece, felt, an eye, a brushed fibre."""
    uv, amp = part.get("UV"), part.get("AMP")
    if uv is None or part.get("chenille") or part.get("CHART") is not None or part.get("FIBRES") is not None:
        return None
    uv = np.asarray(uv, float)
    if part["mat"] == 2 or (part["mat"] == 0 and amp is not None and np.min(amp) < 0):
        from .render import THREAD
        from .toy import YARN_TURN
        plies, turn = (THREAD["PLIES"], THREAD["TURN"]) if part["mat"] == 2 else (3.0, YARN_TURN / -np.asarray(amp))
        phase = (plies * uv[:, 1] + turn * uv[:, 0]) / (2 * np.pi)
        kind, coords = YARN_STRAND, [phase, uv[:, 0], np.zeros(len(uv))]
    elif part["mat"] == 0 and amp is not None and np.max(amp) > 0:
        from .render import stitch_aspect
        kind = YARN_TURNED if part.get("TURNED") else YARN_ROWS
        coords = [uv, stitch_aspect(part["V"], uv, part["F"], np.asarray(amp) > 0)]
    else:
        return None
    return np.column_stack(coords + [kind + 0.5 * _groove_shade(part)]).astype("<f4")


def to_glb(parts, path, ao=None, decimate_stitch=False, *, high_quality=False, stitch_aspect=None,
           site_srgb=False):
    """With high_quality export linear colours and explicit dielectric glTF materials.

    ao may be Renderer.AO from the same parts in the same order, with or without floor.
    Pass Renderer.ASP to include yarn coordinates for the optional interactive shader.
    site_srgb requests the amikit-model/1 web viewer's legacy colour and picking convention.
    """
    parts, ao, stitch_aspect = light_fibres(parts, ao, stitch_aspect)
    if high_quality:
        return _quality_glb(parts, path, ao, stitch_aspect, site_srgb)
    scene = trimesh.Scene()
    off = 0
    used = {}
    for p in parts:
        name = p["name"]
        k = 1
        while name in used:                    # unique node names (an eye pair, or a name that looks like "a#2")
            k += 1
            name = f"{p['name']}#{k}"
        used[name] = True
        V, F, C = p["V"], p["F"], p["C"].copy()
        n = len(V)
        shade = _groove_shade(p)
        if ao is not None:
            shade *= 0.35 + 0.65 * ao[off:off + n]
        off += n
        if p["mat"] == 5:
            C = C * wood_tone(p) ** (1 / 2.2)
        rgb = np.clip(C * shade[:, None], 0, 1)
        rgba = np.hstack([(rgb * 255).astype(np.uint8), np.full((n, 1), 255, np.uint8)])
        m = trimesh.Trimesh(vertices=V, faces=F, vertex_normals=_wound_normals(p), process=False)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=rgba)
        m.metadata["name"] = name
        m.metadata.update(material=int(p["mat"]), **_yarn_kind(p))
        coords = yarn_coords(p)
        if coords is not None:
            m.vertex_attributes["_YARN"] = coords
        scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(path)
    return path
