"""Scene meshes -> GLB (vertex colours with baked ambient occlusion and stitch-groove shading, per-material
primitives), for the browser viewer/editor."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import trimesh


def _smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _linear_colours(part, ao):
    """Portable part of the studio shader. Leave light direction and exposure to the viewer."""
    c = np.clip(np.asarray(part["C"], dtype=np.float32), 0, 1)
    rgb = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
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
# three-sided tube with at most FIBRE_RINGS rings, inside FIBRE_BUDGET vertices for the whole toy.
FIBRE_BUDGET = 36000
FIBRE_RINGS = 4


def light_fibres(parts, ao=None, aspect=None, budget=FIBRE_BUDGET):
    """(parts, ao, aspect) with every FIBRES mesh thinned for export; AO / aspect stay aligned per vertex."""
    fib = [p for p in parts if p.get("FIBRES") is not None and len(p["FIBRES"])]
    if not fib:
        return parts, ao, aspect
    est = sum(len(p["FIBRES"]) * min(FIBRE_RINGS, int(np.median(p["FIBRES"][:, 1]))) * 3 for p in fib)
    keep = min(1.0, budget / max(est, 1))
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
        pick = F_[(rng.random(len(F_)) < keep) | always] if keep < 1 else F_
        Vs, Ns, Cs, Hs, Fs, Ao, As, base = [], [], [], [], [], [], [], 0
        a3 = np.linspace(0, 2 * np.pi, 3, endpoint=False)
        for v0, rings, sides, *_ in pick:
            idx = v0 + np.arange(rings * sides).reshape(rings, sides)
            r_sel = np.unique(np.linspace(0, rings - 1, min(FIBRE_RINGS, rings)).round().astype(int))
            idx = idx[r_sel]
            if len(idx) < 2:
                continue
            ring = p["V"][idx]                       # (m, sides, 3)
            c = ring.mean(axis=1)
            rad = np.linalg.norm(ring - c[:, None, :], axis=2).mean(axis=1) * widen
            T = np.gradient(c, axis=0)
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            ref = np.where(np.abs(T[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
            e1 = np.cross(T, ref)
            e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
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
                                      np.stack([a0, a1, a1 + 3], -1).reshape(-1, 3)]) + base)
            base += m * 3
        if not Vs:
            continue
        q = {k: v for k, v in p.items() if k not in ("V", "N", "C", "H", "F", "UV", "FIBRES", "AMP", "NB", "ROFF")}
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

    def add(part, name, kind, colours, start, end, faces):
        unique = name
        suffix = 1
        while unique in kinds:
            suffix += 1
            unique = f"{name}#{suffix}"
        kinds[unique] = kind
        mesh = trimesh.Trimesh(vertices=part["V"][start:end], faces=faces - start,
                               vertex_normals=part["N"][start:end], process=False)
        mesh.metadata.update(name=unique, material=int(part["mat"]))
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
        name = part["name"]
        dome = n if site_srgb else int((part.get("EYE") or {}).get("n_dome", n))
        if dome < n:
            # toy._eye appends separate shells for the geometric highlights.
            glint = faces[:, 0] >= dome
            add(part, name + " highlight", 4, rgba, dome, n, faces[glint])
            faces = faces[~glint]
        add(part, name, int(part["mat"]), rgba, 0, dome, faces)

    def finish(tree):
        # Trimesh's standard ColorVisuals converts to 8-bit. Promote our
        # custom attribute to the standard COLOR_0 after packing instead.
        materials = tree["materials"] = []
        indices = {}
        for mesh in tree["meshes"]:
            kind = kinds[mesh["name"]]
            if kind not in indices:
                label, rough = (("Cotton", .93), ("Resin", .19), ("Floss", .74),
                                ("Felt", .99), ("Catchlight", 1.))[kind]
                mat = dict(name=label, doubleSided=True,
                           pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=rough))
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
        rgb = np.clip(C * shade[:, None], 0, 1)
        rgba = np.hstack([(rgb * 255).astype(np.uint8), np.full((n, 1), 255, np.uint8)])
        m = trimesh.Trimesh(vertices=V, faces=F, vertex_normals=p["N"], process=False)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=rgba)
        m.metadata["name"] = name
        m.metadata["material"] = int(p["mat"])
        coords = yarn_coords(p)
        if coords is not None:
            m.vertex_attributes["_YARN"] = coords
        scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(path)
    return path
