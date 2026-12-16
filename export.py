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
        if kind == 0 and stitch_aspect is not None and all(k in part for k in ("AMP", "UV", "NB")):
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


def to_glb(parts, path, ao=None, decimate_stitch=False, *, high_quality=False, stitch_aspect=None,
           site_srgb=False):
    """With high_quality export linear colours and explicit dielectric glTF materials.

    ao may be Renderer.AO from the same parts in the same order, with or without floor.
    Pass Renderer.ASP to include yarn coordinates for the optional interactive shader.
    site_srgb requests the amikit-model/1 web viewer's legacy colour and picking convention.
    """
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
        shade = np.ones(n)
        if p["mat"] == 0:
            shade *= 0.72 + 0.28 * np.clip(p["H"], 0, 1)        # grooves between stitches
        if ao is not None:
            shade *= 0.35 + 0.65 * ao[off:off + n]
        off += n
        rgb = np.clip(C * shade[:, None], 0, 1)
        rgba = np.hstack([(rgb * 255).astype(np.uint8), np.full((n, 1), 255, np.uint8)])
        m = trimesh.Trimesh(vertices=V, faces=F, vertex_normals=p["N"], process=False)
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=rgba)
        m.metadata["name"] = name
        m.metadata["material"] = int(p["mat"])
        scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(path)
    return path
