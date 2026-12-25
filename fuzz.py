"""Loose fibres on the yarn: the soft halo round a crocheted toy.

Yarn is spun from short fibres and thousands of their ends stick out of it. In a photo of a real toy they blur every
outline a little, bridge the grooves between the stitches and catch the light along the edges. Without them the same
stitches look moulded from plastic. What kind of halo it is tells the yarns apart (yarns.py): a few short ends on
cotton, a crinkled fuzz on wool, a cloud of long fine hairs on mohair, a dense velvet nap on plush.

fibres() grows them from the fabric's surface: short curved hairs, each lying along the surface with its middle lifted
off it, a few longer ones standing further out. combed() makes the pile of a brushed coat from the strands toy._fluff
laid. They are drawn as thin see-through ribbons after the toy (Renderer), lit like the yarn they come from. They are
only a picture: no mesh, no GLB and no measurement knows about them.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# per yarn. DENSITY: hairs per square round height; LENGTH: their mean length in round heights; WIDTH: mm; ALPHA: how
# opaque; LIFT: how steeply they leave the surface; BEND: how much they crinkle; LONG: the share of long loose ones
# (LONG_X times the length); ROOT, TIP: their light down at the fabric and at the end; MOST: at most this many on a toy;
# CLEAR: how far they stay from an eye, in round heights (a long one three times as far)
FUZZ = {
    "cotton": {"DENSITY": 26.0, "LENGTH": 0.44, "WIDTH": 0.055, "ALPHA": 0.50, "LIFT": 0.75, "BEND": 0.7,
               "LONG": 0.02, "LONG_X": 1.4, "ROOT": 1.0, "TIP": 1.0, "MOST": 110000, "CLEAR": 0.45},
    "wool": {"DENSITY": 34.0, "LENGTH": 0.62, "WIDTH": 0.055, "ALPHA": 0.42, "LIFT": 0.80, "BEND": 1.3,
             "LONG": 0.10, "LONG_X": 1.8, "ROOT": 0.92, "TIP": 1.04, "MOST": 130000, "CLEAR": 0.45},
    "mohair": {"DENSITY": 72.0, "LENGTH": 1.25, "WIDTH": 0.045, "ALPHA": 0.36, "LIFT": 0.95, "BEND": 0.9,
               "LONG": 0.14, "LONG_X": 1.5, "ROOT": 0.84, "TIP": 1.06, "MOST": 220000, "CLEAR": 0.55},
    "teddy": {"DENSITY": 30.0, "LENGTH": 0.32, "WIDTH": 0.060, "ALPHA": 0.50, "LIFT": 1.00, "BEND": 1.2,
              "LONG": 0.00, "LONG_X": 1.0, "ROOT": 1.0, "TIP": 1.06, "MOST": 260000, "CLEAR": 0.30},
    "plush": {"DENSITY": 90.0, "LENGTH": 0.30, "WIDTH": 0.075, "ALPHA": 0.50, "LIFT": 2.20, "BEND": 0.5,
              "LONG": 0.00, "LONG_X": 1.0, "ROOT": 0.80, "TIP": 1.08, "MOST": 220000, "CLEAR": 0.25},
    "fur": {"DENSITY": 0.0, "WIDTH": 0.110, "ALPHA": 0.70, "ROOT": 0.68, "TIP": 1.12, "CLEAR": 0.45},
}
NODES = 4                       # points along a hair
DENSE = 60000                   # from so many hairs on they are drawn from the back to the front (Renderer._draw_hairs)
UNDER = 0.15                    # no hair grows where it is darker than this (ambient occlusion)
GREY, GREY_FROM = 0.16, 0.25    # one fibre of a black yarn lets light through: so much lighter it is than the yarn (all of it
#                                 on pure black, none from GREY_FROM on)


def fibres(V, N, C, AO, F, row_mm, kind="cotton", clear=None, seed=7):
    """Hairs on the triangles F of a mesh: a dict of vertex arrays (two per point of a hair) and triangle indices.
    AO: per vertex how open to the light it is, first of what the shader wants to know of its light. clear: points nothing
    may grow over (the glass of the eyes). None when there is nowhere to grow any."""
    look = FUZZ[kind]
    a, b, c = (V[F[:, i]].astype(float) for i in range(3))
    AO = np.asarray(AO, float).reshape(len(V), -1)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(area.sum())
    if total <= 0 or not look["DENSITY"]:
        return None
    rng = np.random.default_rng(seed)
    n = int(min(look["DENSITY"] * total / row_mm ** 2, look["MOST"]))
    tri = F[np.searchsorted(np.cumsum(area), rng.uniform(0, total, n)).clip(0, len(F) - 1)]
    r1, r2 = np.sqrt(rng.uniform(size=n)), rng.uniform(size=n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)[..., None]

    def at(X):
        return (X[tri] * (w if X.ndim > 1 else w[..., 0])).sum(1)
    root, nrm = at(V.astype(float)), at(N.astype(float))
    size = np.linalg.norm(nrm, axis=1)
    # (a fold's edge may have no normal of its own; and what no light reaches lies under a sewn-on patch: its hairs
    # would come out through it, dark scratches on a pale muzzle)
    ok = (size > 1e-3) & (at(AO)[:, 0] > UNDER)
    root, nrm, tri, w = root[ok], nrm[ok] / size[ok, None], tri[ok], w[ok]
    n = len(root)
    side = np.cross(nrm, rng.normal(size=(n, 3)))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    turn = np.cross(nrm, side)
    long = rng.uniform(size=n) < look["LONG"]
    # (no hair much longer than the rest: one alone against the backdrop is a crack in the picture)
    L = look["LENGTH"] * row_mm * np.minimum(rng.lognormal(-0.08, 0.4, n), 1.6) * np.where(long, look["LONG_X"], 1.0)
    lift = look["LIFT"] * rng.uniform(0.5, 1.5, n) * np.where(long, 1.25, 1.0)
    d = side + nrm * lift[:, None]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # it bends sideways and back towards the fabric
    bend = turn * rng.normal(0.0, look["BEND"], n)[:, None] \
        - nrm * (0.9 * np.minimum(lift, 1.0) * np.where(long, 0.5, 1.0))[:, None]
    t = np.linspace(0.0, 1.0, NODES)
    P = root[:, None] + (d[:, None] * t[:, None] + 0.5 * bend[:, None] * t[:, None] ** 2) * L[:, None, None]
    T = d[:, None] + bend[:, None] * t[:, None]
    P[..., 1] = np.maximum(P[..., 1], 0.05)
    if clear is not None and len(clear):
        # (a hair across an eye is a hair on the lens, not a soft toy)
        off = look["CLEAR"] * row_mm * np.where(long, 3.0, 1.0)
        near = cKDTree(clear).query(P.reshape(-1, 3), distance_upper_bound=off.max())[0].reshape(n, NODES)
        free = (near > off[:, None]).all(axis=1)
        P, T, nrm, tri, w = P[free], T[free], nrm[free], tri[free], w[free]
        n = len(P)
    if not n:
        return None
    C = at(C.astype(float))
    C = C + GREY * np.clip(1.0 - C.max(axis=1, keepdims=True) / GREY_FROM, 0.0, 1.0)
    return ribbons(P, T, nrm, C, at(AO), look)


def ribbons(P, T, N, C, AO, look):
    """Hairs as flat strips the shader turns to the camera: P, T (hairs, points, 3) their paths and directions, N, C, AO
    per hair the way the fabric under it faces, its colour (or one a point) and how open to the light it is."""
    n, m = P.shape[:2]
    t = np.linspace(0.0, 1.0, m)

    def two(X):
        return np.repeat(X.reshape(n * m, -1), 2, axis=0).astype("f4")

    def each(X):
        return two(np.repeat(X[:, None], m, axis=1))
    if C.ndim == 2:
        C = np.repeat(C[:, None], m, axis=1)
    # (darker where it leaves the fabric; the paler the hair, the more light the hairs round it pass on down there)
    pale = C.mean(axis=2) ** 2
    root = look["ROOT"] + (1.0 - look["ROOT"]) * 0.85 * pale
    tone = (root + (look["TIP"] - root) * t)[..., None]
    i = (np.arange(n)[:, None, None] * m + np.arange(m - 1)[None, :, None]) * 2
    quads = (i + np.array([0, 1, 3, 0, 3, 2])).reshape(-1, 3)
    along = np.tile(np.stack([np.repeat(t, 2), np.tile([-1.0, 1.0], m)], 1), (n, 1)).astype("f4")
    return {"P": two(P), "T": two(T), "N": each(N), "C": two(np.clip(C * tone, 0.0, 1.0)), "AO": each(AO),
            "ALONG": along, "LOOK": np.tile(np.array([[look["WIDTH"], look["ALPHA"]]], "f4"), (n * m * 2, 1)),
            "MID": P.mean(axis=1).astype("f4"), "PER": np.full(n, 2 * (m - 1)), "F": quads.astype("i4")}


def joined(sets):
    """Several sets of hairs as one."""
    sets = [s for s in sets if s is not None]
    if not sets:
        return None
    out = {k: np.concatenate([s[k] for s in sets]) for k in sets[0] if k != "F"}
    off = np.cumsum([0] + [len(s["P"]) for s in sets[:-1]])
    out["F"] = np.concatenate([s["F"] + o for s, o in zip(sets, off)]).astype("i4")
    return out


def combed(P, N, C, AO, each=3, seed=11, spiky=0.0, apart=0.0, locks=0.0):
    """The pile of a brushed coat or a fur yarn: toy._fluff lays one strand where a tuft of hairs grows, here is every
    tuft as `each` fine hairs that leave the fabric side by side and stray apart towards their tips. C: a colour a strand,
    or one for each of its points. spiky 0..1: more hairs, that leave the fabric up to `apart` mm from the strand and
    gather to a point at its tip (a hedgehog's spines). locks 0..1: they stay closer together."""
    if not len(P):
        return None
    rng = np.random.default_rng(seed)
    n, m = P.shape[:2]
    long = np.linalg.norm(P[:, -1] - P[:, 0], axis=1)
    t = np.linspace(0.0, 1.0, m)[None, :, None]
    gap = float(np.median(long)) * 0.10
    each = each + int(round(9 * spiky))
    Q = np.repeat(P, each, axis=0)
    k = len(Q)
    L = np.repeat(long, each)[:, None, None]
    nrm = np.repeat(N, each, axis=0)

    def aside(X):
        return X - np.einsum("ij,ij->i", X, nrm)[:, None] * nrm
    stray = (1.0 - 0.85 * spiky) * (1.0 - 0.6 * locks)
    Q = Q + stray * aside(rng.normal(0, gap, (k, 3)))[:, None]
    Q = Q + stray * (rng.normal(0, 0.16, (k, 3))[:, None] * t + rng.normal(0, 0.10, (k, 3))[:, None] * t ** 2) * L
    if spiky:
        root = aside(rng.normal(0, 1, (k, 3)))
        root *= np.sqrt(rng.uniform(0, 1, (k, 1))) / np.maximum(np.linalg.norm(root, axis=1, keepdims=True), 1e-9)
        Q = Q + spiky * apart * root[:, None] * (1.0 - t)
    # (trimmed by hand: no two hairs of a tuft are quite as long)
    Q = Q[:, :1] + (Q - Q[:, :1]) * rng.uniform(0.72, 1.12, (k, 1, 1))
    Q[..., 1] = np.maximum(Q[..., 1], 0.05)
    tone = np.repeat(rng.normal(1.0, 0.07, (n, 1)), each, axis=0) * rng.normal(1.0, 0.05, (k, 1))
    look = dict(FUZZ["fur"], WIDTH=FUZZ["fur"]["WIDTH"] * (1.0 + 0.6 * spiky))
    return ribbons(Q, np.gradient(Q, axis=1), nrm,
                   np.clip(np.repeat(C, each, axis=0) * (tone if C.ndim == 2 else tone[:, None]), 0, 1),
                   np.repeat(AO, each, axis=0), look)


VS = """
#version 330
uniform mat4 mvp; uniform mat4 light_mvp; uniform vec3 cam; uniform float exposure; uniform float px;
uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir; uniform sampler2D shadow_map;
in vec3 in_pos; in vec3 in_tan; in vec3 in_nrm; in vec3 in_col; in vec3 in_ao; in vec2 in_along; in vec2 in_look;
out vec4 v_col;
TONE_GLSL
void main(){
  vec3 V = normalize(cam - in_pos), T = normalize(in_tan), N = normalize(in_nrm);
  float mm = px / (mvp * vec4(in_pos, 1.0)).w;                      // pixels per mm there
  // never thinner than a pixel: what is thinner is fainter instead
  float w = in_look.x * mm;
  vec3 at = in_pos + normalize(cross(T, V)) * in_along.y * 0.5 * max(w, 1.0) / mm;
  gl_Position = mvp * vec4(at, 1.0);
  vec3 s = (light_mvp * vec4(in_pos + N * 0.4, 1.0)).xyz * 0.5 + 0.5;
  float lit = (s.z - 0.0015 <= textureLod(shadow_map, s.xy, 0.0).r) ? 1.0 : 0.0;
  // a hair is lit from all round: by the light that falls across it, whichever way the fabric under it faces
  float across = sqrt(max(1.0 - pow(dot(T, key_dir), 2.0), 0.0));
  float dk = max((dot(N, key_dir) + 0.55) / 1.55, 0.0) * mix(0.6, 1.0, across) * mix(0.55, 1.0, lit);
  float df = max((dot(N, fill_dir) + 0.7) / 1.7, 0.0);
  float edge = pow(1.0 - abs(dot(N, V)), 2.0);
  vec3 alb = to_lin(in_col);
  vec3 light = vec3(1.95, 1.91, 1.84) * dk + vec3(0.74, 0.745, 0.76) * df * mix(1.0, in_ao.x, 0.3)
             + vec3(0.70, 0.69, 0.67) * in_ao.x + vec3(0.5) * edge * max(dot(-V, rim_dir) * 0.5 + 0.5, 0.0)
             + FLOOR_LIGHT * max(-N.y, 0.0) * in_ao.y;
  // (and pale hair is lit through by the hair behind it: white fur has no dark side)
  light += vec3(0.62) * alb * alb * (1.0 - 0.7 * dk);
  vec3 col = (alb * 1.06 + vec3(0.012)) * light;
  v_col = vec4(pow(clamp(soft_tone(col * exposure) * at_table(in_ao.z), 0.0, 1.0), vec3(1.0 / 2.2)),
               in_look.y * min(w, 1.0) * (1.0 - 0.7 * in_along.x * in_along.x) * mix(0.5, 1.0, in_ao.x));
}
"""

FS = """
#version 330
in vec4 v_col;
out vec4 frag;
void main(){ frag = v_col; }
"""
