"""Loose fibres on the yarn: the soft halo round a crocheted toy.

Yarn is spun from short fibres and thousands of their ends stick out of it. In a photo of a real toy they blur every
outline a little, bridge the grooves between the stitches and catch the light along the edges. Without them the same
stitches look moulded from plastic.

fibres() grows them from the fabric's surface: short curved hairs, each lying along the surface with its middle lifted
off it, a few longer ones standing further out. They are drawn as thin see-through ribbons after the toy (Renderer), lit
like the yarn they come from. They are only a picture: no mesh, no GLB and no measurement knows about them.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# DENSITY: hairs per square round height; LENGTH: their mean length in round heights; WIDTH: mm; ALPHA: how opaque;
# LIFT: how steeply they leave the surface; LONG: the share of long loose ones (LONG_X times the length); MOST: at most
# this many on a toy; CLEAR: how far they stay from an eye, in round heights (a long one three times as far)
FUZZ = {"DENSITY": 11.0, "LENGTH": 0.50, "WIDTH": 0.055, "ALPHA": 0.50, "LIFT": 0.62, "LONG": 0.06, "LONG_X": 2.0,
        "MOST": 60000, "CLEAR": 0.45}
NODES = 4                       # points along a hair


def fibres(V, N, C, AO, F, row_mm, clear=None, seed=7):
    """Hairs on the triangles F of a mesh: a dict of vertex arrays (two per point of a hair) and triangle indices.
    clear: points nothing may grow over (the glass of the eyes). None when there is nowhere to grow any."""
    a, b, c = (V[F[:, i]].astype(float) for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = float(area.sum())
    if total <= 0:
        return None
    rng = np.random.default_rng(seed)
    n = int(min(FUZZ["DENSITY"] * total / row_mm ** 2, FUZZ["MOST"]))
    tri = F[np.searchsorted(np.cumsum(area), rng.uniform(0, total, n)).clip(0, len(F) - 1)]
    r1, r2 = np.sqrt(rng.uniform(size=n)), rng.uniform(size=n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)[..., None]

    def at(X):
        return (X[tri] * (w if X.ndim > 1 else w[..., 0])).sum(1)
    root, nrm = at(V.astype(float)), at(N.astype(float))
    size = np.linalg.norm(nrm, axis=1)
    ok = size > 1e-3                                # (a fold's edge may have no normal of its own)
    root, nrm, tri, w = root[ok], nrm[ok] / size[ok, None], tri[ok], w[ok]
    n = len(root)
    side = np.cross(nrm, rng.normal(size=(n, 3)))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    turn = np.cross(nrm, side)
    long = rng.uniform(size=n) < FUZZ["LONG"]
    # (no hair much longer than the rest: one alone against the backdrop is a crack in the picture)
    L = FUZZ["LENGTH"] * row_mm * np.minimum(rng.lognormal(-0.08, 0.4, n), 1.6) * np.where(long, FUZZ["LONG_X"], 1.0)
    lift = FUZZ["LIFT"] * rng.uniform(0.5, 1.5, n) * np.where(long, 1.25, 1.0)
    d = side + nrm * lift[:, None]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # it bends sideways and back towards the fabric
    bend = turn * rng.normal(0.0, 0.7, n)[:, None] - nrm * (0.9 * lift * np.where(long, 0.5, 1.0))[:, None]
    t = np.linspace(0.0, 1.0, NODES)
    P = root[:, None] + (d[:, None] * t[:, None] + 0.5 * bend[:, None] * t[:, None] ** 2) * L[:, None, None]
    T = d[:, None] + bend[:, None] * t[:, None]
    P[..., 1] = np.maximum(P[..., 1], 0.05)
    if clear is not None and len(clear):
        # (a hair across an eye is a hair on the lens, not a soft toy)
        off = FUZZ["CLEAR"] * row_mm * np.where(long, 3.0, 1.0)
        near = cKDTree(clear).query(P.reshape(-1, 3), distance_upper_bound=off.max())[0].reshape(n, NODES)
        free = (near > off[:, None]).all(axis=1)
        P, T, nrm, tri, w = P[free], T[free], nrm[free], tri[free], w[free]
        n = len(P)
    if not n:
        return None

    def two(X):
        return np.repeat(X.reshape(n * NODES, -1), 2, axis=0).astype("f4")

    def each(X):
        return two(np.repeat(X[:, None], NODES, axis=1))
    i = (np.arange(n)[:, None, None] * NODES + np.arange(NODES - 1)[None, :, None]) * 2
    quads = (i + np.array([0, 1, 3, 0, 3, 2])).reshape(-1, 3)
    along = np.tile(np.stack([np.repeat(t, 2), np.tile([-1.0, 1.0], NODES)], 1), (n, 1)).astype("f4")
    return {"P": two(P), "T": two(T), "N": each(nrm), "C": each(at(C.astype(float))), "AO": each(at(AO.astype(float))),
            "ALONG": along, "F": quads.astype("i4")}


VS = """
#version 330
uniform mat4 mvp; uniform mat4 light_mvp; uniform vec3 cam; uniform float exposure; uniform float px;
uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir; uniform sampler2D shadow_map;
in vec3 in_pos; in vec3 in_tan; in vec3 in_nrm; in vec3 in_col; in float in_ao; in vec2 in_along;
out vec4 v_col;
TONE_GLSL
void main(){
  vec3 V = normalize(cam - in_pos), T = normalize(in_tan), N = normalize(in_nrm);
  float mm = px / (mvp * vec4(in_pos, 1.0)).w;                      // pixels per mm there
  // never thinner than a pixel: what is thinner is fainter instead
  float w = FUZZ_WIDTH * mm;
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
  vec3 light = vec3(1.95, 1.91, 1.84) * dk + vec3(0.74, 0.745, 0.76) * df * mix(1.0, in_ao, 0.3)
             + vec3(0.70, 0.69, 0.67) * in_ao + vec3(0.5) * edge * max(dot(-V, rim_dir) * 0.5 + 0.5, 0.0);
  vec3 col = (alb * 1.06 + vec3(0.012)) * light;
  v_col = vec4(pow(clamp(soft_tone(col * exposure), 0.0, 1.0), vec3(1.0 / 2.2)),
               FUZZ_ALPHA * min(w, 1.0) * (1.0 - 0.7 * in_along.x * in_along.x) * mix(0.5, 1.0, in_ao));
}
"""

FS = """
#version 330
in vec4 v_col;
out vec4 frag;
void main(){ frag = v_col; }
"""
