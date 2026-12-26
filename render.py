"""Studio renderer (moderngl, OpenGL 3.3): soft key light with shadow, ambient occlusion baked per vertex from many
directions, yarn sheen and groove darkening, glossy safety eyes, a soft floor. Renders the four views used by
the concept turntables (front, 3/4, side, back).
"""
from __future__ import annotations
from contextlib import ExitStack
import numpy as np
import moderngl
from PIL import Image
from scipy.spatial import cKDTree

from .piece import RIB_CODE

VIEWS = {"front": 0.0, "34": 35.0, "side": 90.0, "back": 180.0}
# the view "card", the first look at a toy, is a shop's photo of it: it faces you, turned a little. A toy that is deep for its width
# (a loaf, a caterpillar) or stretches its legs out is turned further, up to its corner: from the front its length is lost
CARD_AZ = 15.0
DEEP, LEGS_OUT = (1.1, 1.6), (0.35, 0.45)      # (where that begins, where it is seen from its corner): how deep a toy is, and how
                                               # far it reaches in front of its upper half, its width being 1
VIEW_NAMES = (*VIEWS, "card")
# measured by calibrate.py (input grey -> rendered lit-front grey, sRGB); its inverse is applied to colours
CAL_IN = np.array([0.0, 0.05, 0.169, 0.287, 0.406, 0.525, 0.644, 0.762, 0.881, 1.0])
# (re-measured 2026-12-25 on llvmpipe, the server's backend, for the light that a bright table throws up at the toy;
# exposure 0.56. White yarn's lit front is 0.957, so it keeps its stitch shading. Another backend: cal_out_for.)
CAL_OUT = np.array([0.0, 0.082, 0.169, 0.298, 0.424, 0.549, 0.682, 0.820, 0.925, 0.957])
# the share of a colour's saturation the albedo keeps, and how much richer a yarn renders than its albedo (its holes are
# in its own colour, and yarn lights yarn, the more the paler it is): the exponent 1 + (CAL_RICH + CAL_K * m^CAL_N) * q on a
# channel's ratio q to the strongest channel m. Fitted on calibrate.CHECK
CAL_SAT = 1.0
CAL_RICH, CAL_K, CAL_N = 0.267, 0.40, 10.0
# how far a bright yarn stays under its card's colour (from CAL_LIT_AT on): room for its crowns to catch the light
CAL_LIT, CAL_LIT_AT = 0.04, (0.75, 0.94)
# black yarn is black: the palettes' black (#2f2c34) is a violet grey, a card of it under a lamp. A neutral yarn's
# strongest channel on its card -> on the toy, and the share of its tint that stays
BLACK_IN, BLACK_OUT, BLACK_TINT = (0.0, 0.06, 0.20, 0.30), (0.0, 0.055, 0.085, 0.30), 0.45
# the other materials (a pile, loose strands and hairs, floss, felt, wood, metal, glass) are lit as they were when this
# curve was measured on them: (rendered greys, CAL_SAT, CAL_RICH, CAL_K, CAL_N) and how much of what a colour is above
# 0.88 is left out
CAL_SMOOTH = (np.array([0.0, 0.078, 0.18, 0.29, 0.416, 0.537, 0.667, 0.8, 0.918, 0.957]), 0.98, 0.0, 0.65, 6.0)
CAL_WHITE = 0.12


def backend_key(gl_renderer: str) -> str:
    """The name a GL backend's calibration is kept under: every llvmpipe build is one backend (the production
    server's), a GPU is its own."""
    g = str(gl_renderer or "")
    return "llvmpipe" if "llvmpipe" in g.lower() else g


def cal_out_for(gl_renderer: str) -> np.ndarray:
    """The measured curve of this GL backend: CAL_OUT (measured on llvmpipe, what the server renders with) unless
    calibration.json beside this file has the backend's own (`python -m amikit.calibrate --write` measures and
    writes it: a GPU shades the same scene a few percent off the software renderer)."""
    import json
    from pathlib import Path
    f = Path(__file__).with_name("calibration.json")
    try:
        tab = json.loads(f.read_text(encoding="utf8")).get(backend_key(gl_renderer)) if f.is_file() else None
    except (OSError, ValueError):
        tab = None
    if tab and len(tab) == len(CAL_IN) and all(b >= a for a, b in zip(tab, tab[1:])):
        return np.asarray(tab, float)
    return CAL_OUT


def _step(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def card_azimuth(V):
    """From where the view "card" sees a toy with these points (degrees)."""
    lo, hi = V.min(0), V.max(0)
    wide, _, deep = np.maximum(hi - lo, 1e-9)
    reach = hi[2] - V[V[:, 1] >= (lo[1] + hi[1]) / 2, 2].max()
    turn = max(np.interp(deep / wide, DEEP, (0.0, 1.0)), np.interp(reach / wide, LEGS_OUT, (0.0, 1.0)))
    return CARD_AZ + (VIEWS["34"] - CARD_AZ) * float(turn)


def _spiral(n):
    """n points spread evenly over a disc of radius 1: their two coordinates."""
    k = np.arange(n) + 0.5
    r, t = np.sqrt(k / n), np.pi * (3 - 5 ** 0.5) * k
    return np.stack([r * np.cos(t), r * np.sin(t)])


def yarn_seen(C, lit=True):
    """What a stitched ball of yarn is to look like for its card's colour C (sRGB 0..1, [n x] 3): that colour, but a
    bright yarn a touch under it (CAL_LIT; lit=False: for a pile, floss, felt, a loose strand, which have no crowns) and a
    black one black (BLACK_IN)."""
    C = np.asarray(C, float)
    m = np.maximum(C.max(axis=-1, keepdims=True), 1e-4)
    seen = m - (CAL_LIT if lit else 0.0) * _step(*CAL_LIT_AT, m)
    # (how black a yarn is: 1 for the palettes' black, 0 for a mid grey and for a dark brown or green)
    grey = 1.0 - _step(0.25, 0.50, 1.0 - C.min(axis=-1, keepdims=True) / m)
    seen = np.where(m < BLACK_IN[-1], m + (np.interp(m, BLACK_IN, BLACK_OUT) - m) * grey, seen)
    black = np.clip(2.0 * (1.0 - seen / m), 0.0, 1.0) * (m < BLACK_IN[-1])
    tint = C / m
    return seen * (tint + (1.0 - BLACK_TINT) * black * (1.0 - tint))


def calibrated(C, cal_out=None, smooth=False):
    """Yarn colours (sRGB 0..1, [n x] 3) -> the albedo that renders as them: the inverse of the measured curve, taken
    at the colour's strongest channel, the other two keeping their ratio to it. Per channel, any channel above the
    curve's top was clipped while the others were not: a cream lost its red against its green and came out
    yellow-green, and so did every pale warm yarn, pink and yellow. A colour brighter than white yarn can render
    comes out as bright as it can be, in its own hue. smooth: for every material but stitched yarn (CAL_SMOOTH)."""
    cal_out = CAL_OUT if cal_out is None else np.asarray(cal_out, float)
    sat, rich, k, n = CAL_SAT, CAL_RICH, CAL_K, CAL_N
    C = np.asarray(C, float)
    if smooth:
        # (a backend that shades yarn brighter or darker does so with everything)
        cal_out = CAL_SMOOTH[0] * cal_out / np.maximum(CAL_OUT, 1e-6)
        sat, rich, k, n = CAL_SMOOTH[1:]
    else:
        C = yarn_seen(C)
    m = np.maximum(C.max(axis=-1, keepdims=True), 1e-4)
    # (yarn lit by yarn in the stitch grooves renders a colour a touch richer than its albedo: taken out here)
    C = m - (m - C) * sat
    q = np.maximum(C, 1e-6) / m
    C = m * q ** (1.0 / (1.0 + (rich + k * m ** n) * q))
    # (white is photographed a little under paper white, or the cloth's own shading drowns in the light)
    seen = m - CAL_WHITE * np.maximum(m - 0.88, 0.0) if smooth else m
    return np.clip(C * (np.interp(seen, cal_out, CAL_IN) / m), 0.0, 1.0)


_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in vec3 in_ao; in float in_h; in float in_mat;
in vec3 in_nb; in vec2 in_uv; in float in_amp; in vec2 in_asp;
in vec4 in_cnt; in float in_down; in float in_row; in vec4 in_tint; in vec3 in_shade; in float in_yarn;
flat out vec4 v_cnt; flat out float v_down; flat out float v_row; out vec4 v_tint; out vec3 v_shade; flat out float v_yarn;
out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out vec3 v_ao; out float v_h; out float v_mat; out vec4 v_ls;
out vec3 v_nb; out vec2 v_uv; out float v_amp; out vec2 v_asp;
void main(){
  v_pos=in_pos; v_nrm=in_nrm; v_col=in_col; v_ao=in_ao; v_h=in_h; v_mat=in_mat;
  v_nb=in_nb; v_uv=in_uv; v_amp=in_amp; v_asp=in_asp;
  v_cnt=in_cnt; v_down=in_down; v_row=in_row; v_tint=in_tint; v_shade=in_shade; v_yarn=in_yarn;
  v_ls = light_mvp*vec4(in_pos,1.0);
  gl_Position = mvp*vec4(in_pos,1.0);
}
"""

TONE_GLSL = """
vec3 to_lin(vec3 c){ return pow(c, vec3(2.2)); }
// Soft studio product tone curve (PBR Neutral shoulder, zero shadow toe crush): linear through shadows and
// midtones so pastel yarns and warm folds stay clean and true, with a gentle highlight roll-off above 0.72 so
// white/cream yarn keeps delicate stitch shading without clipping to chalk.
vec3 soft_tone(vec3 c){
  c = max(c, vec3(0.0));
  float peak = max(c.r, max(c.g, c.b));
  const float start = 0.72;
  if(peak <= start) return c;
  const float d = 1.0 - start;
  float newPeak = 1.0 - d * d / (peak + d - start);
  c *= newPeak / peak;
  // only what is brighter than lit white yarn (a sheen, a glint) bleaches towards white: a lit yellow or orange
  // yarn sits on the shoulder too and must keep its colour (bleached from its first step, a butter yellow's
  // blue rose from 44 to 75 of 255)
  float g = 1.0 - 1.0 / (0.14 * max(peak - newPeak - 0.5, 0.0) + 1.0);
  return mix(c, vec3(newPeak), g);
}
"""

# what the table does to the toy over it: near it the light has been thrown to and fro between the two and is warm, and where
# they meet little of it gets in. hidden: Renderer._under_vertices
TABLE_GLSL = """
vec3 at_table(float hidden){
  float blue = 1.0 - FLOOR_WARM * hidden * hidden;
  return vec3(1.0, pow(blue, 0.4), blue) * pow(vec3(max(1.0 - FLOOR_DARK * pow(hidden, FLOOR_LOW), 0.04)), FLOOR_NEARER);
}
"""

_FS = """
#version 330
uniform vec3 cam; uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir;
uniform sampler2D shadow_map; uniform float shadow_texel; uniform float exposure; uniform vec3 bg_col; uniform float floor_fade;
// the shade on the floor: the shadow of the window's light, what lies right under the toy, and how much of each colour it
// takes (Renderer._floor_maps, _shade)
uniform sampler2D floor_cast; uniform sampler2D floor_below; uniform vec2 floor_ext;
uniform mat2x3 floor_shade;
uniform float transparent; uniform vec2 floor_c; uniform float shadow_r; uniform float frame_px; uniform float px_drawn;
uniform vec4 look_a[6]; uniform vec4 look_b[6];      // per yarn (yarns.LOOK): veil, relief, ply, sheen; heather, deep
in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in vec3 v_ao; in float v_h; in float v_mat; in vec4 v_ls;
in vec3 v_nb; in vec2 v_uv; in float v_amp; in vec2 v_asp;
flat in vec4 v_cnt; flat in float v_down; flat in float v_row; in vec4 v_tint; in vec3 v_shade; flat in float v_yarn;
uniform sampler2D chart;                   // the colour of every stitch: a row per round, a texel per stitch
out vec4 frag;
STITCH_GLSL
TONE_GLSL
TABLE_GLSL
float shadow(){
  vec3 p = v_ls.xyz / v_ls.w * 0.5 + 0.5;
  if(p.x<0.0||p.x>1.0||p.y<0.0||p.y>1.0||p.z>1.0) return 1.0;
  // fade to lit towards the map's border: past it nothing is known, and a hard cut there draws a straight
  // edge across the floor (the toy itself never reaches the border)
  float edge = 1.0 - smoothstep(0.8, 0.98, max(abs(p.x*2.0-1.0), abs(p.y*2.0-1.0)));
  float s=0.0; float n=0.0;
  for(int i=-3;i<=3;i++) for(int j=-3;j<=3;j++){
    float d = texture(shadow_map, p.xy + vec2(i,j)*shadow_texel*1.6).r;
    s += (p.z - 0.0015 <= d) ? 1.0 : 0.0; n += 1.0;
  }
  return mix(1.0, s/n, edge);
}
// bump a normal by a height (mm) given per pixel (Mikkelsen 2010 surface gradient)
vec3 bump_normal(vec3 Nb, float hw){
  vec3 dpdx = dFdx(v_pos), dpdy = dFdy(v_pos);
  float dhdx = dFdx(hw), dhdy = dFdy(hw);
  vec3 r1 = cross(dpdy, Nb), r2 = cross(Nb, dpdx);
  float det = dot(dpdx, r1);
  if(abs(det) < 1e-12) return Nb;
  vec3 grad = sign(det) * (dhdx * r1 + dhdy * r2);
  return normalize(abs(det) * Nb - grad);
}
// the same with the height's change to the next pixel known (dh, mm): no pixel steps where two strands meet, and the relief's
// own amplitude, which tapers towards a pole and a rim, draws no facets. Where one looks along the fabric or two strands
// cross, a slope never turns its normal away from the light (BOUND)
vec3 bump_slope(vec3 Nb, vec2 dh){
  vec3 dpdx = dFdx(v_pos), dpdy = dFdy(v_pos);
  vec3 r1 = cross(dpdy, Nb), r2 = cross(Nb, dpdx);
  float det = dot(dpdx, r1);
  if(abs(det) < 1e-12) return Nb;
  vec3 grad = (dh.x * r1 + dh.y * r2) / det;
  return normalize(Nb - grad * inversesqrt(1.0 + STITCH_BOUND * dot(grad, grad)));
}
// loose fibres crossing each other in every direction (q in round heights): 0 none .. 1 a hair right here
float streaks(vec2 q){
  float s = 0.0;
  for(int k = 0; k < 4; k++){
    float a = 0.35 + 0.79 * float(k);
    vec2 p = vec2(cos(a) * q.x + sin(a) * q.y, cos(a) * q.y - sin(a) * q.x);
    p.y += 0.22 * vnoise(p * 1.1 + float(k) * 7.7);
    s = max(s, smoothstep(0.66, 0.96, vnoise(vec2(p.x * 1.6, p.y * 26.0) + float(k) * 13.1)));
  }
  return s;
}
// blush rubbed on yarn (rub: its colour times its strength, and its strength): a powder is half see-through - it dyes the
// strands' crowns, less the holes, and never lies on a dark or bright yarn as a pale patch (toy.rubbed)
vec3 rubbed(vec3 yarn, vec4 rub, float where){
  if(rub.a < 1e-3) return yarn;
  vec3 col = rub.rgb / rub.a;
  vec3 dyed = yarn * col / max(max(col.r, col.g), max(col.b, 1e-3));
  // (on a green or blue yarn the dye alone goes brown: there it takes more of the powder itself)
  float mx = max(max(yarn.r, yarn.g), max(yarn.b, 0.05));
  float cool = clamp(3.0 * (mx - yarn.r) / mx, 0.0, 1.0);
  float a = clamp(rub.a * where * (1.0 + RUB_MORE * cool), 0.0, 1.0);
  return mix(yarn, mix(dyed, col, mix(RUB_BODY, RUB_COOL, cool)), a);
}
void main(){
  vec3 N = normalize(v_nrm);
  vec3 V = normalize(cam - v_pos);
  float hpx = v_h;
  float yarn_var = 1.0;
  float fiber = 0.5;
  float detail = 0.0;
  float open = 1.0, furrow = 0.0;
  vec3 ycol = v_col;
  int yk = int(v_yarn + 0.5);
  vec4 ya = look_a[yk], yb = look_b[yk];
  bool plush = v_mat < 0.5 && yk == PLUSH;
  if(plush && v_amp > 0.0){
    vec3 pile = pileTexture(v_pos);
    N = pileNormal(v_pos, normalize(mix(N, v_nb, .14)), pile.x);
    yarn_var = pile.y * 1.05;
    fiber = pile.z;
    hpx = .12 + .89*v_h;
  } else if(v_amp > 0.0 && v_mat < 0.5){
    // per-pixel hand-crocheted single crochet: an arch of two plump strands of twisted plies per stitch, soft cotton fuzz,
    // every stitch a little different
    vec2 fw = fwidth(v_uv);
    // far away (a stitch under ~3 px) the relief fades to its average, so distant views neither shimmer nor
    // change brightness
    detail = 1.0 - smoothstep(0.30, 0.62, max(fw.x, fw.y));
    // near a pole (mr 6, the last rounds of a closing) a stitch's width along its round shrinks to a sliver of its
    // height: the strands, grooves and fibres crowd into a dark radial star. The fabric there is gathered, not
    // cut: the relief and its grooves soften as the stitch narrows (v_asp: its width over its height on the
    // surface and its height over a plain round's, stitch_cells), the stitches and their count stay as they are.
    // (A double crochet of a shell is as wide as any stitch, only taller: nothing is gathered there.)
    float pin = mix(STITCH_POLE, 1.0, smoothstep(STITCH_PLO, STITCH_PHI, v_asp.x * v_asp.y));
    vec2 who;
    vec3 down = mod(floor(vec3(v_down + 0.1) / vec3(1.0, 2.0, 4.0)), 2.0);
    vec2 slope;
    vec4 sy = stitch_yarn(v_uv, v_cnt, v_row < -1.5, down, v_asp, ya.z, px_drawn * max(fw.x, fw.y), who, slope, furrow);
    if(v_row > -0.5){
      // a stitch is one yarn: the strand on top here has its own stitch's colour, so a colour change runs along the
      // strands (a stitch's feet reach into the round below) and is never a blur between two mesh vertices
      float n = floor(((who.y < -0.5) ? v_cnt.y : ((who.y < 0.5) ? v_cnt.z : v_cnt.w)) + 0.1);
      vec3 cell = texelFetch(chart, ivec2(int(mod(who.x + 0.5, n)), int(v_row + who.y + 0.5)), 0).rgb;
      cell = rubbed(cell, v_tint, mix(0.72, 1.06, smoothstep(0.25, 0.80, sy.x))) * v_shade;
      ycol = mix(v_col, cell, detail);
    }
    sy = mix(vec4(0.56, 0.94, 0.5, 0.88), sy, pin);
    // (looking along the fabric one sees the strands' upper sides, and they hide the holes behind them: on the top of a head
    // and round a paw the pattern is lighter and softer than where the toy faces us)
    vec3 Nf = normalize(v_nb);
    float slant = 1.0 - dot(Nf, V) * dot(Nf, V), shut = 1.0 - STITCH_SHUT * slant * slant;
    hpx = mix(0.56, 1.0 - (1.0 - sy.x) * shut, detail);
    open = mix(0.88, 1.0 - (1.0 - sy.w) * shut, detail);
    furrow *= pin * detail;
    yarn_var = mix(0.94, sy.y * STITCH_GAIN, detail);
    fiber = sy.z;
    N = bump_slope(Nf, v_amp * STITCH_RELIEF * ya.y * pin * detail
                       * vec2(dot(slope, dFdx(v_uv)), dot(slope, dFdy(v_uv))));
  } else if(v_amp < 0.0 && v_mat < 0.5){
    // a loose strand of yarn (a fringe, a mane, a knot's wraps: toy.yarn_strand): its plies wind round it.
    // v_uv = mm along the strand, angle round it; -v_amp = its radius
    float ph = 3.0 * v_uv.y + YARN_TURN / -v_amp * v_uv.x;
    detail = 1.0 - smoothstep(0.9, 2.2, fwidth(v_uv.x) * YARN_TURN / -v_amp + 3.0 * fwidth(v_uv.y));
    float ply = pow(0.5 + 0.5 * cos(ph), 0.6);
    fiber = mix(0.5, 0.6 * vnoise(vec2(ph * 2.2, v_uv.x * 1.1)) + 0.4 * vnoise(vec2(ph * 5.3, v_uv.x * 2.9)), detail);
    hpx = mix(0.66, 0.24 + 0.76 * ply, detail);
    yarn_var = 1.10;
    N = bump_normal(N, -v_amp * detail * (0.42 * ply + 0.10 * fiber));
  } else if(v_mat > 1.5 && v_mat < 2.5){
    // embroidery floss: plies twisted round the strand (v_uv = mm along the strand, angle round it), each a soft
    // bundle of fine cotton fibres; far away the twist fades to its average
    float ph = THREAD_PLIES * v_uv.y + v_uv.x * THREAD_TURN;
    float far = 1.0 - smoothstep(0.9, 2.2, fwidth(v_uv.x * THREAD_TURN) + THREAD_PLIES * fwidth(v_uv.y));
    float tw = pow(0.5 + 0.5 * cos(ph), 0.55);
    float fl = 0.6 * vnoise(vec2(ph * 2.6, v_uv.x * 1.7)) + 0.4 * vnoise(vec2(ph * 6.1, v_uv.x * 4.3));
    hpx = mix(0.72, tw, far);
    fiber = mix(0.5, fl, far);
    N = bump_normal(N, (0.17 * tw + 0.05 * fl) * far);
  }
  bool ground = v_mat > 3.5 && v_mat < 4.5;
  if(v_mat > 2.5 && v_mat < 3.5){
    // wool felt: fibres matted every way (v_uv = mm on the sheet), a soft nap and no shine
    float px = max(fwidth(v_uv.x), fwidth(v_uv.y));
    float seen = 1.0 - smoothstep(0.10, 0.45, px);
    float cloud = vnoise(v_uv * 1.1) + 0.6 * vnoise(v_uv * 2.7 + 5.0) + 0.4 * vnoise(v_uv * 6.3 + 9.0);        // 0..2
    float hairs = 0.5 * streaks(v_uv * 0.45) + 0.5 * streaks(v_uv.yx * 0.62 + 31.0);
    fiber = mix(0.5, 0.36 * cloud + 0.35 * hairs, seen);
    yarn_var = 1.0 + 0.13 * (fiber - 0.46);
    N = bump_normal(N, (0.055 * cloud + 0.020 * hairs) * seen);
  }
  if(!ground){
    // (the wrong side of a piece is turned round to us. A strand's far side is not: it is seen edge on, or it is a thin line
    // of light in the shade and a dark one in the light)
    if(dot(v_amp > 0.0 && v_mat < 0.5 ? v_nb : v_nrm, V) < 0.0) N = -N;
    N = normalize(N - min(dot(N, V), 0.0) * V);
  }
  vec3 alb = to_lin(ycol);
  // (light goes through pale fibres: a pale yarn's strands are softly lit all round, a dark one's only where it falls)
  float pale = smoothstep(0.30, 0.85, dot(alb, vec3(0.30, 0.59, 0.11)));
  if(v_amp > 0.0 && v_mat < 0.5) N = normalize(mix(N, normalize(v_nb), PALE_SOFT * pale));
  float shd = shadow();
  // a loose fibre (toy.fibre_tubes: v_h = LOOSE): the light goes round and through it, so among thousands of them the
  // shade is soft; lit one by one they are salt and pepper
  bool loose = v_mat < 0.5 && v_amp == 0.0 && v_h > 1.5;
  bool curl = loose && v_h > 2.5;                    // (a teddy yarn's curls: plumper, closer, softer yet)
  if(loose) shd = mix(0.30, 1.0, shd);
  if(curl) yarn_var = 1.42;
  float sh = mix(0.64, 1.0, shd);     // bright studio tent softbox: airy, soft translucent shadows, never harsh black
  float ao = loose ? mix(v_ao.x, 1.0, curl ? 0.60 : 0.20) : v_ao.x;
  vec3 col;
  // studio tent: warm daylight key softbox, generous bright fill, soft rim, and an airy warm-bounce room so
  // rounded faces, bellies, and pastel yarns stay luminous and sculptural with zero muddy charcoal folds.
  vec3 keyc = vec3(1.0,0.98,0.945)*1.95; vec3 fillc = vec3(0.97,0.98,1.0)*0.76; vec3 rimc = vec3(1.0,0.98,0.94)*0.68;
  vec3 sky = vec3(0.97,0.985,1.0)*0.68; vec3 gnd = vec3(0.97,0.92,0.86)*0.76;   // bright warm cream bounce
  vec3 amb = mix(gnd, sky, N.y*0.5+0.5);
  vec3 grain = vec3(1.0);                     // (how much lighter or darker the fibre right here is)
  // soft cozy AO: defines seams and chins cleanly without turning crevices muddy charcoal
  // yarn lights yarn: in a fold the light bounces between the two walls, so a pale yarn's folds stay bright and
  // every yarn's folds go deeper in its own colour, not grey (multi-bounce occlusion, Jimenez et al. 2016). The
  // concepts show it: the shade of a cream is a richer cream (chroma up by half), never a grey one.
  vec3 mb_a = 2.0404 * alb - 0.3324, mb_b = -4.7951 * alb + 0.6417, mb_c = 2.7552 * alb + 0.6903;
  vec3 aoc = max(vec3(ao), ((ao * mb_a + mb_b) * ao + mb_c) * ao);
  vec3 ao_amb = pow(aoc, vec3(0.92));
  // the light of the room and, on what looks down on it, of the bright table
  float down = max(-mix(v_mat < 0.5 && v_amp > 0.0 ? normalize(v_nb).y : N.y, N.y, FLOOR_RELIEF), 0.0);
  vec3 around = amb*ao_amb + FLOOR_LIGHT * down * v_ao.y;
  vec3 ao_key = mix(vec3(1.0), aoc, 0.16);
  vec3 ao_fill = mix(vec3(1.0), aoc, 0.26);
  // and a cast shadow on yarn is filled by the lit yarn round it, in that yarn's colour
  vec3 shc = mix(vec3(sh), vec3(1.0), 0.45 * alb);
  if(v_mat > 4.5){
    // hardware. 5: turned wood under a satin varnish (v_nb = mm in the plank it was cut from, x along the grain),
    // 6: polished metal, 7: a button's plastic
    float dk = max((dot(N,key_dir)+0.12)/1.12, 0.0), df = max((dot(N,fill_dir)+0.6)/1.6, 0.0);
    vec3 H = normalize(key_dir + V), R = reflect(-V, N);
    float fr = pow(1.0 - max(dot(N,V), 0.0), 5.0), nh = max(dot(N,H), 0.0);
    // (what the piece mirrors: the bright tent above, the table below, a dark line where they meet)
    vec3 room = mix(gnd*0.95, sky*1.55, smoothstep(-0.10, 0.45, R.y)) * (0.42 + 0.58*smoothstep(0.02, 0.22, abs(R.y - 0.03)));
    vec3 body = alb;
    if(v_mat < 5.5){
      vec3 q = v_nb;
      float wide = vnoise(vec2(q.x * 0.045, q.y * 0.11)) + 0.35 * vnoise(vec2(q.x * 0.13, q.z * 0.4) + 7.0);
      float year = length(q.yz * vec2(1.0, 0.7) + vec2(8.0, 21.0) + 3.4 * wide);
      float late = pow(0.5 + 0.5 * sin(year * 3.1), 2.6);
      float pores = vnoise(vec2(q.x * 0.55, (q.y + 1.7 * q.z) * 9.0));
      // (v_h = how much of the grain shows: a trace of it through a coat of paint, toy.wood_grain)
      body *= mix(vec3(1.0), mix(vec3(1.05), vec3(0.76, 0.64, 0.52), 0.62 * late) * (0.92 + 0.16 * pores), v_h);
    }
    if(v_mat > 5.5 && v_mat < 6.5){
      col = room * 1.45 * mix(alb * 1.10, vec3(1.0), fr) * mix(0.45, 1.0, ao)
          + keyc * (1.7 * smoothstep(0.90, 0.985, dot(R, key_dir)) + 0.35 * pow(nh, 24.0)) * mix(alb, vec3(1.0), 0.35) * sh;
    } else {
      col = body * 1.16 * (keyc*dk*shc*ao_key + fillc*df*ao_fill + around);
      float gloss = v_mat < 5.5 ? 0.0 : 1.0;
      col += vec3(1.0,0.99,0.97) * keyc * mix(0.075 * pow(nh, 18.0), 0.40 * pow(nh, 90.0) + 0.05 * pow(nh, 12.0), gloss) * sh;
      col += room * (mix(0.012, 0.030, gloss) + mix(0.12, 0.30, gloss) * fr) * mix(1.0, ao, 0.6);
    }
  } else if(v_mat < 0.5 || v_mat > 2.5){
    // soft milk-cotton amigurumi yarn: plump rounded bead stitches with warm self-scattered crevices (richer yarn
    // colour inside stitch grooves, never dark grey/black pits) and generous subsurface-like diffuse wrap.
    // (the light of the stitches, and of the other soft things: a pile, a loose strand, felt, the table)
    bool knit = v_amp > 0.0 && v_mat < 0.5 && !plush;
    // (black yarn lets no light through: hard shade between its strands, and what one sees of it is the gloss of its crowns)
    float ink = knit ? 1.0 - smoothstep(0.012, 0.050, dot(alb, vec3(0.30, 0.59, 0.11))) : 0.0;
    float cav_lo = knit ? mix(STITCH_CAV, PALE_CAV, pale) : ((v_amp > 0.0) ? CLOTH_CAV : ((v_amp < 0.0) ? 0.55 : 0.85));
    float up = knit ? smoothstep(STITCH_CAVLO, STITCH_CAVHI, hpx) : smoothstep(CLOTH_CAVLO, CLOTH_CAVHI, hpx);
    float cav = (v_mat < 0.5) ? mix(cav_lo, 1.0, up) * open : 1.0;
    cav *= 1.0 - STITCH_INK * mix(1.0, PALE_INK, pale) * furrow;
    float mx = max(max(alb.r, alb.g), max(alb.b, 1e-3));
    vec3 sat_w = 1.0 - alb / mx;
    // (yarn lights yarn here too: a hole in white fabric is a soft light shade, in dark fabric a dark one; and the
    // shade between the strands of a cream is a richer cream, or a pale muzzle looks grubby)
    float rich = knit ? STITCH_RICH * (1.0 + PALE_RICH * pale) : CLOTH_RICH * (1.0 + pale);
    float bounce = knit ? mix(STITCH_BOUNCE, PALE_BOUNCE, pale) : mix(CLOTH_BOUNCE, CLOTH_GLOW, pale);
    vec3 cavc = mix(pow(vec3(cav), vec3(1.0) + rich * sat_w), max(vec3(cav), ((cav * mb_a + mb_b) * cav + mb_c) * cav), bounce);
    if(v_amp > 0.0) cavc *= mix(knit ? mix(WARM_DARK, WARM_PALE, pale) : WARM_DARK, vec3(1.0), smoothstep(0.15, 0.95, cav));
    cavc = pow(cavc, vec3(1.0 + BLACK_DEEP * ink));
    // subtle warm interreflection in shaded folds (keeps creases clean yarn chroma rather than muddy grey)
    vec3 ao_chroma = pow(vec3(mix(0.70, 1.0, pow(ao, 0.92))), 0.45 * sat_w);
    float wrap = knit ? mix(STITCH_WRAP, PALE_WRAP, pale) : mix(plush ? .35 : CLOTH_WRAP, CLOTH_WIDE, pale);
    wrap = mix(wrap, BLACK_WRAP, ink);
    float dk = max((dot(N,key_dir)+wrap)/(1.0+wrap), 0.0);
    float edge = 1.0;
    if(knit){
      // (where the fabric itself turns away from the light no strand's edge catches it, the toy is in its way: under a white
      // belly those edges were silver wires)
      float faces = dot(normalize(v_nb), key_dir);
      edge = smoothstep(-0.25, 0.35, faces);
      dk = mix(min(dk, max((faces+wrap)/(1.0+wrap), 0.0)), dk, edge);
      edge = mix(0.35, 1.0, edge);
    }
    float df = max((dot(N,fill_dir)+0.68)/1.68, 0.0);
    float ndv = max(dot(N,V), 0.0);
    float crown = (v_mat < 0.5) ? smoothstep(0.32, 0.88, hpx) : 1.0;
    vec3 yalb = alb * yarn_var;
    // (its fibres' tones differ, on a lit crown too, the darker the richer, but none is a black speck; a pale yarn's all lie
    // in the light)
    if(knit)
      grain = pow(vec3(1.0 + STITCH_GRAIN * mix(mix(1.0, PALE_GRAIN, pale), BLACK_GRAIN, ink) * (fiber - 0.5)
                             / (1.0 + 3.0 * abs(fiber - 0.5))),
                  1.0 + STITCH_RICH * sat_w);
    else yalb *= 1.0 + 0.076 * (fiber - 0.5);
    // (the fibres of a wool took the dye unevenly; between the hairs of a long pile it is darker)
    if(v_mat < 0.5) yalb *= (1.0 + yb.x * (vnoise(v_uv * vec2(5.3, 9.1)) + vnoise(v_uv * vec2(17.0, 6.7)) - 1.0)) * yb.y;
    vec3 light = keyc*dk*shc*ao_key + fillc*df*ao_fill + around;
    col = yalb * light * cavc * ao_chroma;
    // soft plush fuzz halo: loose cotton fibres catch the studio tent light at grazing angles (warm lifted yarn
    // tint, zero plastic glare)
    float fres = pow(1.0 - ndv, 2.2);
    vec3 fuzz_col = yalb * 1.16 + vec3(0.075, 0.068, 0.056);
    float lit = 0.46 + 0.54 * dk * sh;
    float room_up = (v_amp > 0.0) ? 1.0 - 0.65 * pale : 1.0;
    if(!loose) col += fuzz_col * fres * room_up * edge * (0.34 + 0.10 * fiber) * (0.42 + 0.58 * crown) * ao_amb * lit;
    float rim = pow(max(dot(-V, rim_dir)*0.5+0.5, 0.0), 1.4) * pow(1.0 - ndv, 2.3);
    col += fuzz_col * rim * rimc * 0.44 * edge * ao;
    // subtle broad cotton sheen on stitch crowns facing the key
    vec3 H = normalize(key_dir + V);
    float nh = max(dot(N,H), 0.0);
    vec3 shine = keyc * crown * sh * ao_key;
    col += yalb * shine * (knit ? STITCH_SHEEN : CLOTH_SHEEN) * (v_amp > 0.0 ? ya.w : 1.0) * pow(nh, 5.0);
    col += shine * BLACK_GLOSS * ink * (0.3 + 1.4 * fiber) * pow(nh, BLACK_TIGHT);
    if(plush) col += fuzz_col * fres * .32 * lit * ao_amb;
    else if(knit && ya.x > 0.0){
      // the yarn's loose fibres lie over the stitches: a thin veil, lit like the plain surface, that softens the grooves
      // and closes over them where one looks along the fabric
      vec3 Nb = normalize(v_nb); if(dot(Nb,V) < 0.0) Nb = -Nb;
      vec2 fq = vec2(v_uv.x * v_asp.x, v_uv.y);
      float fpx = max(max(fwidth(fq.x), fwidth(fq.y)), 1e-4);
      float hair = mix(0.42, streaks(fq), 1.0 - smoothstep(0.012, 0.045, fpx));
      // (on a pale yarn the grooves are light already: the same veil would close them)
      float veil = 1.0 - pow(1.0 - min(ya.x * (1.0 - 0.60 * pale) * (0.45 + 1.3 * hair), 0.97), 1.0 / max(dot(Nb,V), 0.30));
      float bk = max((dot(Nb,key_dir)+0.5)/1.5, 0.0), bf = max((dot(Nb,fill_dir)+0.68)/1.68, 0.0);
      vec3 soft = keyc*bk*shc*ao_key + fillc*bf*ao_fill + around;
      // (and what light comes out of them has gone through a few: a richer shade of the yarn's own colour)
      vec3 through = pow(alb / mx, vec3(VEIL_RICH * (1.0 - pale)));
      col = mix(col, (yalb * through * (1.0 - 0.10 * pale) + vec3(0.003)) * soft, veil);
    }
  } else if(v_mat < 1.5 && v_amp > 1.5){
    // a catchlight's own mesh (toy._eye, for viewers without this shader): here the lens draws it
    discard;
  } else if(v_mat < 1.5 && v_amp > 0.0){
    // a safety eye's lens (toy._eye): a deep velvet-black pupil, a thin warm ring of iris that glows in its lower
    // half (a glass dome throws the key light down through itself), a fine dark limbus at the very rim.
    // v_uv = the gaze plane (0 at the pupil's centre, 1 at the nearest rim), v_amp = the pupil's share.
    float er = length(v_uv);
    float pw = max(fwidth(er), 0.004);
    vec3 iris_c = to_lin(v_nb);                                // (the ring shows its card colour: EYE_RING)
    float has_iris = step(v_amp, 0.995);
    float rho = v_col.r;
    float ring = smoothstep(v_amp - pw, v_amp + pw + 0.015, er) * (1.0 - smoothstep(0.955, 0.975, rho)) * has_iris;
    float ang = atan(v_uv.y, v_uv.x);
    float low = clamp(0.5 - 0.5 * v_uv.y / max(er, 1e-4), 0.0, 1.0);            // 1 at the bottom of the ring
    float fib = 0.93 + 0.14 * vnoise(vec2(ang * 16.0, er * 5.0));
    float limb = 1.0 - 0.70 * smoothstep(0.84, 0.965, rho);
    float inner = 0.45 + 0.55 * smoothstep(v_amp, v_amp + 0.16, er);            // the pupil's soft shadow on the ring
    // dark glass (toy.EYE_RING): the ring stays a shade under its colour and only lifts a little at the bottom,
    // so the eye is one deep bead; a bright glowing ring round the pupil reads as a startled, vacant stare
    // (darker under the upper lid, lit from inside at the bottom: that is what makes glass look deep)
    float glow = 0.80 + 0.50 * pow(low, 1.3);
    // (glass deepens a colour as it darkens it: the ring keeps its chroma, EYE_RING_SAT, or it turns to grey mud)
    vec3 iris_s = max(mix(vec3(dot(iris_c, vec3(0.3, 0.59, 0.11))), iris_c, 1.10), vec3(0.0));
    vec3 ring_c = iris_s * fib * limb * inner * glow * vec3(1.04, 1.0, 0.94);
    vec3 base = mix(vec3(0.0030, 0.0019, 0.0014), ring_c, ring);
    float dk = max(dot(N,key_dir),0.0);
    col = base * (keyc * (0.36 + 0.30 * dk) * mix(0.8, 1.0, sh) + amb * 0.9) * mix(0.75, 1.0, ao);
    vec3 R = reflect(-V, N);
    float fr = pow(1.0-max(dot(N,V),0.0),5.0);
    // with drawn catchlights the lens mirrors the room only softly (a third glint beside the two reads as noise);
    // without them the key soft box is its catchlight
    float rk = max(dot(R,key_dir),0.0);
    float drawn = step(0.001, v_h);
    float spec = (1.0 - drawn) * (smoothstep(0.978, 0.991, rk)*5.8*sh + pow(rk, 46.0)*0.38*sh);
    vec3 room = mix(gnd*1.1, sky*1.45, smoothstep(-0.15, 0.35, R.y)) * (0.58 + 0.42*smoothstep(0.0, 0.12, abs(R.y)));
    // (the room in the glass only toward the rim: a flat veil over the whole lens turns the black pupil grey)
    col += vec3(1.0,0.99,0.97)*spec + room*(0.001 + 0.24*fr)*mix(1.0, ao, 0.45);
    // the table the toy sits on, dim in the lower part of the dome: its far edge is a clear line across the glass, and
    // that line is what tells polished glass from black paint. It is lighter and warmer towards the toy's feet; over it
    // the room is black, but for a second window far off on the other side
    float inside = (1.0 - smoothstep(0.93, 0.985, rho)) * (1.0 - 0.72 * ring);
    float table = 1.0 - smoothstep(GLASS_TABLE - 0.03, GLASS_TABLE + 0.03, R.y);
    col += gnd * vec3(1.0, 0.82, 0.67) * mix(GLASS_FAR, GLASS_NEAR, smoothstep(-GLASS_TABLE, 0.95, -R.y)) * table * inside;
    float pane2 = smoothstep(0.38, 0.80, er) * (1.0 - smoothstep(0.82, 0.90, er))
                  * smoothstep(-0.02, 0.10, ang) * (1.0 - smoothstep(0.72, 1.05, ang));
    col += vec3(0.86, 0.97, 1.14) * GLASS_PANE * pane2 * inside;
    // (the bead is brown glass: where it is thin, at its rim, the light comes through)
    float thin = smoothstep(0.74, 0.93, rho) * (1.0 - smoothstep(0.95, 0.995, rho));
    col += vec3(1.0, 0.36, 0.17) * GLASS_BROWN * (1.0 - has_iris) * thin * (0.60 + 0.40 * low);
    // the bead's moulded edge catches the light under it, on the side of the window
    float edge = smoothstep(0.90, 0.945, rho) * (1.0 - smoothstep(0.975, 0.998, rho));
    float below = max(dot(normalize(v_uv + vec2(1e-5)), vec2(-0.62, -0.78)), 0.0);
    col += vec3(1.0, 0.98, 0.95) * 0.22 * edge * pow(below, 3.0) * mix(0.35, 1.0, ao);
    if(drawn > 0.5){
      // the catchlight: the window in the glass, an upright oval that follows the rim, brightest at its outer upper side,
      // with the faintest glow round it (v_h: its radius in the picture, + 1 when a second small one lies opposite)
      float g_r = fract(v_h);
      vec2 g = v_uv - vec2(EYE_GLINT_U, EYE_GLINT_V);
      g = vec2(g.x * EYE_GLINT_C - g.y * EYE_GLINT_S, g.x * EYE_GLINT_S + g.y * EYE_GLINT_C) / g_r;
      float g1 = length(g * vec2(EYE_GLINT_A, 1.0 / EYE_GLINT_A));
      float g2 = (v_h > 1.0) ? length(v_uv - vec2(EYE_GLINT2_U, EYE_GLINT2_V)) / (g_r * EYE_GLINT2_R) : 9.0;
      float gw = max(1.2 * fwidth(g1), 0.12);
      float gl = max(1.0 - smoothstep(1.0 - gw, 1.0 + gw, g1), 0.9 * (1.0 - smoothstep(1.0 - 2.0 * gw, 1.0 + 2.0 * gw, g2)));
      vec3 pane = vec3(1.90, 1.95, 2.02) * mix(0.16, 1.0, smoothstep(-1.1, 1.0, g.y - 0.5 * g.x));
      col += vec3(1.0, 0.98, 0.95) * 0.010 * exp(-2.0 * max(g1 - 1.0, 0.0));
      col = mix(col, pane, gl * (1.0 - smoothstep(1.0, 2.0, rho)));
    }
  } else if(v_mat < 1.5){
    // glossy safety eye / nose: a deep dark dome with lively catchlights and a warm, readable coloured iris
    float dk = max(dot(N,key_dir),0.0);
    float lum = dot(alb, vec3(0.3,0.59,0.11));
    float chroma = max(max(alb.r, alb.g), alb.b) - min(min(alb.r, alb.g), alb.b);
    float er = length(v_uv);                      // 0 at the dome's centre .. 1 at its rim (eyes only)
    // geometric catchlight glint spheres (pure white, UV = 0): stay crisp luminous white even on the lower-right
    float is_glint = step(er, 0.0005) * smoothstep(0.75, 0.92, min(min(alb.r, alb.g), alb.b));
    if(is_glint > 0.5){
      col = vec3(3.6, 3.55, 3.48) * (0.86 + 0.14 * dk);
    } else {
      float iris = smoothstep(0.006, 0.022, chroma + lum * 0.45) * step(0.001, er);
      vec3 base = alb;
      if(iris > 0.0){
        // a coloured iris under the glossy lens: warm luminous ring clearly contrasting with the black pupil,
        // subtle radial fibres, a crisp outer limbal rim, and a warm refracted glow opposite the catchlight
        float ang = atan(v_uv.y, v_uv.x);
        float fib = 0.85 + 0.30 * vnoise(vec2(ang * 16.0, er * 4.5));
        float limb = 1.0 - 0.35 * smoothstep(0.87, 0.99, er);
        float glow = 1.25 + 1.45 * smoothstep(0.05, 0.85, 0.60 - 0.5 * dot(N, key_dir));
        vec3 lifted = pow(max(alb, vec3(1e-4)), vec3(0.54));
        base = mix(alb, lifted * fib * limb * glow * vec3(1.26, 0.98, 0.78) * 1.65, iris);
      }
      float eye_ao = mix(1.0, ao, 0.35);
      col = base * (keyc * mix(dk * 0.50, (0.50 + 0.50 * dk) * 0.68, iris) * sh
                  + fillc * mix(0.16, 0.42, iris)
                  + amb * eye_ao * mix(0.55, 1.45, iris));
      vec3 R = reflect(-V, N);
      // crisp upper-left studio window catchlight + soft lower-right glossy dome fill sheen (no triple-dot artifact)
      float rk = max(dot(R,key_dir),0.0);
      vec3 sec_dir = normalize(fill_dir * 0.60 - vec3(0.0, 0.42, 0.0) + V * 0.65);
      float rs = max(dot(R, sec_dir), 0.0);
      float spec = smoothstep(0.978, 0.991, rk)*5.8*sh + pow(rk, 46.0)*0.38*sh
                 + pow(rs, 24.0)*0.45;
      float fr = pow(1.0-max(dot(N,V),0.0),4.5);
      float env = 0.025 + 0.34*fr;
      // the studio tent in the dome: bright backdrop above, warm floor below, soft horizon
      vec3 room = mix(gnd*1.1, sky*1.45, smoothstep(-0.15, 0.35, R.y)) * (0.58 + 0.42*smoothstep(0.0, 0.12, abs(R.y)));
      col += vec3(1.0,0.99,0.97)*spec + room*env*mix(1.0, ao, 0.45);
    }
  } else {
    // embroidery thread: twisted floss, smoother than yarn, a soft sheen along the strand
    float dk = max((dot(N,key_dir)+0.35)/1.35,0.0);
    float groove = mix(0.62, 1.0, smoothstep(0.05, 0.6, hpx));
    vec3 talb = alb * (0.95 + 0.10 * fiber) + vec3(0.010, 0.008, 0.007) * fiber;   // (black floss is never a hole)
    // (x1.28: the curve is calibrated on yarn, and floss under the same light came out 10-14 % darker than its
    // colour - a pink satin nose read 12 L under the concept's)
    col = talb*(keyc*dk*sh*ao_key*0.72 + fillc*0.52 + around) * groove * 1.28;
    vec3 H = normalize(key_dir+V);
    col += (talb*0.6 + vec3(0.045,0.04,0.035))*keyc*0.14*pow(max(dot(N,H),0.0),22.0)*sh*hpx;
    col += (talb + vec3(0.025))*pow(1.0-max(dot(N,V),0.0), 3.0)*0.10*ao;
    // satin floss is smoother and glossier than yarn: its strands catch the light whatever their colour, so a
    // black nose or mouth on a dark muzzle still reads - a soft broad sheen along the strands' crowns and a clean
    // pale rim where the strand turns away (dielectric: the sheen is the light's colour, not the floss's), weak
    // enough that a light floss keeps its card colour
    float ndv_t = max(dot(N,V), 0.0);
    float sat_sh = pow(max(dot(N,H),0.0), THREAD_TIGHT) * sh * mix(0.55, 1.0, hpx);
    col += vec3(1.0,0.985,0.96) * keyc * THREAD_SHEEN * sat_sh * ao_key;
    float rim_t = pow(1.0 - ndv_t, 2.6) * (0.55 + 0.45 * max(dot(N, key_dir), 0.0));
    col += vec3(0.98,0.97,0.95) * (sky * 0.6 + rimc * 0.5) * THREAD_RIM * rim_t * ao;
  }
  if(ground){
    // the floor is the backdrop's colour less the shade on it, and fades into the backdrop
    float d = length(v_pos.xz);
    vec2 at = v_pos.xz - floor_c;
    float thrown = texture(floor_cast, clamp(at / floor_ext.x * 0.5 + 0.5, 0.0, 1.0)).r;
    float below = texture(floor_below, clamp(at / floor_ext.y * 0.5 + 0.5, 0.0, 1.0)).r;
    vec2 lit = 1.0 - vec2(FLOOR_CAST * thrown, below);
    if(transparent > 1.5){ frag = vec4(0.0); return; }      // (a bare scene: the toy alone)
    if(transparent > 0.5){
      // transparent preview: a veil over whatever is behind, as dark as the shade. It falls off radially to nothing well
      // inside the floor and the frame, so a tile never shows its edge
      float fall = 1.0 - smoothstep(shadow_r*0.45, shadow_r, length(at));
      // and to nothing at the frame's border too (a tall toy's frame cuts the floor in front of it)
      vec2 fc = min(gl_FragCoord.xy, vec2(frame_px) - gl_FragCoord.xy);
      fall *= smoothstep(0.0, frame_px*0.08, min(fc.x, fc.y));
      lit = mix(vec2(1.0), lit, fall);
      // (what lies behind has a colour of its own, on which a warm shade would be a brown smear: it keeps FLOOR_VEIL of its
      // warmth. The veil gives back what its alpha takes too much from the other channels, on a page of middling brightness)
      vec3 left = pow(vec3(lit.x), floor_shade[0]) * pow(vec3(lit.y), floor_shade[1]);
      left = mix(vec3(dot(left, vec3(1.0 / 3.0))), left, FLOOR_VEIL);
      float most = min(left.r, min(left.g, left.b));
      frag = vec4(0.65 * (left - most) / max(1.0 - most, 1e-4), 1.0 - most);
      return;
    }
    lit = mix(lit, vec2(1.0), smoothstep(floor_fade*0.5, floor_fade, d));
    frag = vec4(bg_col * pow(vec3(lit.x), floor_shade[0]) * pow(vec3(lit.y), floor_shade[1]), 1.0);
    return;
  }
  // exposure calibrated so a lit front surface shows the yarn's photo colour (see calibrate.py)
  col = soft_tone(col * exposure) * grain * at_table(v_ao.z);
  frag = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/2.2)), 1.0);
}
"""

# the single crochet's shape, in round heights (1 = one round): each stitch is an arch of two plump strands of yarn, a
# thick one lying aslant over the top of a thinner one, and between their feet a small dark hole stays open. The shape is
# the average single crochet of ten AI previews (2026-12-25; the site's yarnMaterial.ts draws the same one, the names are
# the same: change both). A V of two strands along the round, as in macro photos, ran into smooth cords from a yard away.
# FOOT / TOP: how far a strand's ends lie from the middle of the stitch (in its widths), BOT / END: how high (the feet of
# a round go down behind the tops of the round below), BOW: how far a strand curves outwards, W: half its width: up to
# WIDE times that in a wide stitch, WFOOT of it at the foot, TIP at the top, ASYM more for the right strand and less for
# the left. DIVE / RISE: how deep a foot goes into the fabric and how high the strand is up again, TUCK: how deep the tops
# bend under the next round, CROSS: how deep the left one goes under the right one. BASE: the height of a strand's edge,
# BLEND / JOIN: how softly two stitches meet, and a stitch's own two strands.
# Yarn: PLIES / TWIST: the plies seen across a strand and their turns along it, PLY / LINE / WAVE: how deep and how narrow
# the furrow between two of them is and how far (in plies) it wanders, LAID / INK: how much of its depth shades the strand
# and how dark it is inside. TUFT / SPECK: a grain that runs with the plies, TUFT patches a round long and a ply wide, and
# finer where a ply is more than SPECK pixels wide; NAP: loose fibres, specks so many pixels of the picture wide; COMBED:
# the share of the first in both; FUZZ: how far they stand out, FRAY: how far (in rounds) they roughen a strand's edge.
# LOOPH / LOOPW: height and half-thickness of the front loops of the round below, which show between two feet. HOLE / BACK
# / SHADE: the level of a narrow hole, of the yarn seen behind a wide one, and of a strand's own shade beside it. HAND: how
# much the stitches differ; a round lies up to half of SWAY aside of where its count says and the border between two of its
# stitches STRAYs (both in stitch widths): a stitch fills its place between two borders, so no two lean apart. LEAN: how
# far a round's stitches sit past the round below's.
# Light: RELIEF the strands' height for the bump, BOUND how soon a steeper slope turns no further from the light, WRAP how
# far the key light reaches round a strand, CAV (.. LO, HI) the shade of a hole and the heights it fades between, SHUT how
# much of it the strands hide at a slant, EDGE the dark line where a strand turns down, RICH / BOUNCE a hole's shade in the
# yarn's own colour and how much light its walls throw into it, SHEEN the crowns' sheen, GAIN their tone, GRAIN how far the
# fibres' tones differ. After a change of any of these measure CAL_OUT anew (calibrate.py). POLE, PLO, PHI: the relief left
# where a round is gathered to a point, and the stitch widths it comes back between.
STITCH = {"FOOT": 0.255, "TOP": 0.10, "BOT": 0.09, "END": 0.78, "BOW": 0.12, "W": 0.30, "WIDE": 1.4, "WFOOT": 0.82,
          "TIP": 1.2, "ASYM": 0.09, "DIVE": 0.62, "RISE": 0.80, "TUCK": 0.12, "CROSS": 0.39, "BASE": 0.12, "BLEND": 0.03,
          "JOIN": 0.06, "PLIES": 6.0, "TWIST": 0.30, "PLY": 0.08, "LINE": 3.0, "LAID": 0.10, "INK": 0.30, "WAVE": 0.80,
          "TUFT": 4.0, "SPECK": 16.0, "NAP": 1.8, "COMBED": 0.43, "FRAY": 0.02, "FUZZ": 0.24, "LOOPH": 0.16, "LOOPW": 0.20,
          "HOLE": 0.005, "BACK": 0.10, "SHADE": 1.10, "HAND": 1.5, "SWAY": 0.20, "STRAY": 0.10, "LEAN": 0.10,
          "RELIEF": 2.1, "BOUND": 0.78, "WRAP": 0.63, "CAV": 0.15, "CAVLO": 0.095, "CAVHI": 0.635, "SHUT": 0.36,
          "EDGE": 0.69, "RICH": 1.62, "BOUNCE": 0.0, "SHEEN": 0.48, "GAIN": 1.0, "GRAIN": 1.1, "POLE": 0.30, "PLO": 0.12, "PHI": 0.62}
# where a piece grows flat (a sole, the tip of a paw) one looks at its rounds from above: each is a ring of short strands
# side by side, with a furrow to the next. FROM / FULL: the share by which a round's stitches differ from the next one's;
# TOP, BOT, END and TUCK as for a strand, SLANT how far aside the strands' tops lie
RING = {"FROM": 0.10, "FULL": 0.28, "TOP": 0.235, "BOT": 0.20, "END": 0.80, "TUCK": 0.50, "SLANT": 0.12}
# the loops along a free edge: LONG half the length of one (in stitches), W half its width, IN how far its middle lies in
# from the edge, SLANT how much further in its one end lies (all in rounds), DIVE how deep that end goes under the loop before
RIM = {"LONG": 0.74, "W": 0.215, "IN": 0.24, "SLANT": 0.13, "DIVE": 0.72}
PLAIN_TALL = 1.5                # a plain stitch is drawn at most this many rounds tall, however far it is stretched
# the post of a tall stitch (all in rounds): its two strands (half as wide as W) turn round each other at the distance R
# from its middle, TURN radians a round, the one behind DEEP lower; they part FORK below its top and end TOP from its
# middle. BACK: the light on what shows between two of them (yarn and air, not the inside of a toy)
POST = {"R": 0.19, "W": 0.32, "TURN": 3.0, "DEEP": 0.34, "FORK": 0.50, "TOP": 0.31, "BACK": 0.60}
# the posts of ribbing are cords of yarn, by turns in front of the fabric (FRONT rounds in radius, up to FILL times more in
# a band stretched wide, or it was a ladder) and behind it (BACK, SUNK lower). Each is hooked round the one below it: its
# foot reaches PAST the border over that one's top, which is TUCKed under it, and both are drawn in there (WAIST). The yarn
# is wound LAID times round a post, LAY turns per round of its girth, with a furrow between two turns (FURROW: 1 = none)
RIBS = {"FRONT": 0.67, "BACK": 0.42, "FILL": 1.3, "SUNK": 0.46, "PAST": 0.42, "TUCK": 0.45, "WAIST": 0.10, "LAID": 2.0,
        "LAY": 0.85, "FURROW": 0.20}

STITCH_GLSL = """
// Deterministic hash for per-stitch hand-made variation & fine cotton fibre grain
float hash21(vec2 p){
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p){
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i), b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0)), d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
// the higher of two (height, its slope along x and y), their meeting line rounded over k (two strands pressed together, not
// a knife cut)
vec3 smax(vec3 a, vec3 b, float k){
  float t = clamp(0.5 + 0.5 * (a.x - b.x) / k, 0.0, 1.0);
  return mix(b, a, t) + vec3(k * t * (1.0 - t), 0.0, 0.0);
}
// the slope of smoothstep(a, b, x)
float step_slope(float a, float b, float x){
  float t = clamp((x - a) / (b - a), 0.0, 1.0);
  return 6.0 * t * (1.0 - t) / (b - a);
}
// the plies and fibres of a strand (across it, -1..1 over its visible half; along it, in round heights; which way it
// twists; its seed): ply 0 groove .. 1 crown, fibre grain 0..1, the ply's slope across the strand. foot: how much of a
// round a pixel of the picture covers.
// Cotton is matt and fuzzy from any distance: a grain of a few pixels, a finer one takes over as the stitches come
// closer, down to single threads that run with the plies. No ply runs quite straight.
vec3 strand_fibre(vec4 thread, float foot){
  float ang = asin(clamp(thread.x, -1.0, 1.0)) / 3.14159265;            // -0.5..0.5 round the visible half
  float ph = STITCH_PLIES * (ang + thread.z * STITCH_TWIST * thread.y) + thread.w;
  vec2 at = thread.w * vec2(17.0, 5.0), q = at + vec2(ph, STITCH_TUFT * thread.y);
  float close = clamp(-log2(STITCH_SPECK * foot), 0.0, 2.0), t = fract(close);
  float fib = mix(vnoise(q * exp2(floor(close))), vnoise(q * exp2(floor(close) + 1.0) + 11.0), t);
  fib = 0.5 + (fib - 0.5) * inversesqrt(t * t + (1.0 - t) * (1.0 - t));
  ph += STITCH_WAVE * (vnoise(at + vec2(2.4 * ang, 3.0 * thread.y)) - 0.5);
  // (a ply narrows towards the strand's edge, but the strand is steeper there: its slope is the one on the crown)
  return vec3(0.5 + 0.5 * cos(6.2831853 * ph), mix(fib, 0.5, smoothstep(0.08, 0.2, foot)),
              -STITCH_PLIES * sin(6.2831853 * ph));
}
// loose fibres: specks NAP pixels of the picture wide wherever one looks from (two values, 0..1, 0.5 on average)
vec2 loose_fibres(vec2 uv, float asp, float foot){
  float fine = clamp(-log2(STITCH_NAP * foot), 0.0, 7.0);
  vec2 q = uv * vec2(0.25 * max(floor(4.0 * asp + 0.5), 1.0), 1.0);
  vec2 a = q * exp2(floor(fine)), b = q * exp2(floor(fine) + 1.0) + 13.0;
  float t = fract(fine);
  vec2 nap = mix(vec2(vnoise(a), vnoise(a + 71.0)), vec2(vnoise(b), vnoise(b + 71.0)), t) - 0.5;
  // (as strong halfway between two grains as with one of them)
  return 0.5 + nap * inversesqrt(t * t + (1.0 - t) * (1.0 - t)) * (1.0 - smoothstep(0.08, 0.2, foot));
}
// how flat a piece grows between a round of n stitches and its neighbour (or, where it has none, the one on its other
// side): 0 a wall .. 1 a sole, as in the middle of a magic ring (-2)
float ringed(float n, float next, float other){
  if(next < -1.5 && next > -2.5) return 1.0;
  float m = floor((next > 2.5 ? next : other) + 0.1);
  return m > 2.5 ? smoothstep(RING_FROM, RING_FULL, abs(m - n) / max(m, n)) : 0.0;
}
// A hand-crocheted single crochet as the right side of a toy shows it: an arch of two plump strands, their feet pulled
// into the round below behind its tops. uv = (stitches along the round, rounds): one arch per stitch of the pattern,
// never more or fewer.
// cnt = (this round's index, stitches of the round below, of this round, of the round above; the index's sixteenths: how
// many posts more than one each stitch has, a popcorn's double crochets; or, from RIB_CODE on, ribbing: its first post
// stands out, the next one sinks in; one more, and it is the other way round. A neighbour that is ribbing has half a
// stitch more than it has): with them the strands of
// the neighbour rounds are drawn where that round really has them, through the border between two rounds. A count of
// -1: there is no such round, but a free edge; -2: the middle of a magic ring, or where a piece is closed; -3: a round one
// does not see. Round index -1: nothing is known (a rim, a tube), every round is taken alike.
// turned: worked flat in turned rows. down = 1 for a round (the one below, this one, the one above) that is worked
// downwards (toy.worked_down): it is drawn the other way up, so that all the toy's arches stand on their feet. cell = (a
// stitch's width over its height on the surface, its height over a plain round's: 2 and more for the tall stitches of a
// shell). plies: how clearly this yarn's plies show, 0..1; foot: how much of a stitch or round a pixel of the picture covers.
// Returns (height 0..1, tone of this stitch, fibre grain 0..1, light 0..1 = how open to the light the strand is here);
// who = (stitch, round offset) of the strand that lies on top here: the yarn's colour is that stitch's; slope = how the
// height grows along uv.x and uv.y; furrow = 1 deep between two of the strand's plies.
vec4 stitch_yarn(vec2 uv, vec4 cnt, bool turned, vec3 down, vec2 cell, float plies, float foot,
                 out vec2 who, out vec2 slope, out float furrow){
  float asp = cell.x, tall = clamp(cell.y, 1.0, 8.0);
  bool known = cnt.x > -0.5;
  float row0 = known ? floor(cnt.x + 0.01) : floor(uv.y + 1e-4);
  float code = known ? floor(fract(cnt.x + 0.01) * 16.0) : 0.0;
  bool rib = code > RIB_CODE - 0.5;
  float posts = rib ? 1.0 : 1.0 + code;                                // (a popcorn: several posts a stitch)
  float wound = rib ? 0.0 : smoothstep(1.55, 1.95, tall);
  // (and no strand's edge is a clean line)
  vec2 nap = loose_fibres(uv, asp, foot);
  uv += STITCH_FRAY * (nap - 0.5) * vec2(1.0 / max(asp, 0.3), 1.0) / tall;
  float y0 = uv.y - row0;
  vec3 h = vec3(0.0);                                                  // the height and its slope
  float top = -1.0, tone = 1.0, sec = 0.0;
  // the strand on top (strand_fibre), how "across it" grows along uv.x and uv.y, and how much of its plies shows
  vec4 thread = vec4(0.0, 0.0, 1.0, 0.0);
  vec2 over = vec2(0.0);
  float shown = 0.0;
  float hole = STITCH_HOLE, gap = 3.0;
  // (towards either border, so that both rounds draw the same strands there)
  float ring = (known && !rib && wound <= 0.0) ? mix(ringed(cnt.z, cnt.y, cnt.w), ringed(cnt.z, cnt.w, cnt.y), y0) : 0.0;
  float bow = STITCH_BOW * (1.0 - ring), tuck = mix(STITCH_TUCK, RING_TUCK, ring);
  who = vec2(floor(uv.x), 0.0);
  for(int dr = -1; dr <= 1; dr++){
    float y = y0 - float(dr);
    // which way this round's stitches stand: along uv.x, and along uv.y (worked flat, the work is turned after every row:
    // every other row is seen from behind, its right strand on the left. Its feet still point to the row before)
    vec2 way = vec2((turned && mod(row0 + float(dr) + 0.5, 2.0) > 1.0) ? -1.0 : 1.0, 1.0);
    if(down[dr + 1] > 0.5) way = -way;
    if(way.y < 0.0) y = 1.0 - y;
    float n = (dr < 0) ? cnt.y : ((dr == 0) ? cnt.z * posts : cnt.w);
    bool ribs = (dr == 0) ? rib : (known && fract(n) > 0.25);
    n = floor(n + 0.1);
    float past = max(-y, y - 1.0) * tall / RIBS_PAST;                  // (a post's foot and top past the round's border)
    if(ribs ? past > 1.6 : (y < STITCH_BOT - STITCH_W || y > STITCH_END + 0.08 + STITCH_W * STITCH_TIP)) continue;
    if(known && n < 0.5) continue;                                     // no such round (a rim, the magic ring)
    float k = known ? n / cnt.z : 1.0;
    float u = (uv.x - STITCH_LEAN * uv.y) * k + STITCH_LEAN * uv.y;    // the same place, in that round's stitches
    float A = clamp(asp / k, 0.30 / tall, 1.9);
    float row = row0 + float(dr);
    float sway = STITCH_SWAY * (hash21(vec2(row, 57.3)) - 0.5);
    for(int c = -1; c <= 1; c++){
      vec2 id = vec2(floor(u) + float(c), row);
      vec2 idh = vec2(known ? mod(id.x, n) : id.x, row);
      // hand-made charm: every stitch a little different in place, size, spread and tone
      float r1 = (hash21(idh) - 0.5) * STITCH_HAND;
      float r0 = (hash21(vec2(known ? mod(id.x + 1.0, n) : id.x + 1.0, row)) - 0.5) * STITCH_HAND;   // (its next one's)
      float r2 = (hash21(idh + vec2(19.7, 7.3)) - 0.5) * STITCH_HAND;
      float r3 = (hash21(idh + vec2(3.1, 41.9)) - 0.5) * STITCH_HAND;
      float x = (u - id.x - 0.5) * A * way.x;
      // (how x and y grow along uv.x and uv.y)
      vec2 dx = vec2(k, STITCH_LEAN * (1.0 - k)) * A * way.x, dy = vec2(0.0, way.y);
      if(ribs){
        // a post of ribbing: a cord, its yarn wound aslant round it (all in plain rounds)
        float B = A * tall, sunk = mod(id.x + code, 2.0);
        float R = mix(RIBS_FRONT * clamp(B, 0.3, RIBS_FILL), RIBS_BACK * min(B, 1.0), sunk) * (1.0 + r2 * 0.05)
                  * (1.0 - RIBS_WAIST * (0.5 + 0.5 * cos(6.2831853 * clamp(y, 0.0, 1.0))));
        // (its top goes under the next one's foot, at a free edge under the loops along the rim)
        float end = (y - 1.0) * tall;
        vec3 hook = (dr == 0 && abs(cnt.w + 1.0) < 0.1) ? vec3(0.8, -0.45, -0.05) : vec3(RIBS_TUCK, -0.32, 0.12);
        float zc = 1.0 - RIBS_SUNK * sunk - hook.x * smoothstep(hook.y, hook.z, end);
        float q = (x * tall + r1 * 0.03) / R, ex = max(past, 0.0);
        float dd = q * q + ex * ex;
        gap = min(gap, dd);
        if(dd >= 2.56) continue;
        if(dd >= 1.0){
          float hs = 0.34 * zc * (1.0 - smoothstep(1.0, 1.6, sqrt(dd))) * STITCH_SHADE;
          if(hs > hole){ hole = hs; if(top < 0.0) who = vec2(id.x, float(dr)); }
          continue;
        }
        float girth = R * asin(clamp(q, -1.0, 1.0));
        // (the wraps meet those of the next round's post at the border)
        float laid = rib ? RIBS_LAID : 0.5 * RIBS_LAID * tall;
        float ph = RIBS_LAY * girth - laid * (dr < 0 ? y - 1.0 : y);
        float f = 2.0 * fract(ph) - 1.0, es = 1.0 - f * f, e = sqrt(1.0 - dd), full = mix(RIBS_FURROW, 1.0, es);
        float r5 = hash21(vec2(floor(ph) + 0.5, idh.x + 3.0)) - 0.5;
        float hst = zc * (0.34 + 0.66 * e * full) * (1.0 + r3 * 0.05);
        vec2 dph = RIBS_LAY * tall / sqrt(max(1.0 - q * q, 0.09)) * dx - laid * dy;
        vec2 de = -(q * tall / R * dx + ex * (y < 0.0 ? -tall : tall) / RIBS_PAST * dy) / max(e, 0.3);
        vec2 sl = 0.66 * zc * (full * de - 4.0 * (1.0 - RIBS_FURROW) * f * e * dph)
                  - (0.34 + 0.66 * e * full) * hook.x * step_slope(hook.y, hook.z, end) * tall * dy;
        if(hst > top){
          top = hst; sec = e * mix(0.35, 1.0, es); tone = 1.0 + r1 * 0.045 + r5 * 0.05;
          thread = vec4(f, 0.83 * y * tall + 0.55 * girth, 1.0, r5 * 3.0); over = 2.0 * dph; shown = 1.0;
          who = vec2(id.x, float(dr));
        }
        vec3 hs = vec3(hst, sl);
        h = (h.x > 0.0) ? smax(h, hs, STITCH_BLEND) : hs;
        continue;
      }
      if(abs(x) > 0.5 * A + STITCH_W * 2.4 / tall) continue;
      for(int lg = 0; lg < 2; lg++){
        float s = (lg == 0) ? -1.0 : 1.0;
        // (its two strands are not each other's mirror image either)
        float r4 = (hash21(idh + vec2(s * 5.3, 23.1)) - 0.5) * STITCH_HAND;
        // (it stands between two borders, each of them moved a little: were every stitch moved by itself, dark slits would
        // open between them, and where the same two part in round after round, a line runs down the toy)
        float unit = min(A, 1.0 / tall), at = (sway + way.x * 0.5 * (r1 + r0) * STITCH_STRAY) * unit;
        float Aw = A + (r0 - r1) * STITCH_STRAY * unit;
        vec2 p0 = vec2(s * STITCH_FOOT * Aw + at, (mix(STITCH_BOT, RING_BOT, ring) + r2 * 0.03) / tall);
        vec2 p1 = vec2((s * (mix(STITCH_TOP, RING_TOP, ring) + (r3 + r4) * 0.02) + RING_SLANT * ring) * Aw + at,
                       1.0 - (1.0 - mix(STITCH_END, RING_END, ring) - (r3 + r4) * 0.025) / tall);
        vec2 d = p1 - p0;
        float L = length(d);
        vec2 ax = d / L;
        vec2 rel = vec2(x, y) - p0;
        float al = dot(rel, ax), t = al / L;
        // (+ = toward the arch's outside, both strands)
        float ac = dot(rel, vec2(ax.y, -ax.x)) * s - bow / tall * sin(3.14159265 * clamp(t, 0.0, 1.0));
        // a strand is squeezed at its foot, where it comes through the round below, and in a round drawn in, where a stitch
        // is narrower than its yarn (or its two sides would close into one smooth ribbon); it is plumper in a wide stitch,
        // or the gaps beside it show
        float hand = (1.0 + r2 * 0.08) * (1.0 + r4 * 0.05) / tall;
        float W = STITCH_W * (1.0 + s * STITCH_ASYM * (1.0 - ring)) * hand
                  * clamp(min(0.22 + 0.80 * Aw * tall, 1.06 * Aw * tall), 0.30, mix(STITCH_WIDE, 1.0, wound))
                  * mix(STITCH_WFOOT, 1.0, smoothstep(0.0, 0.55 / tall, t))
                  * mix(1.0, STITCH_TIP, smoothstep(-0.45, 0.05, (t - 1.0) * tall));
        // the strand's own line: its foot comes out of the fabric, its top bends under the next round (the left one's
        // under the right one first)
        float under = (lg == 0) ? STITCH_CROSS * (1.0 - ring) : 0.0;
        float zc = 1.0 - STITCH_DIVE * (1.0 - smoothstep(-0.12, STITCH_RISE, t * tall))
                   - tuck * smoothstep(-0.40, 0.18, (t - 1.0) * tall) - under * smoothstep(0.4, 1.0, t);
        float ex = (t < 0.0) ? -al : max(al - L, 0.0);
        al *= tall;
        float run = 0.0, climb = 0.0;                                  // (how far a post's strand runs aside and climbs in a round)
        if(wound > 0.0){
          // a tall stitch (a double crochet of a shell, a treble of a heart) stands on a post: its two strands are wound
          // round each other and part only near its top. All in plain rounds
          float Y = y * tall, end = tall - 1.0 + STITCH_END, part = end - POST_FORK, B = A * tall;
          float ph = POST_TURN * (part - Y) + r1 * 0.25, R = min(POST_R, 0.19 * B);
          float o = clamp((Y - part) / POST_FORK, 0.0, 1.0), wide = POST_TOP * B - R;
          float xc = s * (Y < part ? R * cos(ph) : R * cos(r1 * 0.25) + wide * o * o * (3.0 - 2.0 * o));
          run = s * (Y < part ? R * POST_TURN * sin(ph) : wide * 6.0 * o * (1.0 - o) / POST_FORK);
          float behind = POST_DEEP * (0.5 - 0.5 * s * sin(ph));
          float zp = 1.0 - STITCH_DIVE * (1.0 - smoothstep(-0.12, 0.50, Y)) - STITCH_TUCK * smoothstep(-0.40, 0.18, Y - end)
                     - behind * (1.0 - o);
          climb = STITCH_DIVE * step_slope(-0.12, 0.50, Y) - STITCH_TUCK * step_slope(-0.40, 0.18, Y - end)
                  - 0.5 * s * POST_DEEP * POST_TURN * cos(ph) * (1.0 - o) + (o > 0.0 && o < 1.0 ? behind / POST_FORK : 0.0);
          ac = mix(ac, (x * tall - xc) * s / sqrt(1.0 + run * run) / tall, wound);
          W = mix(W, min(POST_W, 0.32 * B) * hand, wound);
          ex = mix(ex, max(max(-Y, Y - end), 0.0) / tall, wound);
          al = mix(al, Y, wound); zc = mix(zc, zp, wound);
        }
        float dd = (ac * ac + ex * ex) / (W * W);
        gap = min(gap, dd);
        if(dd >= 2.56) continue;
        if(dd >= 1.0){
          // beside a strand its shade falls off softly into the hole, in the nearest strand's colour
          float hs = 0.34 * zc * (1.0 - smoothstep(1.0, 1.6, sqrt(dd))) * STITCH_SHADE;
          if(hs > hole){ hole = hs; if(top < 0.0) who = vec2(id.x, float(dr)); }
          continue;
        }
        float e = sqrt(1.0 - dd);                                      // a round strand in section
        float hst = zc * mix(STITCH_BASE, 1.0, e) * (1.0 + r3 * 0.05);
        // how far across the strand and its height along it grow
        vec2 dac = s * (ax.y * dx - ax.x * dy);
        vec2 dzc = (tall * STITCH_DIVE * step_slope(-0.12, STITCH_RISE, t * tall)
                    - tall * tuck * step_slope(-0.40, 0.18, (t - 1.0) * tall) - under * step_slope(0.4, 1.0, t)) / L
                   * (ax.x * dx + ax.y * dy);
        if(wound > 0.0){
          dac = mix(dac, s / sqrt(1.0 + run * run) * (dx - run * dy), wound);
          dzc = mix(dzc, climb * tall * dy, wound);
        }
        vec2 sl = (STITCH_BASE - 1.0) * zc * ac / (W * W * max(e, 0.3)) * dac + mix(STITCH_BASE, 1.0, e) * dzc;
        if(hst > top){
          // (which strand lies on top is decided by the strands, not by their plies: a torn edge is no yarn)
          top = hst; sec = e; tone = 1.0 + r1 * 0.045 + r2 * 0.02;
          thread = vec4(ac / W, al, s, r1 * 3.0 + r3); over = dac / W; shown = 1.0;
          who = vec2(id.x, float(dr));
        }
        vec3 hs = vec3(hst, sl);
        h = (h.x > 0.0) ? smax(h, hs, lg == 0 ? STITCH_BLEND : STITCH_JOIN) : hs;
      }
    }
  }
  // the front loops of the round below lie across under the feet of this round's stitches and show between them (ribbing is
  // hooked round the posts below, not into those loops: they lie behind it)
  bool head = down.y > 0.5;                                            // (its feet point to the round above)
  float loops = head ? cnt.w : cnt.y;
  if(!rib && (!known || loops > 0.5)){
    float k = known ? floor(loops + 0.1) / cnt.z : 1.0;
    float u = (uv.x - STITCH_LEAN * uv.y) * k + STITCH_LEAN * uv.y;
    float xs = fract(u) - 0.5, yb = head ? 1.0 - y0 : y0, bw = STITCH_LOOPW / tall;
    float db = (yb * yb) / (bw * bw);
    if(db < 1.0){
      // (not in the fork of a stitch, where its own two feet close over it)
      float e = sqrt(1.0 - db);
      float hb = STITCH_LOOPH * (0.80 + 0.20 * cos(6.2831853 * xs)) * (0.45 + 0.55 * e)
                 * smoothstep(0.10, 0.30, abs(fract(uv.x) - 0.5));
      float next = head ? 1.0 : -1.0;
      if(hb > top){
        top = hb; sec = e; tone = 0.99; who = vec2(floor(u), next);
        thread = vec4(yb / bw, xs, 1.0, hash21(vec2(floor(u), row0 + next))); over = vec2(0.0); shown = 0.5;
      }
      vec3 hs = vec3(hb, 0.0, (head ? 0.5 : -0.5) * hb * yb / (bw * bw * max(e, 0.3)));
      h = (h.x > 0.0) ? smax(h, hs, STITCH_BLEND) : hs;
    }
  }
  // at a free edge (no round above) this round's own loops lie along the rim, each coming out from under the one before
  // it: a small cord (the same along the chain a piece is started from when nothing is worked below it)
  for(int e2 = 0; e2 < 2; e2++){
    float free = (e2 == 0) ? cnt.w : cnt.y;
    if(!known || free > -0.5 || free < -1.5) continue;
    float in_ = ((e2 == 0) ? 1.0 - y0 : y0) * tall;                      // how far in from the edge, in plain rounds
    if(in_ > 0.44) continue;
    float u = uv.x * posts;
    for(int c = -1; c <= 1; c++){
      float id = floor(u) + float(c);
      float r = (hash21(vec2(mod(id, cnt.z * posts), row0 + 7.0)) - 0.5) * STITCH_HAND;
      float q = (u - id - 0.5) / RIM_LONG, q2 = 1.0 - q * q;
      if(q2 <= 0.0) continue;
      float slant = RIM_SLANT * min(cell.x * tall, 1.0);
      float W = RIM_W * (1.0 + 0.08 * r) * pow(q2, 0.40);
      float ac = in_ - RIM_IN - slant * q;
      float dd = ac * ac / (W * W);
      if(dd >= 1.0) continue;
      float e = sqrt(1.0 - dd);
      float zc = 1.02 - RIM_DIVE * (1.0 - smoothstep(-0.95, 0.15, q)) - 0.10 * smoothstep(0.5, 1.0, q);
      float hb = zc * (0.30 + 0.70 * e);
      vec2 dq = vec2(posts / RIM_LONG, 0.0), dac = vec2(0.0, (e2 == 0) ? -tall : tall) - slant * dq;
      if(hb > top){
        top = hb; sec = e; tone = 1.0 + r * 0.04; who = vec2(id, 0.0);
        thread = vec4(ac / W, q * RIM_LONG * cell.x * tall, 1.0, r * 3.0); over = dac / W; shown = 1.0;
      }
      // (it narrows towards its two ends)
      vec2 sl = -0.70 * zc * ac / (W * W * max(e, 0.3)) * (dac + 0.80 * ac * q / q2 * dq)
                + (0.30 + 0.70 * e) * (RIM_DIVE * step_slope(-0.95, 0.15, q) - 0.10 * step_slope(0.5, 1.0, q)) * dq;
      vec3 hs = vec3(hb, sl);
      h = (h.x > 0.0) ? smax(h, hs, STITCH_BLEND) : hs;
    }
  }
  // in a wide gap (a stretched round, the posts of a shell) the yarn at the back of the stitch shows, in half shade: a
  // hole is dark only where it is narrow
  float back = mix(STITCH_BACK, POST_BACK, wound) * smoothstep(1.15, 2.1, sqrt(gap)) * (0.86 + 0.14 * cos(6.2831853 * y0 * 2.0 * tall));
  if(back > hole && top < 0.0) hole = back;
  if(hole > h.x) h = vec3(hole, 0.0, 0.0);
  if(who.y > -0.5 && who.y < 0.5) who.x = floor((who.x + 0.01) / posts);
  // the furrows between a strand's plies, and soft fuzz: loose fibres lift the surface a hair everywhere. (Deep in the
  // fabric the plies are lost in its shade, and a ply is gone once it is under a pixel wide)
  vec3 pf = strand_fibre(thread, foot);
  float seen = plies * (1.0 - smoothstep(0.03, 0.08, foot)) * smoothstep(0.15, 0.75, h.x);
  furrow = seen * shown * pow(1.0 - pf.x, STITCH_LINE) * sec;
  float fib = mix(nap.x, mix(0.5, pf.y, shown), STITCH_COMBED);
  slope = h.yz + STITCH_PLY * STITCH_LAID * seen * STITCH_LINE * pow(1.0 - pf.x, STITCH_LINE - 1.0) * pf.z * over;
  h.x = clamp(h.x + seen * (fib - 0.5) * STITCH_FUZZ - STITCH_PLY * furrow, 0.0, 1.0);
  // where a strand turns down against its neighbour hardly any light gets in: a soft dark line
  return vec4(h.x, tone, fib, mix(STITCH_EDGE, 1.0, smoothstep(0.0, 0.60, sec)));
}
"""
# the table under a big soft window, matched to the concepts: photos of one-ball animals. sRGB shares of the bare table's red,
# green and blue: .34 .23 .13 right where the toy touches it, .66 .56 .44 a millimetre in front of that in the picture,
# .87 .80 .72 beside the toy.
# WINDOW: where its light comes from (right, up, towards the camera): lower and more from the side than the key, whose
# shadow lies hidden behind the toy; WIDE: half its width (radians): a shadow is sharp only where the toy meets the table.
# CAST: how much of the light it is, and LESS: the powers of what is left of it in each colour, for the shade is warm.
# BELOW: how dark it is where the toy hides the whole sky; with less of it hidden the shade falls as its TIGHT power, so it
# is a thin line under a paw and a wide soft one under a ball; NEARER: its powers. The toy's own colour GLOWs in the shade.
# VEIL: how much of its warmth the shade keeps in a transparent picture, that lies on a page of any colour
# LIGHT: what the bright table throws up at the toy, RELIEF: how much of it falls on the strands one by one. Near the table
# (at_table) the toy is lit WARMer, and it is DARK where they meet, by the LOW power of the sky it hides there
FLOOR = {"WINDOW": (-0.62, 0.55, 0.56), "WIDE": 0.42, "CAST": 0.36, "LESS": (0.46, 0.68, 1.0),
         "BELOW": 0.97, "TIGHT": 10.0, "NEARER": (0.62, 0.80, 1.0), "GLOW": 0.25, "VEIL": 0.35,
         "LIGHT": (1.20, 1.14, 1.04), "RELIEF": 0.3, "WARM": 0.30, "DARK": 1.2, "LOW": 3.6}
# where the floor lies (mm), and the half-widths of the squares round the toy that hold its cast shadow and the shade right
# below it, in radii of the toy
FLOOR_Y = -0.05
REACH = (2.0, 1.15)
# pale yarn, whose strands are lit all round: its own CAV, BOUNCE and WRAP, how much more RICH the shade in its holes is, how
# much SOFTer its relief looks, and the share of the GRAIN and of the INK it shows
PALE = {"CAV": 0.28, "BOUNCE": 0.35, "RICH": 1.8, "SOFT": 0.27, "WRAP": 0.36, "GRAIN": 0.22, "INK": 0.31}
# black yarn, which lets no light through: its own WRAP, how much DEEPer its holes are, and the GLOSS on its crowns (the
# larger TIGHT, the smaller it is), which is all one sees of its stitches; how much more of the GRAIN it shows, or it is
# leather
BLACK = {"WRAP": 0.15, "DEEP": 1.2, "GLOSS": 0.018, "TIGHT": 4.0, "GRAIN": 2.2}
# the soft things without stitches (a pile, loose strands, felt, the table): the same, and for a pale one WIDE (its WRAP)
# and GLOW (its BOUNCE)
CLOTH = {"CAV": 0.24, "CAVLO": 0.10, "CAVHI": 0.74, "RICH": 0.60, "BOUNCE": 0.26, "GLOW": 0.46, "WRAP": 0.22, "WIDE": 0.40,
         "SHEEN": 0.20}
# what little light comes out of a hole has gone through the yarn and is warm (linear red, green and blue: in a dark yarn,
# in a pale one); through the loose fibres of a brushed yarn it comes so much richer in colour
WARM = {"DARK": (1.0, 0.94, 0.86), "PALE": (1.0, 0.92, 0.87)}
VEIL_RICH = 0.22
# embroidery floss (satin noses, mouths, brows): SHEEN / TIGHT the strength and tightness of the strands' broad
# sheen, RIM the pale rim where a strand turns away. They keep a black nose and mouth legible on a dark muzzle.
# PLIES / TURN: the plies seen round a strand and their twist (radians per mm along it)
THREAD = {"SHEEN": 0.045, "TIGHT": 9.0, "RIM": 0.075, "PLIES": 3.0, "TURN": 3.6}
# what a bead's black glass mirrors: the TABLE it sits on, under a horizon so high (-1..1), lit FAR off and NEAR its feet, and
# the PANE of a second window; and the light that comes through its thin BROWN rim
GLASS = {"TABLE": -0.20, "FAR": 0.044, "NEAR": 0.105, "PANE": 0.060, "BROWN": 0.120}
from .toy import BLUSH_BODY, BLUSH_COOL, BLUSH_MORE, EYE_GLINT, EYE_GLINT_2, EYE_GLINT_OVAL, YARN_TURN, rubbed


def _put(text, prefix, table):
    """The shader's text with a table's numbers in place of their names (the longest first: W is the start of WFOOT)."""
    for name in sorted(table, key=len, reverse=True):
        v = np.asarray(table[name], float)
        text = text.replace(prefix + name, f"({float(v)!r})" if v.ndim == 0 else "vec3(%r, %r, %r)" % tuple(v.tolist()))
    return text


STITCH_GLSL = _put(STITCH_GLSL, "STITCH_", STITCH)
for _name, _table in (("RIM_", RIM), ("RING_", RING), ("POST_", POST), ("RIBS_", RIBS), ("RIB_", {"CODE": RIB_CODE})):
    STITCH_GLSL = _put(STITCH_GLSL, _name, _table)
for _name, _table in (
        ("STITCH_", STITCH), ("PALE_", PALE), ("BLACK_", BLACK),
        ("CLOTH_", CLOTH), ("WARM_", WARM), ("THREAD_", THREAD), ("GLASS_", GLASS), ("", {"VEIL_RICH": VEIL_RICH}),
        ("", {"YARN_TURN": YARN_TURN, "RUB_BODY": BLUSH_BODY, "RUB_COOL": BLUSH_COOL, "RUB_MORE": BLUSH_MORE}),
        ("EYE_", {"GLINT_U": EYE_GLINT[0], "GLINT_V": EYE_GLINT[1], "GLINT_A": np.sqrt(EYE_GLINT_OVAL[0]),
                  "GLINT_C": np.cos(EYE_GLINT_OVAL[1]), "GLINT_S": -np.sin(EYE_GLINT_OVAL[1]), "GLINT2_U": EYE_GLINT_2[0],
                  "GLINT2_V": EYE_GLINT_2[1], "GLINT2_R": EYE_GLINT_2[2] / EYE_GLINT[2]})):
    _FS = _put(_FS, _name, _table)
from .chenille import PILE_GLSL
from . import fuzz, yarns
_FS = _FS.replace("PLUSH", str(yarns.KINDS.index("plush")))
_FS = _FS.replace("STITCH_GLSL", STITCH_GLSL + PILE_GLSL).replace("TONE_GLSL", TONE_GLSL)
_FS = _put(_FS.replace("TABLE_GLSL", TABLE_GLSL), "FLOOR_", FLOOR)
_FUZZ_VS = _put(fuzz.VS.replace("TONE_GLSL", TONE_GLSL + TABLE_GLSL), "FLOOR_", FLOOR)

def stitch_cells(V, UV, F, on):
    """Per vertex: (a stitch's width along its round over its height, its height in mm - round to round) on the
    surface, from the mesh and its stitch coordinates (u = stitches along the round, v = rounds). The first is
    about 1 over a piece's fabric; it falls to 0 towards a pole (mr 6, a closing), where the round's stitches are
    gathered to a point. (1, 0) where there are no stitch coordinates (on = False) or no cell to measure."""
    V = np.asarray(V, float); UV = np.asarray(UV, float); F = np.asarray(F, int)
    out, hgt = np.ones(len(V)), np.zeros(len(V))
    if not len(F) or not np.any(on):
        return out, hgt
    F = F[on[F].all(axis=1)]
    if not len(F):
        return out, hgt
    e1 = V[F[:, 1]] - V[F[:, 0]]; e2 = V[F[:, 2]] - V[F[:, 0]]
    t1 = UV[F[:, 1]] - UV[F[:, 0]]; t2 = UV[F[:, 2]] - UV[F[:, 0]]
    det = t1[:, 0] * t2[:, 1] - t2[:, 0] * t1[:, 1]
    # (a triangle across a seam of the stitch coordinates, or a degenerate one, is no stitch cell)
    ok = (np.abs(det) > 1e-9) & (np.abs(t1).max(1) < 1.5) & (np.abs(t2).max(1) < 1.5)
    F, e1, e2, t1, t2, det = F[ok], e1[ok], e2[ok], t1[ok], t2[ok], det[ok]
    dpu = (e1 * t2[:, 1:2] - e2 * t1[:, 1:2]) / det[:, None]
    dpv = (e2 * t1[:, 0:1] - e1 * t2[:, 0:1]) / det[:, None]
    h = np.linalg.norm(dpv, axis=1)
    asp = np.linalg.norm(dpu, axis=1) / np.maximum(h, 1e-9)
    w = np.abs(det)
    num = np.zeros(len(V)); den = np.zeros(len(V)); nh = np.zeros(len(V))
    for k in range(3):
        np.add.at(num, F[:, k], w * asp); np.add.at(den, F[:, k], w); np.add.at(nh, F[:, k], w * h)
    has = den > 0
    out[has] = num[has] / den[has]
    hgt[has] = nh[has] / den[has]
    return out, hgt


def stitch_aspect(V, UV, F, on):
    """The first of `stitch_cells`: a stitch's width over its height, per vertex."""
    return stitch_cells(V, UV, F, on)[0]


_DEPTH_VS = """
#version 330
uniform mat4 mvp; in vec3 in_pos;
void main(){ gl_Position = mvp*vec4(in_pos,1.0); }
"""
_DEPTH_FS = """
#version 330
void main(){}
"""


# directions handled by one transform-feedback pass over the vertices: each pass costs a fetch and a write of every
# vertex whatever it computes, so eight depth maps at a time are cheaper than eight passes (GL 3.3 has 16+ units)
AO_BATCH = 8


def _ao_vs(k=AO_BATCH):
    """The vertex shader that adds the visibility of `k` directions to the running sums."""
    maps = "\n".join(f"uniform sampler2D depth_map{i};" for i in range(k))
    adds = "\n".join(f"    add(direction[{i}], mvp[{i}], depth_map{i});" for i in range(k))
    return """
#version 330
%s
uniform vec4 direction[%d];
uniform mat4 mvp[%d];
in vec3 position;
in vec3 normal;
in vec2 previous;
out vec2 totals;
void add(vec4 dir, mat4 m, sampler2D depth_map) {
    float w = max(dot(normal, dir.xyz), 0.0);
    if (w <= 0.0) return;
    totals.y += w;
    if (dir.w == 0.0) return;
    vec3 p = (m * vec4(position + normal * 0.35, 1.0)).xyz;
    ivec2 size = textureSize(depth_map, 0);
    ivec2 xy = clamp(ivec2((p.xy * 0.5 + 0.5) * vec2(size)), ivec2(0), size - 1);
    if (any(greaterThan(abs(p.xy), vec2(1.0))) ||
        p.z * 0.5 + 0.5 - 0.0008 <= texelFetch(depth_map, xy, 0).r)
        totals.x += w;
}
void main() {
    totals = previous;
%s
}
""" % (maps, k, k, adds)


def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, float); target = np.asarray(target, float); up = np.asarray(up, float)
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3] = s; M[1, :3] = u; M[2, :3] = -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def perspective(fov_deg, aspect, near, far):
    f = 1 / np.tan(np.radians(fov_deg) / 2)
    M = np.zeros((4, 4))
    M[0, 0] = f / aspect; M[1, 1] = f
    M[2, 2] = (far + near) / (near - far); M[2, 3] = 2 * far * near / (near - far)
    M[3, 2] = -1
    return M


def ortho(half, near, far):
    M = np.eye(4)
    M[0, 0] = M[1, 1] = 1 / half
    M[2, 2] = -2 / (far - near); M[2, 3] = -(far + near) / (far - near)
    return M


def _gl(m):
    return m.T.astype("f4").tobytes()


class Renderer:
    def __init__(self, size=900, ssaa=2):
        self.ctx = moderngl.create_standalone_context()
        self.size = size
        self.ss = ssaa
        self._eye_spans_new = []
        self.use_calibration = True      # calibrate.py measures the raw transfer curve with this off
        self.cal_out = cal_out_for(self.ctx.info.get("GL_RENDERER", ""))
        self.bump = 1.0                  # per-pixel stitch relief strength (0 = the mesh's own relief only)
        self.exposure = 0.56
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.dprog = self.ctx.program(vertex_shader=_DEPTH_VS, fragment_shader=_DEPTH_FS)
        self.hprog = self.ctx.program(vertex_shader=_FUZZ_VS, fragment_shader=fuzz.FS)
        for name, keys in (("look_a", ("VEIL", "RELIEF", "PLY", "SHEEN")), ("look_b", ("HEATHER", "DEEP"))):
            table = np.zeros((len(yarns.KINDS), 4), "f4")
            table[:, :len(keys)] = [[yarns.LOOK[k][q] for q in keys] for k in yarns.KINDS]
            self.prog[name].write(table.tobytes())
        self.ctx.enable(moderngl.DEPTH_TEST)

    # scene ------------------------------------------------------------------------------------------------
    def set_scene(self, parts, floor=True, ao_dirs=96):
        """ao_dirs: how many directions the light comes from; 0 = a bare scene for a quick picture to measure (its
        transparent render is the toy's own outline: no loose fibres round it, no shadow on the floor)."""
        self.bare = ao_dirs == 0
        # (a brushed coat is drawn as fine see-through hairs over the finished toy, not as the tubes of its mesh)
        given, coats = parts, [p for p in parts if p.get("fluff") and p.get("yarn") == "fur" and not self.bare]
        parts = [p for p in parts if not any(p is c for c in coats)]
        V = []; N = []; C = []; H = []; M = []; F = []; YARN = []; FLAT = []; off = 0
        self._eye_spans_new = []
        NB = []; UV = []; AMP = []
        CNT = []; DOWN = []; ROW = []; TINT = []; BASE = []; charts = []; n_rows = 0; ROWMM = []; POSTS = []
        for p in parts:
            # the stitches themselves (toy._mesh_piece): the counts of a vertex's round and its neighbours, the row of
            # its round in the chart of stitch colours, what is rubbed on the yarn (a blush), the chart's own colour
            n_p = len(p["V"])
            YARN.append(np.full(n_p, float(yarns.KINDS.index(p.get("yarn") or ("plush" if p.get("chenille") else "cotton")))))
            if p.get("PILE") is not None:           # (a coat on some of its stitches only)
                YARN[-1][p["PILE"]] = float(yarns.KINDS.index("fur"))
            CNT.append(p["CNT"] if "CNT" in p else np.tile([-1.0, 0.0, 0.0, 0.0], (n_p, 1)))
            DOWN.append(p.get("DOWN", np.zeros(n_p)))
            if p.get("CHART") is not None and not p.get("chenille"):
                r_ = np.asarray(p["ROW"], float)
                ROW.append(np.where(r_ >= 0, r_ + n_rows, -1.0)); BASE.append(p["CB"])
                charts.append(p["CHART"]); n_rows += len(p["CHART"])
            else:
                # (-2: no chart, and worked flat in turned rows)
                ROW.append(np.full(n_p, -2.0 if p.get("TURNED") else -1.0)); BASE.append(p["C"])
            ROWMM.append(np.full(n_p, float(p.get("ROW_MM", 0.0))))
            POSTS.append(np.isin(np.floor(CNT[-1][:, 0] + 0.01), p.get("TALL", ())))
            TINT.append(p["TINT"] if "TINT" in p else np.zeros((n_p, 4)))
            V.append(p["V"]); N.append(p["N"]); C.append(p["C"]); H.append(p["H"])
            FLAT.append(p["V"] - p["ROFF"] if "ROFF" in p else p["V"])
            M.append(np.full(len(p["V"]), float(p["mat"]))); F.append(p["F"] + off); off += len(p["V"])
            # per-pixel stitch relief (yarn pieces made by toy._mesh_piece): base normal, stitch coords, amplitude
            nb = p.get("NB")
            eye = p.get("EYE")
            if eye is not None:
                # a safety eye (toy._eye): the lens picture is drawn per pixel. Its attributes ride in the slots a
                # plastic mesh does not use: in_nb = the iris colour, in_uv = the gaze-plane coordinates,
                # in_amp = the pupil's share (1 = a plain black bead), 2 on the glints; in_h = 1 with glints
                n_v, n_d = len(p["V"]), int(eye["n_dome"])
                iris = np.zeros(3) if eye.get("iris") is None else np.asarray(eye["iris"], float)
                if self.use_calibration:
                    iris = calibrated(iris, self.cal_out, smooth=True)
                NB.append(np.tile(iris, (n_v, 1)))
                UV.append(p["UV"])
                amp = np.full(n_v, 2.0); amp[:n_d] = float(eye.get("pupil", 1.0)) if eye.get("iris") is not None else 1.0
                AMP.append(amp)
                # (its catchlight's radius in the picture's own scale, + 1 when it has a second one)
                H[-1] = np.full(n_v, float(eye.get("glint", 0.0)))
                # (in_col.r of the dome = its own radial coordinate, 0 at the dome's centre .. 1 at its rim)
                cc = np.array(C[-1], float); cc[:n_d, 0] = eye["rho"]; C[-1] = cc
                self._eye_spans_new.append((off - n_v, off - n_v + n_d))
                continue
            NB.append(nb if nb is not None else p["N"])
            # (embroidery floss: mm along the strand and the angle round it, for its twist; felt: mm on its sheet)
            UV.append(p["UV"] if ((nb is not None or p["mat"] >= 2) and "UV" in p) else np.zeros((len(p["V"]), 2)))
            AMP.append(p["AMP"] * self.bump if (nb is not None and "AMP" in p) else np.zeros(len(p["V"])))
        V = np.concatenate(V); N = np.concatenate(N)
        # a brushed halo (toy._fluff) is framed with the toy, not as its outline: a fluffy coat must not shrink it
        solid = [p["V"] for p in parts if not p.get("fluff")]
        SV = np.concatenate(solid) if solid else V
        lo, hi = SV.min(0), SV.max(0)
        self.center = (lo + hi) / 2
        self.radius = float(np.linalg.norm(hi - lo) / 2)
        self.card_az = card_azimuth(SV)
        n_obj = len(V)
        self.floor = bool(floor)
        if floor:
            # (its shade is drawn per pixel: two triangles are enough)
            corner = self.radius * 6 * np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, 1], [1, 0, -1]])
            gv = corner + [self.center[0], FLOOR_Y, self.center[2]]
            gf = np.array([[0, 1, 2], [0, 2, 3]])
            NB.append(np.tile([0, 1.0, 0], (len(gv), 1))); UV.append(np.zeros((len(gv), 2))); AMP.append(np.zeros(len(gv)))
            CNT.append(np.tile([-1.0, 0.0, 0.0, 0.0], (len(gv), 1))); ROW.append(np.full(len(gv), -1.0))
            DOWN.append(np.zeros(len(gv)))
            TINT.append(np.zeros((len(gv), 4))); BASE.append(np.tile([0.9, 0.9, 0.9], (len(gv), 1)))
            YARN.append(np.zeros(len(gv)))
            FLAT.append(gv)
            V = np.vstack([V, gv]); N = np.vstack([N, np.tile([0, 1.0, 0], (len(gv), 1))])
            C.append(np.tile([0.9, 0.9, 0.9], (len(gv), 1))); H.append(np.ones(len(gv))); M.append(np.full(len(gv), 4.0))
            F.append(gf + off)
        self.V = V.astype("f4"); self.N = N.astype("f4")
        self._over = None                         # (the toy's points, that throw its shadow: made with the first view)
        self.NB = np.concatenate(NB).astype("f4"); self.UV = np.concatenate(UV).astype("f4")
        self.AMP = np.concatenate(AMP).astype("f4")
        # (measured on the fabric itself: up and down over its own relief a stitch is a quarter longer)
        asp, hgt = stitch_cells(np.concatenate(FLAT), self.UV, np.concatenate(F), self.AMP > 0)
        self.ASP = asp.astype("f4")
        # how tall a stitch is against a plain round of its yarn (a shell's double crochets: 2 and more), as stuffed fabric
        # has it: most of a toy's rounds are a good tenth taller than the flat gauge
        plain = np.concatenate(ROWMM + [np.zeros(len(self.V) - sum(map(len, ROWMM)))])
        tall = np.where((plain > 0) & (hgt > 0), hgt / np.maximum(plain, 1e-6), 1.0)
        # (a plain round stretched tall over a brim is still made of arches: only tall stitches stand on posts)
        posts = np.concatenate(POSTS + [np.zeros(len(self.V) - sum(map(len, POSTS)), bool)])
        most = (plain > 0) & (hgt > 0) & ~posts
        tall = tall / (np.median(tall[most]) if most.any() else 1.0)
        self.TALL = np.where(posts, tall, np.minimum(tall, PLAIN_TALL)).astype("f4")
        C = np.concatenate(C)
        # inverse of the measured transfer curve (calibrate.py): dark yarns otherwise come out lifted by the
        # studio's ambient and sheen; applied to everything but the floor
        Mcat = np.concatenate(M)
        obj = Mcat != 4                              # (4: the floor)
        self.shade = self._shade(C[:n_obj], Mcat[:n_obj])
        keep = [C[a:b, 0].copy() for a, b in self._eye_spans_new]
        kind = np.concatenate(YARN)
        knit = (Mcat < 0.5) & (self.AMP > 0) & (kind != yarns.KINDS.index("plush"))
        if self.use_calibration:
            C[knit] = calibrated(C[knit], self.cal_out)
            spun = ((Mcat < 0.5) | ((Mcat > 1.5) & (Mcat < 3.5))) & ~knit        # (a pile, a loose strand, floss, felt)
            C[spun] = yarn_seen(C[spun], lit=False)
            C[obj & ~knit] = calibrated(C[obj & ~knit], self.cal_out, smooth=True)
        for (a, b), k in zip(self._eye_spans_new, keep):
            C[a:b, 0] = k
        self.C = C.astype("f4"); self.H = np.concatenate(H).astype("f4")
        self.CNT = np.concatenate(CNT).astype("f4"); self.ROW = np.concatenate(ROW).astype("f4")
        self.DOWN = np.concatenate(DOWN).astype("f4")
        self._set_chart(charts, np.concatenate(TINT), np.concatenate(BASE), C)
        self.M = np.concatenate(M).astype("f4"); self.F = np.concatenate(F).astype("i4")
        self.YARN = kind.astype("f4")
        self.n_obj = n_obj
        self.F_obj = np.concatenate(F[:len(parts)]).astype("i4")
        self.AO = self._bake_ao(ao_dirs).astype("f4")
        # (a bare scene is measured: no floor, and nothing of it on the toy)
        self.on_table = self.floor and not self.bare
        # how much of the table's light gets to each vertex, and how much of the sky the toy hides from the table under it
        self.TABLE = np.zeros((len(self.V), 2), "f4")
        self._under = self._sky_hidden() if self.on_table else None
        if self.on_table:
            self.TABLE[:, 0] = self._bake_table(min(-(-ao_dirs // 4), 16))
            mat = self._mats(parts)
            # (the furrows of a saucer's upper side look sideways, and still see no table)
            for on, N, below in ((mat, self.NB, self._under), (~mat, self.N, self._sky_hidden(~mat) if mat.any() else self._under)):
                self.TABLE[:n_obj, 1][on] = self._under_vertices(self.V[:n_obj][on], N[:n_obj][on], below)
        self._upload()
        # the loose fibres of the yarns, and the pile of a brushed coat
        curls = (self.YARN == yarns.KINDS.index("teddy"))
        fabric = (self.M < 0.5) & np.where(curls, self.H > 2.5, self.AMP > 0)
        F_ = self.F_obj[fabric[self.F_obj].all(axis=1)]
        row = float(np.median(plain[plain > 0])) if (plain > 0).any() else 3.6
        glass = self.V[(self.M == 1) | (self.M > 4)]
        kinds = self.YARN[F_[:, 0]].astype(int) if len(F_) and not self.bare else np.zeros(0, int)
        light = np.column_stack([self.AO, self.TABLE])
        self.hairs = fuzz.joined([
            fuzz.fibres(self.V, self.NB, self.C, light, F_[kinds == k], row, yarns.KINDS[k], clear=glass)
            for k in np.unique(kinds)] + [self._pile(p, light) for p in coats])
        self._upload_hairs()
        if coats:
            self.AO, self.ASP = self._with_coats(given, self.AO, True), self._with_coats(given, self.ASP, False)

    @staticmethod
    def _strands(p):
        """The paths of a brushed coat's strands (toy._fluff): (strands, points, 3), and how many sides their tubes have."""
        n, m, sides = len(p["FIBRES"]), int(p["FIBRES"][0, 1]), int(p["FIBRES"][0, 2])
        return np.asarray(p["V"], float).reshape(n, m, sides, 3).mean(axis=2), sides

    def _roots(self, P):
        """The drawn vertex next to the root of each of the strands P."""
        return cKDTree(self.V[:self.n_obj]).query(P[:, 0])[1]

    def _pile(self, p, light):
        """The hairs of a brushed coat from the strands of its mesh, each as open to the light as the fabric it grows
        from."""
        P, sides = self._strands(p)
        n, m = P.shape[:2]
        N = np.asarray(p["N"], float).reshape(n, m * sides, 3).mean(axis=1)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        C = np.asarray(p["C"], float).reshape(n, m, sides, 3).mean(axis=2)
        if not p.get("TIPS"):
            C = C.mean(axis=1)
        if self.use_calibration:
            C = calibrated(yarn_seen(C.reshape(-1, 3), lit=False), self.cal_out, smooth=True).reshape(C.shape)
        return fuzz.combed(P, N, C, light[self._roots(P)], spiky=float(p.get("SPIKY", 0.0)), locks=float(p.get("LOCKS", 0.0)),
                           apart=float(p.get("APART", 0.0)))

    def _with_coats(self, parts, drawn, light):
        """A value per drawn vertex as one per vertex of all the `parts` of the scene, the floor's last: what
        export.to_glb reads. A coat's strands are not drawn themselves; they get their fabric's, for its light darker
        at the root."""
        out, off = [], 0
        for p in parts:
            if p.get("fluff") and p.get("yarn") == "fur":
                P, sides = self._strands(p)
                near = np.repeat(drawn[self._roots(P)][:, None], P.shape[1], axis=1)
                if light:
                    near = near * np.interp(np.linspace(0, 1, P.shape[1]), [0, 1], [0.6, 1.0])
                out.append(np.repeat(near.reshape(-1), sides))
            else:
                out.append(drawn[off:off + len(p["V"])])
                off += len(p["V"])
        return np.concatenate(out + [drawn[off:]]).astype("f4")

    def _set_chart(self, charts, tint, base, C):
        """The colour of every stitch as a texture (a row per round, a texel per stitch), and per vertex what the
        mesh's colour has over its stitch's: the blush rubbed on it (TINT) and the shade of a seam (SHADE)."""
        cal = (lambda c: calibrated(c, self.cal_out)) if self.use_calibration else (lambda c: np.asarray(c, float))
        wide = max((len(r) for ch in charts for r in ch), default=1)
        rows = [r for ch in charts for r in ch] or [np.zeros((1, 3))]
        tex = np.zeros((len(rows), wide, 3), "f4")
        for i, r in enumerate(rows):
            tex[i, :len(r)] = cal(np.asarray(r, float))
        if getattr(self, "chart_tex", None) is not None:
            self.chart_tex.release()
        self.chart_tex = self.ctx.texture((wide, len(rows)), 3, tex.tobytes(), dtype="f4")
        self.chart_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        a = tint[:, 3:4]
        on = a[:, 0] > 0
        rub = np.zeros((len(tint), 3))
        if on.any():
            rub[on] = cal(tint[on, :3] / a[on]) * a[on]
        self.TINT = np.hstack([rub, a]).astype("f4")
        has = self.ROW > -0.5
        shade = np.ones((len(base), 3))
        if has.any():
            plain = rubbed(cal(base[has]), rub[has] / np.maximum(a[has], 1e-6), a[has])
            shade[has] = np.clip((C[has] + 0.004) / (plain + 0.004), 0.0, 1.6)
        self.SHADE = shade.astype("f4")

    def release(self):
        for k in ("vao", "vbo", "ibo", "vao_d", "vbo_d", "ibo_d"):
            o = getattr(self, k, None)
            if o is not None:
                o.release()
                setattr(self, k, None)

    def _upload(self):
        ctx = self.ctx
        self.release()
        data = np.hstack([self.V, self.N, self.C, self.AO[:, None], self.TABLE, self.H[:, None], self.M[:, None],
                          self.NB, self.UV, self.AMP[:, None], self.ASP[:, None], self.TALL[:, None],
                          self.CNT, self.DOWN[:, None], self.ROW[:, None], self.TINT, self.SHADE, self.YARN[:, None]]).astype("f4")
        self.vbo = ctx.buffer(data.tobytes())
        self.ibo = ctx.buffer(self.F.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 3f 3f 1f 1f 3f 2f 1f 2f 4f 1f 1f 4f 3f 1f",
                                                 "in_pos", "in_nrm", "in_col", "in_ao", "in_h", "in_mat",
                                                 "in_nb", "in_uv", "in_amp", "in_asp",
                                                 "in_cnt", "in_down", "in_row", "in_tint", "in_shade", "in_yarn")], self.ibo)
        self.vbo_d = ctx.buffer(self.V.tobytes())
        self.ibo_d = ctx.buffer(self.F_obj.tobytes())
        self.vao_d = ctx.vertex_array(self.dprog, [(self.vbo_d, "3f", "in_pos")], self.ibo_d)

    def _upload_hairs(self):
        for k in ("vao_h", "vbo_h", "ibo_h"):
            if getattr(self, k, None) is not None:
                getattr(self, k).release()
            setattr(self, k, None)
        h = self.hairs
        if h is None:
            return
        self.vbo_h = self.ctx.buffer(np.hstack([h[k] for k in ("P", "T", "N", "C", "AO", "ALONG", "LOOK")]).astype("f4")
                                     .tobytes())
        self.ibo_h = self.ctx.buffer(h["F"].tobytes())
        self.vao_h = self.ctx.vertex_array(self.hprog, [(self.vbo_h, "3f 3f 3f 3f 3f 2f 2f", "in_pos", "in_tan",
                                                         "in_nrm", "in_col", "in_ao", "in_along", "in_look")], self.ibo_h)

    def _draw_hairs(self, fbo, uniforms):
        """The yarn's loose fibres over the finished toy: see-through, hidden by what is in front of them."""
        if self.vao_h is None:
            return
        for k, v in uniforms.items():
            if isinstance(v, bytes):
                self.hprog[k].write(v)
            else:
                self.hprog[k].value = v
        ctx = self.ctx
        if len(self.hairs["MID"]) > fuzz.DENSE:
            # (a dense pile is laid from the back to the front, or the hairs behind shine through those before them)
            away = np.linalg.norm(self.hairs["MID"] - np.asarray(uniforms["cam"], "f4"), axis=1)
            self.ibo_h.write(self.hairs["F"][np.argsort(np.repeat(-away, self.hairs["PER"]), kind="stable")].tobytes())
        fbo.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        self.vao_h.render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)
        fbo.depth_mask = True

    def _depth_target(self, res, slot=0):
        """The depth map `slot` and its framebuffer, made once and kept."""
        if getattr(self, "_dres", None) != res:
            self._dmaps, self._dres = [], res
        while len(self._dmaps) <= slot:
            tex = self.ctx.depth_texture((res, res))
            tex.compare_func = ""
            self._dmaps.append((tex, self.ctx.framebuffer(depth_attachment=tex)))
        return self._dmaps[slot]

    def _draw_depth(self, d, res, slot=0):
        """Orthographic depth map of the toy seen from direction d (looking along -d)."""
        c = self.center; R = self.radius * 1.15
        eye = c + d * R * 3
        up = (0, 1, 0) if abs(d[1]) < 0.95 else (0, 0, 1)
        view = look_at(eye, c, up)
        proj = ortho(R, R * 1.0, R * 5.0)
        mvp = proj @ view
        fbo = self._depth_target(res, slot)[1]
        fbo.use(); fbo.clear(depth=1.0)
        self.dprog["mvp"].write(_gl(mvp))
        self.vao_d.render(moderngl.TRIANGLES)
        return mvp

    def _depth_view(self, d, res):
        mvp = self._draw_depth(d, res)
        depth = np.frombuffer(self._depth_target(res)[0].read(alignment=1), dtype="f4").reshape(res, res)
        return mvp, depth

    def _ao_feedback(self, dirs, res, floor=True):
        """Accumulate per-vertex visibility on GL 3.3. Read back just the final sums."""
        ctx = self.ctx
        with ExitStack() as resources:
            def keep(obj):
                resources.callback(obj.release)
                return obj

            prog = keep(ctx.program(vertex_shader=_ao_vs(), varyings=["totals"]))
            for i in range(AO_BATCH):
                prog[f"depth_map{i}"].value = i
            n = len(self.V)
            normals = keep(ctx.buffer(np.ascontiguousarray(self.N)))
            accum = [keep(ctx.buffer(reserve=n * 8)) for _ in range(2)]
            accum[0].clear()
            inputs = [keep(ctx.vertex_array(prog, [
                (self.vbo_d, "3f", "position"), (normals, "3f", "normal"),
                (sums, "2f", "previous"),
            ])) for sums in accum]
            # The previous camera pass may have released its framebuffer.
            # Bind a live target before creating another one. GL 3.3 requires
            # an attachment even though transform feedback writes no pixels.
            self._depth_target(res)[1].use()
            pixel = keep(ctx.renderbuffer((1, 1)))
            scratch = keep(ctx.framebuffer(color_attachments=[pixel]))
            current = 0
            for k in range(0, len(dirs), AO_BATCH):
                batch = np.zeros((AO_BATCH, 4))      # a zero direction adds nothing (the last pass may be short)
                mvps = [np.eye(4)] * AO_BATCH
                for i, d in enumerate(dirs[k:k + AO_BATCH]):
                    # Classify on the CPU before rounding directions to float32.
                    above = not floor or d[1] >= -0.02
                    batch[i] = (*d, float(above))
                    if above:
                        mvps[i] = self._draw_depth(d, res, slot=i)
                # Never sample an attachment of the bound framebuffer.
                scratch.use()
                for i in range(AO_BATCH):
                    self._depth_target(res, i)[0].use(i)
                prog["direction"].write(batch.astype("f4").tobytes())
                prog["mvp"].write(b"".join(_gl(m) for m in mvps))
                inputs[current].transform(accum[1 - current], mode=moderngl.POINTS, vertices=n)
                current = 1 - current
            sums = np.frombuffer(accum[current].read(), dtype="f4").reshape(n, 2)
            self._depth_target(res)[1].use()
            return sums.T

    def _bake_ao(self, n_dirs, res=1024):
        """How open to the light of the room round it each drawn vertex is, 0..1. The floor keeps out what comes from
        below the horizon."""
        k = np.arange(n_dirs) + 0.5                     # Fibonacci sphere directions
        num, den = self._seen(1 - 2 * k / n_dirs, k, res, True)
        ao = np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)
        return np.clip(ao, 0, 1) ** 0.8

    def _bake_table(self, n_dirs, res=1024):
        """How much of the table under it each drawn vertex sees past the toy's other parts, 0..1: the light that comes
        up from the table."""
        k = np.arange(n_dirs) + 0.5
        num, den = self._seen(-0.15 - 0.85 * k / n_dirs, k, res, False)
        return np.clip(num / np.maximum(den, 1e-9), 0, 1)

    def _seen(self, up, turn, res, floor):
        """Per drawn vertex the light that gets to it past the toy from directions of these heights (-1..1), each a golden
        angle further round than the one before, and what it would be without the toy. floor: none comes from below."""
        # temporary upload for depth renders
        self.release()
        self.vbo_d = self.ctx.buffer(self.V.tobytes())
        self.ibo_d = self.ctx.buffer(self.F_obj.tobytes())
        self.vao_d = self.ctx.vertex_array(self.dprog, [(self.vbo_d, "3f", "in_pos")], self.ibo_d)
        self.ctx.enable(moderngl.DEPTH_TEST)
        phi = np.arccos(up); th = np.pi * (1 + 5 ** 0.5) * turn
        dirs = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], -1)
        if len(dirs):
            try:
                return self._ao_feedback(dirs, res, floor)
            except moderngl.Error:
                # Preserve the original readback path if the driver rejects feedback.
                self.ctx.disable(moderngl.RASTERIZER_DISCARD)
        P = self.V.astype(float) + self.N.astype(float) * 0.35
        Nn = self.N.astype(float)
        Ph = np.hstack([P, np.ones((len(P), 1))])
        num = np.zeros(len(P)); den = np.zeros(len(P))
        for d in dirs:
            w = np.clip(Nn @ d, 0, None)
            if floor and d[1] < -0.02:
                den += w           # the floor blocks everything below the horizon
                continue
            mvp, depth = self._depth_view(d, res)
            # only the vertices that face this direction count (w = 0 adds nothing to num or den)
            sel = np.flatnonzero(w > 0)
            w = w[sel]
            # the depth projection is orthographic: w of the clip coordinates is 1, no perspective divide
            ndc = Ph[sel] @ mvp.T
            x = np.clip(((ndc[:, 0] * 0.5 + 0.5) * res).astype(int), 0, res - 1)
            y = np.clip(((ndc[:, 1] * 0.5 + 0.5) * res).astype(int), 0, res - 1)
            z = ndc[:, 2] * 0.5 + 0.5
            # outside this depth view nothing of the toy is in the way (clamping to the edge pixel would read
            # the toy's own border depth there: blocky false occlusion over the far floor, cut by straight edges)
            out = (np.abs(ndc[:, 0]) > 1) | (np.abs(ndc[:, 1]) > 1)
            vis = ((z - 0.0008 <= depth[y, x]) | out).astype(float)
            num[sel] += w * vis; den[sel] += w
        return num, den

    def _shade(self, C, mat):
        """How much of each of the table's colours its shade takes, as powers of what is left of the light: it is warm, and
        the colour the toy has near the table glows in it. C, mat: the drawn vertices' colours (as given) and materials."""
        y = self.V[:len(C), 1]
        cloth = (mat != 1) & (mat < 4)                            # (an eye's vertices hold other things than a colour)
        up = (y - y.min()) / max(float(np.ptp(y)), 1e-6)
        glow = (np.exp(-up / 0.1) * cloth) @ np.clip(C, 0.0, 1.0) ** 2.2
        less = np.array([FLOOR["LESS"], FLOOR["NEARER"]]) * (1.0 - FLOOR["GLOW"] * (glow / max(glow.max(), 1e-6)) ** (1 / 2.2))
        return less / less.max(axis=1, keepdims=True)

    def _mats(self, parts):
        """Which vertices are of a flat thing on the table that the rest of the toy stands on (a saucer, a rug): to the rest
        it is the table. (The cup saw the dark under its saucer and was brown up to its third round.)"""
        out = []
        for p in parts:
            low, size = p["V"][:, 1].min() - self.V[:self.n_obj, 1].min(), np.ptp(p["V"], axis=0)
            wide = max(size[0], size[2])
            out.append(np.full(len(p["V"]), low < 2.0 and size[1] < 0.2 * wide and wide > 0.8 * self.radius))
        out = np.concatenate(out)
        return out & ~out.all()                     # (nothing stands on a coaster that is the whole toy)

    def _points(self, apart, of=None):
        """Points all over the toy (or only the vertices `of` it), some `apart` mm from each other: x, the height over the
        floor, z."""
        V, F = self.V[:self.n_obj].astype(float), self.F_obj
        if of is not None:
            V, F = V[of], (np.cumsum(of) - 1)[F[of[F].all(axis=1)]]
        a, b, c = (V[F[:, i]] for i in range(3))
        # (a wide triangle, a board's or a felt's, has points between its corners too)
        size = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        wide = np.repeat(np.arange(len(size)), (2.0 * size / apart ** 2).astype(int))
        s, t = np.random.default_rng(3).uniform(size=(2, len(wide), 1))
        s = np.sqrt(s)
        P = np.concatenate([V, a[wide] * (1 - s) + b[wide] * s * (1 - t) + c[wide] * s * t])
        cell = np.floor((P - P.min(axis=0)) / apart).astype(np.int64) @ np.array([1, 1 << 20, 1 << 40])
        P = P[np.unique(cell, return_index=True)[1]]
        P[:, 1] = np.maximum(P[:, 1] - FLOOR_Y, 0.0)
        return P.astype("f4")

    def _hidden(self, points, ways, half, n):
        """The share of these ways to the light (dx, dy, dz) that the toy hides from each of n x n spots of the floor, in a
        square of half-width `half` round it. Down each of them the toy's points slide until they lie on the floor."""
        from scipy.ndimage import gaussian_filter
        spot = 2 * half / n
        x, y, z = points.T
        x, z = (x - self.center[0]) / spot + 0.5 * n - 0.5, (z - self.center[2]) / spot + 0.5 * n - 0.5
        wide = n + 3                                 # (what falls beside the square lies in a margin round it)
        hidden = np.zeros(wide * wide, "f4")
        for dx, dy, dz in ways.astype("f4"):
            slide = y / (max(dy, 0.12) * spot)
            u, v = (np.clip(a, -1, n).astype(int) + 1 for a in (x - dx * slide, z - dz * slide))
            at = v * wide + u
            there = np.zeros(wide * wide, bool)
            for k in (0, 1, wide, wide + 1):         # (a point is as wide as the gaps between them)
                there[at + k] = True
            hidden += there
        return gaussian_filter(hidden.reshape(wide, wide)[1:n + 1, 1:n + 1] / len(ways), 1.5)

    def _sky_hidden(self, of=None, n=256, rays=96):
        """The share of the sky's light that the toy (or only the vertices `of` it) hides from the floor under and round it,
        over a square of half-width self.radius * REACH[1]: 1 where they touch."""
        half = self.radius * REACH[1]
        a, b = _spiral(rays)
        sky = np.stack([a, np.sqrt(1.0 - a * a - b * b), b], 1)       # (light from right above counts most)
        return self._hidden(self._points(2.2 * half / n, of), sky, half, n)

    def _under_vertices(self, V, N, below):
        """_sky_hidden (`below`) of the floor that these points look down on: right below them, and the wider a patch of it
        the higher up they are. What looks up sees none of it."""
        from scipy.ndimage import gaussian_filter, map_coordinates
        n = len(below)
        spot = 2 * self.radius * REACH[1] / n
        wide = 1.5 * 2.0 ** np.arange(5)
        maps = np.stack([below] + [gaussian_filter(below, w, truncate=3.0) for w in wide])
        up = np.maximum((V[:, 1] - FLOOR_Y) / spot, 0.1)
        x, z = ((V[:, k] - self.center[k]) / spot + 0.5 * n - 0.5 for k in (0, 2))
        hidden = map_coordinates(maps, [np.clip(np.log2(up / wide[0]) + 1.0, 0.0, len(wide)), z, x], order=1)
        # (from higher up than the widest patch it is an ever smaller part of the floor in sight)
        return hidden * np.minimum(1.0, wide[-1] / up) ** 2 * (1.0 - _step(-0.5, 0.7, N[:, 1]))

    def _cast(self, window, n=320, rays=40):
        """The toy's shadow in the light of a wide window (`window`: the way to its middle), over a square of half-width
        self.radius * REACH[0] round the toy: the share of the window that the toy hides from each spot of the floor."""
        half = self.radius * REACH[0]
        if self._over is None:
            self._over = self._points(2.2 * half / n)
        side = np.cross([0.0, 1.0, 0.0], window)
        side /= np.linalg.norm(side)
        a, b = FLOOR["WIDE"] * _spiral(rays)
        ways = window + a[:, None] * side + b[:, None] * np.cross(window, side)
        # (it is gone before the square ends)
        t = (np.arange(n) + 0.5) / n * 2 - 1
        return self._hidden(self._over, ways, half, n) * (1.0 - _step(0.66, 1.0, np.hypot(t, t[:, None])))

    def _floor_maps(self, window):
        """The two textures of the floor's shade (floor_cast, floor_below), empty ones where no floor is seen."""
        out = []
        if window is None:
            maps = [np.zeros((1, 1))] * 2
        else:
            maps = [self._cast(window), FLOOR["BELOW"] * self._under ** FLOOR["TIGHT"]]
        for m in maps:
            tex = self.ctx.texture(m.shape[::-1], 1, m.astype("f4").tobytes(), dtype="f4")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            out.append(tex)
        return out

    # render -----------------------------------------------------------------------------------------------
    def render(self, az_deg=0.0, elev_deg=8.0, fov=26.0, bg="#f3ece2", fit=1.0, target=None, radius=None,
               transparent=False):
        """target / radius (optional): frame a part of the scene (a head close-up) instead of the whole toy.
        transparent: RGBA image - the toy opaque, the backdrop clear, the floor reduced to its soft contact
        shadow (semi-transparent), for site previews over any colour. Same lighting and colours as the studio
        render; the backdrop colour still tints the ambient bounce via `bg`."""
        S = self.size * self.ss
        ctx = self.ctx
        tc = self.center.copy() if target is None else np.asarray(target, float)
        rad = self.radius if radius is None else float(radius)
        a = np.radians(az_deg); e = np.radians(elev_deg)
        fwd = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        dist = rad * fit / np.tan(np.radians(fov) / 2) * 1.05
        eye = tc + fwd * dist
        far = dist * 4 if radius is None else dist * 4 + self.radius * 2
        view = look_at(eye, tc); proj = perspective(fov, 1.0, dist * 0.2, far)
        c = self.center.copy()
        mvp = proj @ view
        # lights in camera space: key upper-left-front, fill right, rim behind
        right = np.cross(-fwd, [0, 1, 0]); right /= np.linalg.norm(right)
        up = np.array([0, 1.0, 0])

        def cam_dir(x, y, z):
            v = x * right + y * up + z * fwd
            return v / np.linalg.norm(v)
        key = cam_dir(-0.55, 0.75, 0.6); fill = cam_dir(0.8, 0.15, 0.5); rim = cam_dir(0.3, 0.5, -0.9)
        # shadow map from the key light
        res = 2048
        R = self.radius * 1.4
        lview = look_at(c + key * R * 3, c, (0, 1, 0) if abs(key[1]) < 0.95 else (0, 0, 1))
        lmvp = ortho(R * 1.2, R * 0.5, R * 6) @ lview
        stex = ctx.depth_texture((res, res)); sfbo = ctx.framebuffer(depth_attachment=stex)
        # read as plain depths (the shader compares them itself): with the texture's compare mode left on, a
        # sampler2D read is undefined, and software GL returns 0 = everything in shadow
        stex.compare_func = ""
        sfbo.use(); sfbo.clear(depth=1.0)
        self.dprog["mvp"].write(_gl(lmvp)); self.vao_d.render(moderngl.TRIANGLES)
        maps = self._floor_maps(cam_dir(*FLOOR["WINDOW"]) if self.on_table else None)
        # main pass
        col_rb = ctx.renderbuffer((S, S)); dep_rb = ctx.depth_renderbuffer((S, S))
        fbo = ctx.framebuffer(color_attachments=[col_rb], depth_attachment=dep_rb)
        fbo.use()
        bgc = np.array([int(bg[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
        fbo.clear(*bgc, 0.0 if transparent else 1.0)
        stex.use(0)
        p = self.prog
        p["mvp"].write(_gl(mvp)); p["light_mvp"].write(_gl(lmvp)); p["cam"].value = tuple(eye)
        p["key_dir"].value = tuple(key); p["fill_dir"].value = tuple(fill); p["rim_dir"].value = tuple(rim)
        p["shadow_map"].value = 0; p["shadow_texel"].value = 1.0 / res
        self.chart_tex.use(1); p["chart"].value = 1
        for i, name in enumerate(("floor_cast", "floor_below")):
            maps[i].use(2 + i); p[name].value = 2 + i
        p["floor_ext"].value = tuple(float(self.radius * k) for k in REACH)
        p["floor_shade"].write(self.shade.astype("f4").tobytes())
        p["bg_col"].value = tuple(bgc); p["exposure"].value = float(self.exposure); p["floor_fade"].value = float(self.radius * 3.2)
        p["transparent"].value = (2.0 if self.bare else 1.0) if transparent else 0.0
        p["floor_c"].value = (float(self.center[0]), float(self.center[2])); p["shadow_r"].value = float(self.radius * 1.5)
        p["frame_px"].value = float(S); p["px_drawn"].value = float(self.ss)
        self.vao.render(moderngl.TRIANGLES)
        self._draw_hairs(fbo, {"mvp": _gl(mvp), "light_mvp": _gl(lmvp), "cam": tuple(eye), "key_dir": tuple(key),
                               "fill_dir": tuple(fill), "rim_dir": tuple(rim), "shadow_map": 0,
                               "exposure": float(self.exposure), "px": 0.5 * S * float(proj[1, 1])})
        if transparent:
            img = np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape(S, S, 4)[::-1]
            # downsample premultiplied, or the clear backdrop bleeds dark fringes into the edges
            im = Image.fromarray(img, "RGBA").convert("RGBa")
            if self.ss > 1:
                im = im.resize((self.size, self.size), Image.LANCZOS)
            im = im.convert("RGBA")
        else:
            img = np.frombuffer(fbo.read(components=3), dtype=np.uint8).reshape(S, S, 3)[::-1]
            im = Image.fromarray(img)
            if self.ss > 1:
                im = im.resize((self.size, self.size), Image.LANCZOS)
        for o in (fbo, col_rb, dep_rb, sfbo, stex, *maps):
            o.release()
        return im

    def azimuth(self, view):
        """From where one of VIEW_NAMES sees the toy of the scene (degrees)."""
        return self.card_az if view == "card" else VIEWS[view]

    def views(self, out_prefix=None, which=("front", "34", "side", "back"), **kw):
        ims = {}
        if not out_prefix:
            return {v: self.render(self.azimuth(v), **kw) for v in which}
        # GL stays on its owning thread. Encode the last view while drawing the next.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="png") as pool:
            pending = []
            for v in dict.fromkeys(which):
                ims[v] = self.render(self.azimuth(v), **kw)
                pending.append(pool.submit(ims[v].save, f"{out_prefix}{v}.png", compress_level=2))
            for job in pending:
                job.result()
        return ims


def sheet(images, labels=None, ref=None, size=420):
    """Horizontal sheet; optional reference image first."""
    tiles = []
    if ref is not None:
        r = ref.copy(); r.thumbnail((size * 2, size))
        tiles.append(r)
    for im in images:
        t = im.copy(); t.thumbnail((size, size)); tiles.append(t)
    W = sum(t.width for t in tiles) + 8 * (len(tiles) - 1)
    out = Image.new("RGB", (W, size), (255, 255, 255))
    x = 0
    for t in tiles:
        out.paste(t, (x, (size - t.height) // 2)); x += t.width + 8
    return out
