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
# measured by calibrate.py (input grey -> rendered lit-front grey, sRGB); its inverse is applied to colours
CAL_IN = np.array([0.0, 0.05, 0.169, 0.287, 0.406, 0.525, 0.644, 0.762, 0.881, 1.0])
# (re-measured 2026-12-23 on llvmpipe, the server's backend, for the plump rows of single crochet; exposure 0.56,
# yarn-lit folds, warm holes and shadows, the hue-true inverse below. White yarn's lit front is 0.957: a lit cream of
# the concepts (#f8ebd7) is within reach, and white yarn still keeps its stitch shading. Another backend: cal_out_for.)
CAL_OUT = np.array([0.0, 0.078, 0.18, 0.29, 0.416, 0.537, 0.667, 0.8, 0.918, 0.957])


# the share of a colour's saturation the albedo keeps (measured by calibrate.py on the CHECK yarns)
CAL_SAT = 0.98
# and how much richer a pale bright yarn renders than its albedo (yarn lights yarn the more the paler it is): the
# exponent 1 + CAL_K * m^CAL_N * q on a channel's ratio q to the strongest channel m. Fitted on calibrate.CHECK
# (18 yarns, every one within 6/255 on llvmpipe; refitted 2026-12-23 for the plump rows and their warm holes).
CAL_K, CAL_N = 0.65, 6.0
CAL_WHITE = 0.12                # how much of what a colour is above 0.88 is left out: room for the stitches of a white yarn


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


def calibrated(C, cal_out=None):
    """Yarn colours (sRGB 0..1, [n x] 3) -> the albedo that renders as them: the inverse of the measured curve, taken
    at the colour's strongest channel, the other two keeping their ratio to it. Per channel, any channel above the
    curve's top was clipped while the others were not: a cream lost its red against its green and came out
    yellow-green, and so did every pale warm yarn, pink and yellow. A colour brighter than white yarn can render
    comes out as bright as it can be, in its own hue."""
    C = np.asarray(C, float)
    m = np.maximum(C.max(axis=-1, keepdims=True), 1e-4)
    # (yarn lit by yarn in the stitch grooves renders a colour a touch richer than its albedo: taken out here)
    C = m - (m - C) * CAL_SAT
    q = np.maximum(C, 1e-6) / m
    C = m * q ** (1.0 / (1.0 + CAL_K * m ** CAL_N * q))
    # (white yarn is photographed a little under paper white, or its stitches drown in the light)
    seen = m - CAL_WHITE * np.maximum(m - 0.88, 0.0)
    return np.clip(C * (np.interp(seen, CAL_OUT if cal_out is None else cal_out, CAL_IN) / m), 0.0, 1.0)


_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in float in_ao; in float in_h; in float in_mat;
in vec3 in_nb; in vec2 in_uv; in float in_amp; in vec2 in_asp;
in vec4 in_cnt; in float in_row; in vec4 in_tint; in vec3 in_shade; in float in_yarn;
flat out vec4 v_cnt; flat out float v_row; out vec4 v_tint; out vec3 v_shade; flat out float v_yarn;
out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out float v_ao; out float v_h; out float v_mat; out vec4 v_ls;
out vec3 v_nb; out vec2 v_uv; out float v_amp; out vec2 v_asp;
void main(){
  v_pos=in_pos; v_nrm=in_nrm; v_col=in_col; v_ao=in_ao; v_h=in_h; v_mat=in_mat;
  v_nb=in_nb; v_uv=in_uv; v_amp=in_amp; v_asp=in_asp;
  v_cnt=in_cnt; v_row=in_row; v_tint=in_tint; v_shade=in_shade; v_yarn=in_yarn;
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

_FS = """
#version 330
uniform vec3 cam; uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir;
uniform sampler2D shadow_map; uniform float shadow_texel; uniform float exposure; uniform vec3 bg_col; uniform float floor_fade;
uniform sampler2D floor_light; uniform float floor_ext;      // the light on the floor (Renderer._floor_light)
uniform float transparent; uniform vec2 floor_c; uniform float shadow_r; uniform float frame_px;
uniform vec4 look_a[6]; uniform vec4 look_b[6];      // per yarn (yarns.LOOK): veil, relief, ply, sheen; heather, deep
in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in float v_ao; in float v_h; in float v_mat; in vec4 v_ls;
in vec3 v_nb; in vec2 v_uv; in float v_amp; in vec2 v_asp;
flat in vec4 v_cnt; flat in float v_row; in vec4 v_tint; in vec3 v_shade; flat in float v_yarn;
uniform sampler2D chart;                   // the colour of every stitch: a row per round, a texel per stitch
out vec4 frag;
STITCH_GLSL
TONE_GLSL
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
// the same with the height's scale held constant over the pixel: the relief amplitude (v_amp) tapers per vertex
// (towards a pole, a piece's rim) and is linear over each triangle - its own gradient is not relief, and bumped
// with the height it drew the mesh's triangles as flat radial facets round a pole
vec3 bump_normal_s(vec3 Nb, float h, float s){
  vec3 dpdx = dFdx(v_pos), dpdy = dFdy(v_pos);
  float dhdx = s * dFdx(h), dhdy = s * dFdy(h);
  vec3 r1 = cross(dpdy, Nb), r2 = cross(Nb, dpdx);
  float det = dot(dpdx, r1);
  if(abs(det) < 1e-12) return Nb;
  vec3 grad = sign(det) * (dhdx * r1 + dhdy * r2);
  return normalize(abs(det) * Nb - grad);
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
  float open = 1.0;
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
    // per-pixel hand-crocheted single crochet: a V of two plump legs of twisted plies per stitch, soft cotton fuzz,
    // every stitch a little different
    vec2 fw = fwidth(v_uv);
    // far away (a stitch under ~3 px) the relief fades to its average, so distant views neither shimmer nor
    // change brightness
    detail = 1.0 - smoothstep(0.30, 0.62, max(fw.x, fw.y));
    // the plies and fibres show only where a stitch is large enough on screen (over ~14 px)
    float pd = ya.z * (1.0 - smoothstep(STITCH_PDLO, STITCH_PDHI, max(fw.x, fw.y)));
    // near a pole (mr 6, the last rounds of a closing) a stitch's width along its round shrinks to a sliver of its
    // height: the Vs' legs, grooves and fibres crowd into a dark radial star. The fabric there is gathered, not
    // cut: the relief and its grooves soften as the stitch narrows (v_asp: its width over its height on the
    // surface and its height over a plain round's, stitch_cells), the stitches and their count stay as they are.
    // (A double crochet of a shell is as wide as any stitch, only taller: nothing is gathered there.)
    float pin = mix(STITCH_POLE, 1.0, smoothstep(STITCH_PLO, STITCH_PHI, v_asp.x * v_asp.y));
    vec2 who;
    vec4 sy = stitch_yarn(v_uv, v_cnt, v_row < -1.5, v_asp, pd, who);
    if(v_row > -0.5){
      // a stitch is one yarn: the strand on top here has its own stitch's colour, so a colour change runs along the
      // strands (the Vs' feet reach into the round below) and is never a blur between two mesh vertices
      float n = floor(((who.y < -0.5) ? v_cnt.y : ((who.y < 0.5) ? v_cnt.z : v_cnt.w)) + 0.1);
      vec3 cell = texelFetch(chart, ivec2(int(mod(who.x + 0.5, n)), int(v_row + who.y + 0.5)), 0).rgb;
      cell = rubbed(cell, v_tint, mix(0.72, 1.06, smoothstep(0.25, 0.80, sy.x))) * v_shade;
      ycol = mix(v_col, cell, detail);
    }
    sy = mix(vec4(0.62, 1.0, 0.5, 0.9), sy, pin);
    hpx = mix(0.62, sy.x, detail);
    open = mix(0.94, sy.w, detail);
    yarn_var = mix(1.0, sy.y * STITCH_GAIN, detail);
    fiber = sy.z;
    N = bump_normal_s(normalize(v_nb), hpx, v_amp * STITCH_RELIEF * ya.y);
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
  if(dot(N,V) < 0.0 && !ground) N = -N;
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
  float ao = loose ? mix(v_ao, 1.0, curl ? 0.60 : 0.20) : v_ao;
  vec3 col;
  // studio tent: warm daylight key softbox, generous bright fill, soft rim, and an airy warm-bounce room so
  // rounded faces, bellies, and pastel yarns stay luminous and sculptural with zero muddy charcoal folds.
  vec3 keyc = vec3(1.0,0.98,0.945)*1.95; vec3 fillc = vec3(0.97,0.98,1.0)*0.76; vec3 rimc = vec3(1.0,0.98,0.94)*0.68;
  vec3 sky = vec3(0.97,0.985,1.0)*0.68; vec3 gnd = vec3(0.97,0.92,0.86)*0.76;   // bright warm cream bounce
  vec3 amb = mix(gnd, sky, N.y*0.5+0.5);
  // soft cozy AO: defines seams and chins cleanly without turning crevices muddy charcoal
  // yarn lights yarn: in a fold the light bounces between the two walls, so a pale yarn's folds stay bright and
  // every yarn's folds go deeper in its own colour, not grey (multi-bounce occlusion, Jimenez et al. 2016). The
  // concepts show it: the shade of a cream is a richer cream (chroma up by half), never a grey one.
  vec3 mb_a = 2.0404 * alb - 0.3324, mb_b = -4.7951 * alb + 0.6417, mb_c = 2.7552 * alb + 0.6903;
  vec3 aoc = max(vec3(ao), ((ao * mb_a + mb_b) * ao + mb_c) * ao);
  vec3 ao_amb = pow(aoc, vec3(0.92));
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
      col = body * 1.16 * (keyc*dk*shc*ao_key + fillc*df*ao_fill + amb*ao_amb);
      float gloss = v_mat < 5.5 ? 0.0 : 1.0;
      col += vec3(1.0,0.99,0.97) * keyc * mix(0.075 * pow(nh, 18.0), 0.40 * pow(nh, 90.0) + 0.05 * pow(nh, 12.0), gloss) * sh;
      col += room * (mix(0.012, 0.030, gloss) + mix(0.12, 0.30, gloss) * fr) * mix(1.0, ao, 0.6);
    }
  } else if(v_mat < 0.5 || v_mat > 2.5){
    // soft milk-cotton amigurumi yarn: plump rounded bead stitches with warm self-scattered crevices (richer yarn
    // colour inside stitch grooves, never dark grey/black pits) and generous subsurface-like diffuse wrap.
    float cav_lo = (v_amp > 0.0) ? STITCH_CAV : ((v_amp < 0.0) ? 0.55 : 0.85);
    float cav = (v_mat < 0.5) ? mix(cav_lo, 1.0, smoothstep(STITCH_CAVLO, STITCH_CAVHI, hpx)) * open : 1.0;
    float mx = max(max(alb.r, alb.g), max(alb.b, 1e-3));
    vec3 sat_w = 1.0 - alb / mx;
    // (yarn lights yarn here too: a hole in white fabric is a soft light shade, in dark fabric a dark one; and the
    // shade between the strands of a cream is a richer cream, or a pale muzzle looks grubby)
    vec3 cavc = mix(pow(vec3(cav), vec3(1.0) + STITCH_RICH * (1.0 + PALE_RICH * pale) * sat_w),
                    max(vec3(cav), ((cav * mb_a + mb_b) * cav + mb_c) * cav), mix(STITCH_BOUNCE, PALE_BOUNCE, pale));
    if(v_amp > 0.0) cavc *= mix(WARM_DARK, vec3(1.0), smoothstep(0.15, 0.95, cav));
    // subtle warm interreflection in shaded folds (keeps creases clean yarn chroma rather than muddy grey)
    vec3 ao_chroma = pow(vec3(mix(0.70, 1.0, pow(ao, 0.92))), 0.45 * sat_w);
    float wrap = mix(plush ? .35 : STITCH_WRAP, PALE_WRAP, pale);
    float dk = max((dot(N,key_dir)+wrap)/(1.0+wrap), 0.0);
    float df = max((dot(N,fill_dir)+0.68)/1.68, 0.0);
    float ndv = max(dot(N,V), 0.0);
    float crown = (v_mat < 0.5) ? smoothstep(0.32, 0.88, hpx) : 1.0;
    vec3 yalb = alb * yarn_var * (0.962 + 0.076 * fiber);
    // (the fibres of a wool took the dye unevenly; between the hairs of a long pile it is darker)
    if(v_mat < 0.5) yalb *= (1.0 + yb.x * (vnoise(v_uv * vec2(5.3, 9.1)) + vnoise(v_uv * vec2(17.0, 6.7)) - 1.0)) * yb.y;
    vec3 light = keyc*dk*shc*ao_key + fillc*df*ao_fill + amb*ao_amb;
    col = yalb * light * cavc * ao_chroma;
    // soft plush fuzz halo: loose cotton fibres catch the studio tent light at grazing angles (warm lifted yarn
    // tint, zero plastic glare)
    float fres = pow(1.0 - ndv, 2.2);
    vec3 fuzz_col = yalb * 1.16 + vec3(0.075, 0.068, 0.056);
    float lit = 0.46 + 0.54 * dk * sh;
    float room_up = (v_amp > 0.0) ? 1.0 - 0.65 * pale : 1.0;
    if(!loose) col += fuzz_col * fres * room_up * (0.34 + 0.10 * fiber) * (0.42 + 0.58 * crown) * ao_amb * lit;
    float rim = pow(max(dot(-V, rim_dir)*0.5+0.5, 0.0), 1.4) * pow(1.0 - ndv, 2.3);
    col += fuzz_col * rim * rimc * 0.44 * ao;
    // subtle broad cotton sheen on stitch crowns facing the key
    vec3 H = normalize(key_dir + V);
    col += yalb * keyc * STITCH_SHEEN * (v_amp > 0.0 ? ya.w : 1.0) * pow(max(dot(N,H),0.0), 5.0) * crown * sh * ao_key;
    if(plush) col += fuzz_col * fres * .32 * lit * ao_amb;
    else if(v_amp > 0.0 && v_mat < 0.5){
      // the yarn's loose fibres lie over the stitches: a thin veil, lit like the plain surface, that softens the grooves
      // and closes over them where one looks along the fabric
      vec3 Nb = normalize(v_nb); if(dot(Nb,V) < 0.0) Nb = -Nb;
      vec2 fq = vec2(v_uv.x * v_asp.x, v_uv.y);
      float fpx = max(max(fwidth(fq.x), fwidth(fq.y)), 1e-4);
      float hair = mix(0.42, streaks(fq), 1.0 - smoothstep(0.012, 0.045, fpx));
      // (on a pale yarn the grooves are light already: the same veil would close them)
      float veil = 1.0 - pow(1.0 - min(ya.x * (1.0 - 0.60 * pale) * (0.45 + 1.3 * hair), 0.97), 1.0 / max(dot(Nb,V), 0.30));
      float bk = max((dot(Nb,key_dir)+0.5)/1.5, 0.0), bf = max((dot(Nb,fill_dir)+0.68)/1.68, 0.0);
      vec3 soft = keyc*bk*shc*ao_key + fillc*bf*ao_fill + amb*ao_amb;
      col = mix(col, (yalb * (1.0 - 0.10 * pale) + vec3(0.003)) * soft, veil);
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
    vec3 base = mix(vec3(0.0070, 0.0048, 0.0034), ring_c, ring);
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
    col += vec3(1.0,0.99,0.97)*spec + room*(0.003 + 0.24*fr)*mix(1.0, ao, 0.45);
    // the table the toy sits on, dim in the lower part of the dome: its far edge is a clear line across the glass, and
    // that line is what tells polished glass from black paint. Over it the room is dark
    float table = (1.0 - smoothstep(EYE_TABLE - 0.05, EYE_TABLE + 0.05, R.y)) * (1.0 - smoothstep(0.93, 0.985, rho));
    col += gnd * vec3(1.0, 0.94, 0.85) * 0.050 * table * (1.0 - 0.72 * ring);
    // the bead's moulded edge catches the light under it, on the side of the window
    float edge = smoothstep(0.90, 0.945, rho) * (1.0 - smoothstep(0.975, 0.998, rho));
    float below = max(dot(normalize(v_uv + vec2(1e-5)), vec2(-0.62, -0.78)), 0.0);
    col += vec3(1.0, 0.98, 0.95) * 0.34 * edge * pow(below, 3.0) * mix(0.35, 1.0, ao);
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
      vec3 pane = vec3(1.90, 1.95, 2.02) * mix(0.42, 1.0, smoothstep(-1.1, 0.7, g.y - 0.5 * g.x));
      col += vec3(1.0, 0.98, 0.95) * 0.030 * exp(-2.0 * max(g1 - 1.0, 0.0));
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
    col = talb*(keyc*dk*sh*ao_key*0.72 + fillc*0.52 + amb*ao_amb) * groove * 1.28;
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
    // floor: receives shadow and AO only, fades into the backdrop
    float d = length(v_pos.xz);
    // a soft studio floor: the key's cast shadow is soft, and the contact shadow (AO) grounds the toy
    // (only the occlusion proper counts: the faint AO far out on the floor would lay a grey slab under the toy)
    vec2 fl_uv = (v_pos.xz - floor_c) / floor_ext * 0.5 + 0.5;
    vec2 fl2 = texture(floor_light, clamp(fl_uv, 0.0, 1.0)).rg;
    float lit = (1.0 - FLOOR_CAST * fl2.r) * mix(0.34, 1.0, smoothstep(0.12, 0.92, ao)) * (1.0 - FLOOR_TOUCH * fl2.g);
    float fade = smoothstep(floor_fade*0.5, floor_fade, d);
    if(transparent > 1.5){ frag = vec4(0.0); return; }      // (a bare scene: the toy alone)
    if(transparent > 0.5){
      // transparent preview: the floor is only its contact shadow, a warm dark veil over whatever is behind
      // the faint AO far out on the floor would read as a grey veil: keep only the shadow proper
      // and it falls off radially to nothing well inside the floor and the frame, so a tile never shows its edge
      float fall = 1.0 - smoothstep(shadow_r*0.45, shadow_r, length(v_pos.xz - floor_c));
      // and to nothing at the frame's border too (a tall toy's frame cuts the floor in front of it)
      vec2 fc = min(gl_FragCoord.xy, vec2(frame_px) - gl_FragCoord.xy);
      fall *= smoothstep(0.0, frame_px*0.08, min(fc.x, fc.y));
      float a = clamp(((1.0 - lit) - 0.09) * fall * 1.15, 0.0, 0.85);
      frag = vec4(0.17, 0.11, 0.09, a);
      return;
    }
    vec3 fl = to_lin(bg_col) * lit;
    col = mix(fl, to_lin(bg_col), fade);
    frag = vec4(pow(clamp(col,0.0,1.0), vec3(1.0/2.2)), 1.0);
    return;
  }
  // exposure calibrated so a lit front surface shows the yarn's photo colour (see calibrate.py)
  col = soft_tone(col * exposure);
  frag = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0/2.2)), 1.0);
}
"""

# the single crochet's shape, in round heights (1 = one round): each stitch is a V of two plump strands of yarn, as the
# right side of crocheted fabric shows it (measured on macro photos of yarn-over single crochet, 2026-12-22). The
# strands are more than half a stitch thick: the tops of two neighbours press together into a plump cap, and all that is
# left open is a small dark triangle between their feet. A foot dives behind the tops of the round below, so that every
# round is a row of its own with a furrow under it (thinner strands that reach far into it were columns of knitting).
# FOOT / TOP: half-distance of the two strands at the V's foot and its top, BOT / END: where they start and end (below
# 0 = inside the round below), W: a strand's half-thickness, WFOOT: its share left at the foot, BOW: how far a strand
# curves outward, DIVE / TUCK: how deep its foot goes into the fabric and its top under the next round, PLIES / TWIST /
# PLY: the plies seen across a strand, their turns along it and the depth of the groove between them, LOOP: the front
# loops of the round below (height, half-thickness, place) that show between two feet, FUZZ: loose cotton fibres. CROSS:
# how much one foot lies over the other, BLEND: how softly two strands meet, HOLE / BACK / SHADE: the level of a narrow
# hole, of the yarn seen behind a wide one, and of a strand's own shade beside it. Light: RELIEF the strands' height for
# the bump, WRAP how far the key light reaches round them, CAV (.. LO, HI) the shade of a hole and the heights it fades
# between, EDGE the dark line where a strand turns down, RICH / BOUNCE a hole's shade in the yarn's own colour, SHEEN
# the crowns' sheen, GAIN their tone (calibrate keeps the lit crown at the card colour). PDLO, PDHI: the pixel's size in
# stitches where the plies start to fade and are gone; POLE, PLO, PHI: the relief left where a round is gathered to a
# point, and the stitch widths it comes back between. LEAN: how far a round's stitches sit past the round below's.
# TURNED: how much thicker the strands of a flat piece's rows are drawn, whose Vs stand foot to foot in every other row.
STITCH = {"FOOT": 0.130, "TOP": 0.370, "BOT": 0.04, "END": 0.80, "W": 0.300, "WFOOT": 0.86, "BOW": 0.012,
          "DIVE": 0.60, "TUCK": 0.52, "CROSS": 0.12, "PLIES": 5.0, "TWIST": 0.34, "PLY": 0.14, "FUZZ": 0.09,
          "BLEND": 0.03, "LOOPH": 0.30, "LOOPW": 0.20, "LOOPY": 0.00, "HOLE": 0.05, "BACK": 0.14, "SHADE": 0.75,
          "GAIN": 1.28, "RELIEF": 3.0, "WRAP": 0.22, "CAV": 0.24, "CAVLO": 0.10, "CAVHI": 0.74, "EDGE": 0.50,
          "RICH": 0.60, "BOUNCE": 0.26, "SHEEN": 0.20, "PDLO": 0.10, "PDHI": 0.24, "POLE": 0.30, "PLO": 0.12,
          "PHI": 0.62, "LEAN": 0.10, "HAND": 2.2, "TURNED": 1.20}
# what little light comes out of a hole has gone through the yarn and is warm (linear red, green, blue in its dark)
WARM = (1.0, 0.94, 0.86)
# the loops along a free edge: LONG half the length of one (in stitches), W half its width, IN how far its middle lies in
# from the edge, SLANT how much further in its one end lies (all in rounds), DIVE how deep that end goes under the loop before
RIM = {"LONG": 0.74, "W": 0.215, "IN": 0.24, "SLANT": 0.13, "DIVE": 0.72}
PLAIN_TALL = 1.5                # a plain stitch is drawn at most this many rounds tall, however far it is stretched
# the post of a tall stitch (all in rounds): its two strands (half as wide as W) turn round each other at the distance R
# from its middle, TURN radians a round, the one behind DEEP lower; they part FORK below its top. BACK: the light on what
# shows between two of them (yarn and air, not the inside of a toy)
POST = {"R": 0.22, "W": 0.46, "TURN": 3.0, "DEEP": 0.34, "FORK": 0.50, "BACK": 0.60}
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
// the higher of two heights, their meeting line rounded over k (two strands pressed together, not a knife cut)
float smax(float a, float b, float k){
  float t = clamp(0.5 + 0.5 * (a - b) / k, 0.0, 1.0);
  return mix(b, a, t) + k * t * (1.0 - t);
}
// the plies and fibres of a strand: across = -1..1 over its visible half, along = round heights along it, tw = which
// way it twists. Returns (ply 0 groove .. 1 crown, fibre grain 0..1): the plies run along the strand with a slow
// twist, and the cotton fibres run with them.
vec2 strand_fibre(float across, float along, float tw, float seed){
  float ang = asin(clamp(across, -1.0, 1.0)) / 3.14159265;            // -0.5..0.5 round the visible half
  float ph = STITCH_PLIES * ang + tw * STITCH_TWIST * STITCH_PLIES * along + seed;
  float ply = 0.5 + 0.5 * cos(6.2831853 * ph);
  vec2 fq = vec2(ph * 5.0 + seed * 17.0, along * 3.2 + seed * 5.0);
  float fib = 0.50 * vnoise(fq) + 0.30 * vnoise(fq * vec2(2.3, 2.1) + 11.0) + 0.20 * vnoise(fq * vec2(5.1, 3.7) + 5.0);
  return vec2(ply, fib);
}
// A hand-crocheted single crochet as the right side of a toy shows it: a V of two plump strands (the same V as the
// mesh's relief, piece.stitch_height), their feet pulled into the round below between the tops of its Vs.
// uv = (stitches along the round, rounds): one V per stitch of the pattern, never more or fewer.
// cnt = (this round's index, stitches of the round below, of this round, of the round above; the index's sixteenths: how
// many posts more than one each stitch has, a popcorn's double crochets; or, from RIB_CODE on, ribbing: its first post
// stands out, the next one sinks in; one more, and it is the other way round. A neighbour that is ribbing has half a
// stitch more than it has): with them the strands of
// the neighbour rounds are drawn where that round really has them, through the border between two rounds. A count of
// -1: there is no such round; round index -1: nothing is known (a rim, a tube), every round is taken alike.
// turned: worked flat in turned rows. cell = (a stitch's width over its height on the surface, its height over a plain
// round's: 2 and more for the tall stitches of a shell). pd: how much of the plies and fibres the pixel can show, 0..1.
// Returns (height 0..1, tone of this stitch, fibre grain 0..1, light 0..1 = how open to the light the strand is here);
// who = (stitch, round offset) of the strand that lies on top here: the yarn's colour is that stitch's.
vec4 stitch_yarn(vec2 uv, vec4 cnt, bool turned, vec2 cell, float pd, out vec2 who){
  float asp = cell.x, tall = clamp(cell.y, 1.0, 8.0);
  bool known = cnt.x > -0.5;
  float row0 = known ? floor(cnt.x + 0.01) : floor(uv.y + 1e-4);
  float code = known ? floor(fract(cnt.x + 0.01) * 16.0) : 0.0;
  bool rib = code > RIB_CODE - 0.5;
  float posts = rib ? 1.0 : 1.0 + code;                                // (a popcorn: several posts a stitch)
  float wound = rib ? 0.0 : smoothstep(1.55, 1.95, tall);
  float y0 = uv.y - row0;
  float h = 0.0, top = -1.0, tone = 1.0, ply = 0.5, fib = 0.5, sec = 0.0;
  who = vec2(floor(uv.x), 0.0);
  float hole = STITCH_HOLE, gap = 3.0;
  for(int dr = -1; dr <= 1; dr++){
    float y = y0 - float(dr);
    // worked flat, the work is turned after every row: every other row shows its other side, its feet up
    if(turned && mod(row0 + float(dr) + 0.5, 2.0) > 1.0) y = 1.0 - y;
    float n = (dr < 0) ? cnt.y : ((dr == 0) ? cnt.z * posts : cnt.w);
    bool ribs = (dr == 0) ? rib : (known && fract(n) > 0.25);
    n = floor(n + 0.1);
    float past = max(-y, y - 1.0) * tall / RIBS_PAST;                  // (a post's foot and top past the round's border)
    if(ribs ? past > 1.6 : (y < STITCH_BOT - STITCH_W || y > STITCH_END + STITCH_W)) continue;
    if(known && n < 0.5) continue;                                     // no such round (a rim, the magic ring)
    float k = known ? n / cnt.z : 1.0;
    float u = (uv.x - STITCH_LEAN * uv.y) * k + STITCH_LEAN * uv.y;    // the same place, in that round's stitches
    float A = clamp(asp / k, 0.30 / tall, 1.9);
    float row = row0 + float(dr);
    for(int c = -1; c <= 1; c++){
      vec2 id = vec2(floor(u) + float(c), row);
      vec2 idh = vec2(known ? mod(id.x, n) : id.x, row);
      // hand-made charm: every stitch a little different in place, size, spread and tone
      float r1 = (hash21(idh) - 0.5) * STITCH_HAND;
      float r2 = (hash21(idh + vec2(19.7, 7.3)) - 0.5) * STITCH_HAND;
      float r3 = (hash21(idh + vec2(3.1, 41.9)) - 0.5) * STITCH_HAND;
      float x = (u - id.x - 0.5) * A;
      if(ribs){
        // a post of ribbing: a cord, its yarn wound aslant round it (all in plain rounds)
        float B = A * tall, sunk = mod(id.x + code, 2.0);
        float R = mix(RIBS_FRONT * clamp(B, 0.3, RIBS_FILL), RIBS_BACK * min(B, 1.0), sunk) * (1.0 + r2 * 0.05)
                  * (1.0 - RIBS_WAIST * (0.5 + 0.5 * cos(6.2831853 * clamp(y, 0.0, 1.0))));
        // (its top goes under the next one's foot, at a free edge under the loops along the rim)
        float over = (y - 1.0) * tall;
        bool last = dr == 0 && abs(cnt.w + 1.0) < 0.1;
        float zc = 1.0 - RIBS_SUNK * sunk
                   - (last ? 0.8 * smoothstep(-0.45, -0.05, over) : RIBS_TUCK * smoothstep(-0.32, 0.12, over));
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
        float ph = RIBS_LAY * girth - (rib ? RIBS_LAID : 0.5 * RIBS_LAID * tall) * (dr < 0 ? y - 1.0 : y);
        float f = 2.0 * fract(ph) - 1.0, es = 1.0 - f * f, e = sqrt(1.0 - dd);
        float r5 = hash21(vec2(floor(ph) + 0.5, idh.x + 3.0)) - 0.5;
        vec2 pf = strand_fibre(f, 0.83 * y * tall + 0.55 * girth, 1.0, r5 * 3.0);
        float hst = zc * (0.34 + 0.66 * e * mix(RIBS_FURROW, 1.0, es)) * (1.0 + r3 * 0.05);
        if(hst > top){
          top = hst; ply = pf.x; fib = pf.y; sec = e * mix(0.35, 1.0, es); tone = 1.0 + r1 * 0.045 + r5 * 0.05;
          who = vec2(id.x, float(dr));
        }
        h = (h > 0.0) ? smax(h, hst, STITCH_BLEND) : hst;
        continue;
      }
      if(abs(x) > 0.5 * A + STITCH_W * 2.4 / tall) continue;
      for(int lg = 0; lg < 2; lg++){
        float s = (lg == 0) ? -1.0 : 1.0;
        vec2 p0 = vec2(s * STITCH_FOOT * min(A, 1.0) + r1 * 0.04 / tall, (STITCH_BOT + r2 * 0.03) / tall);
        // (its two strands are not each other's mirror image either)
        float r4 = (hash21(idh + vec2(s * 5.3, 23.1)) - 0.5) * STITCH_HAND;
        vec2 p1 = vec2(s * (STITCH_TOP + (r3 + r4) * 0.02) * A + r1 * 0.04 / tall, 1.0 - (1.0 - STITCH_END - (r3 + r4) * 0.025) / tall);
        vec2 d = p1 - p0;
        float L = length(d);
        vec2 ax = d / L;
        vec2 rel = vec2(x, y) - p0;
        float al = dot(rel, ax);
        float ac = dot(rel, vec2(ax.y, -ax.x)) * s;                    // (+ = toward the V's outside, both strands)
        float t = al / L, tc = clamp(t, 0.0, 1.0);
        ac -= STITCH_BOW * sin(3.14159265 * tc);
        // a strand is fullest from its middle up; its foot is squeezed where it comes through the round below
        // (in a round drawn in, where a stitch is narrower than its yarn, the strands are squeezed: thinner to see,
        // or its two sides would close into one smooth ribbon)
        float W = STITCH_W / tall * clamp(min(0.22 + 0.80 * A * tall, 1.06 * A * tall), 0.30, 1.0) * (1.0 + r2 * 0.08)
                  * mix(STITCH_WFOOT, 1.0, smoothstep(0.0, 0.55 / tall, t)) * (1.0 + r4 * 0.05) * (turned ? STITCH_TURNED : 1.0);
        // the strand's own line: its foot comes out of the fabric, its top bends back under the next round
        float zc = 1.0 - STITCH_DIVE * (1.0 - smoothstep(-0.12, 0.50, t * tall)) - STITCH_TUCK * smoothstep(-0.40, 0.18, (t - 1.0) * tall);
        zc -= STITCH_CROSS * float(lg) * (1.0 - smoothstep(0.0, 0.6, t * tall));    // one foot lies over the other
        float ex = (t < 0.0) ? -al : max(al - L, 0.0);
        al *= tall;
        if(wound > 0.0){
          // a tall stitch (a double crochet of a shell, a treble of a heart) stands on a post: its two strands are wound
          // round each other and part only near its top. All in plain rounds
          float Y = y * tall, end = tall - 1.0 + STITCH_END, part = end - POST_FORK, B = A * tall;
          float ph = POST_TURN * (part - Y) + r1 * 0.25, R = min(POST_R, 0.20 * B);
          float o = clamp((Y - part) / POST_FORK, 0.0, 1.0), wide = STITCH_TOP * B - R;
          float xc = s * (Y < part ? R * cos(ph) : R * cos(r1 * 0.25) + wide * o * o * (3.0 - 2.0 * o));
          float sl = s * (Y < part ? R * POST_TURN * sin(ph) : wide * 6.0 * o * (1.0 - o) / POST_FORK);
          float zp = 1.0 - STITCH_DIVE * (1.0 - smoothstep(-0.12, 0.50, Y)) - STITCH_TUCK * smoothstep(-0.40, 0.18, Y - end)
                     - POST_DEEP * (0.5 - 0.5 * s * sin(ph)) * (1.0 - o);
          ac = mix(ac, (x * tall - xc) * s / sqrt(1.0 + sl * sl) / tall, wound);
          W = mix(W, min(POST_W, 0.36 * B) * (1.0 + r2 * 0.08) * (1.0 + r4 * 0.05) / tall, wound);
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
        vec2 pf = strand_fibre(ac / W, al, s, r1 * 3.0 + r3);
        float hst = zc * (0.34 + 0.66 * e) * (1.0 + r3 * 0.05);
        if(hst > top){
          // (which strand lies on top is decided by the strands, not by their plies: a torn edge is no yarn)
          top = hst; ply = pf.x; fib = pf.y; sec = e; tone = 1.0 + r1 * 0.045 + r2 * 0.02;
          who = vec2(id.x, float(dr));
        }
        h = (h > 0.0) ? smax(h, hst, STITCH_BLEND) : hst;
      }
    }
  }
  // the front loops of the round below lie across under the feet of this round's Vs and show between them (ribbing is
  // hooked round the posts below, not into those loops: they lie behind it)
  if(!rib && (!known || cnt.y > 0.5)){
    float k = known ? floor(cnt.y + 0.1) / cnt.z : 1.0;
    float u = (uv.x - STITCH_LEAN * uv.y) * k + STITCH_LEAN * uv.y;
    float xs = fract(u) - 0.5, yb = y0 - STITCH_LOOPY, bw = STITCH_LOOPW / tall;
    float db = (yb * yb) / (bw * bw);
    if(db < 1.0){
      float swell = 0.80 + 0.20 * cos(6.2831853 * xs);
      vec2 pf = strand_fibre(yb / bw, xs, 1.0, hash21(vec2(floor(u), row0 - 1.0)));
      float hb = STITCH_LOOPH * swell * (0.45 + 0.55 * sqrt(1.0 - db));
      hb *= smoothstep(0.10, 0.30, abs(fract(uv.x) - 0.5));  // (not in the fork of a V, where its own two feet close over it)
      if(hb > top){
        top = hb; ply = mix(1.0, pf.x, 0.5); fib = mix(0.5, pf.y, 0.4); sec = sqrt(1.0 - db); tone = 0.99;
        who = vec2(floor(u), -1.0);
      }
      h = (h > 0.0) ? smax(h, hb, STITCH_BLEND) : hb;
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
      float q = (u - id - 0.5) / RIM_LONG;
      if(abs(q) >= 1.0) continue;
      float W = RIM_W * (1.0 + 0.08 * r) * pow(1.0 - q * q, 0.40);
      float ac = in_ - RIM_IN - RIM_SLANT * min(cell.x * tall, 1.0) * q;
      float dd = ac * ac / (W * W);
      if(dd >= 1.0) continue;
      float e = sqrt(1.0 - dd);
      float zc = 1.02 - RIM_DIVE * (1.0 - smoothstep(-0.95, 0.15, q)) - 0.10 * smoothstep(0.5, 1.0, q);
      vec2 pf = strand_fibre(ac / W, q * RIM_LONG * cell.x * tall, 1.0, r * 3.0);
      float hb = zc * (0.30 + 0.70 * e);
      if(hb > top){
        top = hb; ply = pf.x; fib = pf.y; sec = e; tone = 1.0 + r * 0.04; who = vec2(id, 0.0);
      }
      h = (h > 0.0) ? smax(h, hb, STITCH_BLEND) : hb;
    }
  }
  // in a wide gap (a stretched round, the posts of a shell) the yarn at the back of the stitch shows, in half shade: a
  // hole is dark only where it is narrow
  float back = mix(STITCH_BACK, POST_BACK, wound) * smoothstep(1.15, 2.1, sqrt(gap)) * (0.86 + 0.14 * cos(6.2831853 * y0 * 2.0 * tall));
  if(back > hole && top < 0.0){ hole = back; ply = 0.7; }
  h = max(h, hole);
  if(who.y > -0.5 && who.y < 0.5) who.x = floor((who.x + 0.01) / posts);
  // the grooves between a strand's plies, and soft fuzz: loose fibres lift the surface a hair everywhere
  float gr = pow(1.0 - ply, 1.8) * sec;
  h -= STITCH_PLY * pd * gr;
  h = clamp(h + (fib - 0.5) * STITCH_FUZZ * pd, 0.0, 1.0);
  tone *= 1.0 - 0.16 * pd * gr;
  // where a strand turns down against its neighbour hardly any light gets in: a fine soft dark line
  float open = mix(STITCH_EDGE, 1.0, smoothstep(0.0, 0.60, sec));
  return vec4(h, tone, fib, open);
}
"""
# the floor under a big soft window: CAST the depth of the toy's cast shadow where it starts, TOUCH the dark line where
# the toy touches the floor; SPREAD the window's half-size over its distance (how fast a shadow softens away from what
# casts it), GAP (mm) how close to the floor the toy must be to shade it like a touch
FLOOR = {"CAST": 0.26, "TOUCH": 0.58, "SPREAD": 0.24, "GAP": 2.2}
for _k in ("CAST", "TOUCH"):
    _FS = _FS.replace("FLOOR_" + _k, repr(float(FLOOR[_k])))
# embroidery floss (satin noses, mouths, brows): SHEEN / TIGHT the strength and tightness of the strands' broad
# sheen, RIM the pale rim where a strand turns away. They keep a black nose and mouth legible on a dark muzzle.
from .toy import BLUSH_BODY, BLUSH_COOL, BLUSH_MORE, EYE_GLINT, EYE_GLINT_2, EYE_GLINT_OVAL, YARN_TURN, rubbed
_FS = _FS.replace("YARN_TURN", repr(float(YARN_TURN)))
for _k, _v in {"EYE_GLINT_U": EYE_GLINT[0], "EYE_GLINT_V": EYE_GLINT[1], "EYE_GLINT2_U": EYE_GLINT_2[0],
               "EYE_GLINT2_V": EYE_GLINT_2[1], "EYE_GLINT2_R": EYE_GLINT_2[2] / EYE_GLINT[2],
               "EYE_GLINT_A": np.sqrt(EYE_GLINT_OVAL[0]), "EYE_GLINT_C": np.cos(EYE_GLINT_OVAL[1]),
               "EYE_GLINT_S": -np.sin(EYE_GLINT_OVAL[1]), "EYE_TABLE": -0.20}.items():
    _FS = _FS.replace(_k, repr(float(_v)))
for _k, _v in {"RUB_BODY": BLUSH_BODY, "RUB_COOL": BLUSH_COOL, "RUB_MORE": BLUSH_MORE}.items():
    _FS = _FS.replace(_k, repr(float(_v)))
# a pale yarn: how much more light bounces between its strands, how much richer their shade is, how much softer their
# relief looks and how far the light reaches round them
PALE = {"BOUNCE": 0.46, "RICH": 1.0, "SOFT": 0.05, "WRAP": 0.40}
_FS = _FS.replace("WARM_DARK", "vec3(%r, %r, %r)" % WARM)
for _k, _v in PALE.items():
    _FS = _FS.replace("PALE_" + _k, repr(float(_v)))
# PLIES / TURN: the plies seen round a strand and their twist (radians per mm along it)
THREAD = {"SHEEN": 0.045, "TIGHT": 9.0, "RIM": 0.075, "PLIES": 3.0, "TURN": 3.6}
for _k, _v in THREAD.items():
    _FS = _FS.replace("THREAD_" + _k, repr(float(_v)))
for _k, _v in sorted(STITCH.items(), key=lambda kv: -len(kv[0])):      # (longest name first: W is the start of WFOOT)
    STITCH_GLSL = STITCH_GLSL.replace("STITCH_" + _k, repr(float(_v)))
    _FS = _FS.replace("STITCH_" + _k, repr(float(_v)))
for _n, _t in (("RIM_", RIM), ("POST_", POST), ("RIBS_", RIBS), ("RIB_", {"CODE": float(RIB_CODE)})):
    for _k, _v in _t.items():
        STITCH_GLSL = STITCH_GLSL.replace(_n + _k, repr(float(_v)))
from .chenille import PILE_GLSL
from . import fuzz, yarns
_FS = _FS.replace("PLUSH", str(yarns.KINDS.index("plush")))
_FS = _FS.replace("STITCH_GLSL", STITCH_GLSL + PILE_GLSL).replace("TONE_GLSL", TONE_GLSL)
_FUZZ_VS = fuzz.VS.replace("TONE_GLSL", TONE_GLSL)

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


def _box_blur(a, w, passes=3):
    """Near-gaussian blur of a 2-D array (`passes` box filters of odd width `w`, edges clamped). Smooths the
    floor's per-vertex AO: a few dozen hard per-direction occlusions otherwise draw radial streaks into the contact
    shadow. On the floor's grid (dense under the toy) it softens more the further out, like a real penumbra."""
    h = w // 2
    for _ in range(passes):
        for ax in (0, 1):
            pad = [(0, 0), (0, 0)]; pad[ax] = (h + 1, h)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax)
            a = (np.take(c, range(w, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax] - w), axis=ax)) / w
    return a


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
        V = []; N = []; C = []; H = []; M = []; F = []; YARN = []; off = 0
        self._eye_spans_new = []
        NB = []; UV = []; AMP = []
        CNT = []; ROW = []; TINT = []; BASE = []; charts = []; n_rows = 0; ROWMM = []; POSTS = []
        for p in parts:
            # the stitches themselves (toy._mesh_piece): the counts of a vertex's round and its neighbours, the row of
            # its round in the chart of stitch colours, what is rubbed on the yarn (a blush), the chart's own colour
            n_p = len(p["V"])
            YARN.append(np.full(n_p, float(yarns.KINDS.index(p.get("yarn") or ("plush" if p.get("chenille") else "cotton")))))
            if p.get("PILE") is not None:           # (a coat on some of its stitches only)
                YARN[-1][p["PILE"]] = float(yarns.KINDS.index("fur"))
            CNT.append(p["CNT"] if "CNT" in p else np.tile([-1.0, 0.0, 0.0, 0.0], (n_p, 1)))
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
                    iris = calibrated(iris, self.cal_out)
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
        n_obj = len(V)
        self._floor_ng = 0
        if floor:
            ext = self.radius * 6
            # dense under the toy, where the contact shadow (per-vertex AO) lives, sparse out to the horizon
            ng = 241
            t = np.linspace(-1, 1, ng)
            g = ext * np.sign(t) * t ** 2
            GX, GZ = np.meshgrid(g + self.center[0], g + self.center[2], indexing="ij")
            gv = np.stack([GX, np.zeros_like(GX) - 0.05, GZ], -1).reshape(-1, 3)
            ii = np.arange(ng * ng).reshape(ng, ng)
            self._floor_ng = ng
            gf = np.concatenate([np.stack([ii[:-1, :-1], ii[:-1, 1:], ii[1:, 1:]], -1).reshape(-1, 3),
                                 np.stack([ii[:-1, :-1], ii[1:, 1:], ii[1:, :-1]], -1).reshape(-1, 3)])
            NB.append(np.tile([0, 1.0, 0], (len(gv), 1))); UV.append(np.zeros((len(gv), 2))); AMP.append(np.zeros(len(gv)))
            CNT.append(np.tile([-1.0, 0.0, 0.0, 0.0], (len(gv), 1))); ROW.append(np.full(len(gv), -1.0))
            TINT.append(np.zeros((len(gv), 4))); BASE.append(np.tile([0.9, 0.9, 0.9], (len(gv), 1)))
            YARN.append(np.zeros(len(gv)))
            V = np.vstack([V, gv]); N = np.vstack([N, np.tile([0, 1.0, 0], (len(gv), 1))])
            C.append(np.tile([0.9, 0.9, 0.9], (len(gv), 1))); H.append(np.ones(len(gv))); M.append(np.full(len(gv), 4.0))
            F.append(gf + off)
        self.V = V.astype("f4"); self.N = N.astype("f4")
        self._touch = None                        # the floor's touch shadow, made with the first view
        self.NB = np.concatenate(NB).astype("f4"); self.UV = np.concatenate(UV).astype("f4")
        self.AMP = np.concatenate(AMP).astype("f4")
        asp, hgt = stitch_cells(self.V, self.UV, np.concatenate(F), self.AMP > 0)
        self.ASP = asp.astype("f4")
        # how tall a stitch is against a plain round of its yarn (a shell's double crochets: 2 and more)
        plain = np.concatenate(ROWMM + [np.zeros(len(self.V) - sum(map(len, ROWMM)))])
        tall = np.where((plain > 0) & (hgt > 0), hgt / np.maximum(plain, 1e-6), 1.0)
        # (a plain round stretched tall over a brim is still made of Vs: only tall stitches stand on posts)
        posts = np.concatenate(POSTS + [np.zeros(len(self.V) - sum(map(len, POSTS)), bool)])
        self.TALL = np.where(posts, tall, np.minimum(tall, PLAIN_TALL)).astype("f4")
        C = np.concatenate(C)
        # inverse of the measured transfer curve (calibrate.py): dark yarns otherwise come out lifted by the
        # studio's ambient and sheen; applied to everything but the floor
        Mcat = np.concatenate(M)
        obj = Mcat != 4                              # (4: the floor)
        keep = [C[a:b, 0].copy() for a, b in self._eye_spans_new]
        if self.use_calibration:
            C[obj] = calibrated(C[obj], self.cal_out)
        for (a, b), k in zip(self._eye_spans_new, keep):
            C[a:b, 0] = k
        self.C = C.astype("f4"); self.H = np.concatenate(H).astype("f4")
        self.CNT = np.concatenate(CNT).astype("f4"); self.ROW = np.concatenate(ROW).astype("f4")
        self._set_chart(charts, np.concatenate(TINT), np.concatenate(BASE), C)
        self.M = np.concatenate(M).astype("f4"); self.F = np.concatenate(F).astype("i4")
        self.YARN = np.concatenate(YARN).astype("f4")
        self.n_obj = n_obj
        self.F_obj = np.concatenate(F[:len(parts)]).astype("i4")
        self.AO = self._bake_ao(ao_dirs).astype("f4")
        if self._floor_ng:
            ng = self._floor_ng
            self.AO[n_obj:] = _box_blur(self.AO[n_obj:].reshape(ng, ng), 9).ravel()
        self._upload()
        # the loose fibres of the yarns, and the pile of a brushed coat
        curls = (self.YARN == yarns.KINDS.index("teddy"))
        fabric = (self.M < 0.5) & np.where(curls, self.H > 2.5, self.AMP > 0)
        F_ = self.F_obj[fabric[self.F_obj].all(axis=1)]
        row = float(np.median(plain[plain > 0])) if (plain > 0).any() else 3.6
        glass = self.V[(self.M == 1) | (self.M > 4)]
        kinds = self.YARN[F_[:, 0]].astype(int) if len(F_) and not self.bare else np.zeros(0, int)
        self.hairs = fuzz.joined([
            fuzz.fibres(self.V, self.NB, self.C, self.AO, F_[kinds == k], row, yarns.KINDS[k], clear=glass)
            for k in np.unique(kinds)] + [self._pile(p) for p in coats])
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

    def _pile(self, p):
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
            C = calibrated(C.reshape(-1, 3), self.cal_out).reshape(C.shape)
        return fuzz.combed(P, N, C, self.AO[self._roots(P)], spiky=float(p.get("SPIKY", 0.0)), locks=float(p.get("LOCKS", 0.0)),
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
        data = np.hstack([self.V, self.N, self.C, self.AO[:, None], self.H[:, None], self.M[:, None],
                          self.NB, self.UV, self.AMP[:, None], self.ASP[:, None], self.TALL[:, None],
                          self.CNT, self.ROW[:, None], self.TINT, self.SHADE, self.YARN[:, None]]).astype("f4")
        self.vbo = ctx.buffer(data.tobytes())
        self.ibo = ctx.buffer(self.F.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 3f 1f 1f 1f 3f 2f 1f 2f 4f 1f 4f 3f 1f",
                                                 "in_pos", "in_nrm", "in_col", "in_ao", "in_h", "in_mat",
                                                 "in_nb", "in_uv", "in_amp", "in_asp",
                                                 "in_cnt", "in_row", "in_tint", "in_shade", "in_yarn")], self.ibo)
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
        self.vao_h = self.ctx.vertex_array(self.hprog, [(self.vbo_h, "3f 3f 3f 3f 1f 2f 2f", "in_pos", "in_tan",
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
        if len(self.hairs["MID"]) > fuzz.FUZZ["cotton"]["MOST"]:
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

    def _ao_feedback(self, dirs, res):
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
                    above = d[1] >= -0.02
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
        # temporary upload for depth renders
        self.release()
        self.vbo_d = self.ctx.buffer(self.V.tobytes())
        self.ibo_d = self.ctx.buffer(self.F_obj.tobytes())
        self.vao_d = self.ctx.vertex_array(self.dprog, [(self.vbo_d, "3f", "in_pos")], self.ibo_d)
        self.ctx.enable(moderngl.DEPTH_TEST)
        # Fibonacci sphere directions
        k = np.arange(n_dirs) + 0.5
        phi = np.arccos(1 - 2 * k / n_dirs); th = np.pi * (1 + 5 ** 0.5) * k
        dirs = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], -1)
        if n_dirs:
            try:
                num, den = self._ao_feedback(dirs, res)
                ao = np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)
                return np.clip(ao, 0, 1) ** 0.8
            except moderngl.Error:
                # Preserve the original readback path if the driver rejects feedback.
                self.ctx.disable(moderngl.RASTERIZER_DISCARD)
        P = self.V.astype(float) + self.N.astype(float) * 0.35
        Nn = self.N.astype(float)
        Ph = np.hstack([P, np.ones((len(P), 1))])
        num = np.zeros(len(P)); den = np.zeros(len(P))
        for d in dirs:
            w = np.clip(Nn @ d, 0, None)
            if d[1] < -0.02:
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
        ao = np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)
        return np.clip(ao, 0, 1) ** 0.8

    def _floor_light(self, lmvp, stex, res, span, n=320):
        """The toy's shadow on the floor, (cast, touch) per texel of a square of half-width self.radius * 3.4 round the
        toy: the shadow of a soft window. It is sharp only where the toy meets the floor and melts away with the gap
        between the floor and what casts it (a hard cut-out shadow is a point lamp's, and the toy hovers over it);
        `touch` is the narrow dark line right under the toy, where no light gets in at all."""
        from scipy.ndimage import gaussian_filter, zoom
        ext = self.radius * 3.4
        mm = 2 * ext / n
        t = (np.arange(n) + 0.5) / n * 2 - 1
        X, Z = np.meshgrid(self.center[0] + ext * t, self.center[2] + ext * t)
        P = np.stack([X, np.full_like(X, -0.05), Z, np.ones_like(X)], -1)

        def gap(mvp, depth, k):
            """How far above the floor the toy's surface is along this view (mm), inf where nothing is."""
            r = depth.shape[0]
            q = P @ np.asarray(mvp).T
            x = (q[..., 0] * 0.5 + 0.5) * r; y = (q[..., 1] * 0.5 + 0.5) * r
            ok = (x >= 0) & (x < r) & (y >= 0) & (y < r)
            d = depth[np.clip(y.astype(int), 0, r - 1), np.clip(x.astype(int), 0, r - 1)]
            g = ((q[..., 2] * 0.5 + 0.5) - d) * k
            return np.where(ok & (d < 1.0), g, np.inf)
        depth = np.frombuffer(stex.read(alignment=1), dtype="f4").reshape(res, res)
        g = gap(lmvp, depth, span)
        m = (np.isfinite(g) & (g > 0.4)).astype("f4")
        sig = [0.6, 2.0, 5.0, 10.0, 18.0]                                 # mm: the shadow at these softnesses
        far = np.where(m > 0, np.where(np.isfinite(g), g, 0.0), 0.0).astype("f4")
        wide = gaussian_filter(m, 7.0 / mm)
        dist = gaussian_filter(far, 7.0 / mm) / np.maximum(wide, 1e-4)
        s = np.clip(dist * FLOOR["SPREAD"], sig[0], sig[-1])
        stack = np.stack([gaussian_filter(m, k / mm) for k in sig])
        pos = np.interp(s, sig, np.arange(len(sig)))
        i0 = np.clip(pos.astype(int), 0, len(sig) - 2); a = pos - i0
        cast = np.take_along_axis(stack, i0[None], 0)[0] * (1 - a) + np.take_along_axis(stack, i0[None] + 1, 0)[0] * a
        if getattr(self, "_touch", None) is None or self._touch.shape[0] != n:
            mvp, below = self._depth_view(np.array([0.0, -1.0, 0.0]), 1024)
            gb = -gap(mvp, below.copy(), self.radius * 1.15 * 4.0)             # (seen from under the floor)
            near = np.where(np.isfinite(gb), np.exp(-np.clip(gb, 0.0, 99.0) / FLOOR["GAP"]), 0.0).astype("f4")
            self._touch = np.maximum(gaussian_filter(near, 1.0 / mm), 0.72 * gaussian_filter(near, 3.2 / mm))
        out = np.stack([cast, np.clip(self._touch, 0.0, 1.0)], -1).astype("f4")
        tex = self.ctx.texture((n, n), 2, out.tobytes(), dtype="f4")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        return tex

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
        ftex = self._floor_light(lmvp, stex, res, R * 5.5)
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
        ftex.use(2); p["floor_light"].value = 2; p["floor_ext"].value = float(self.radius * 3.4)
        p["bg_col"].value = tuple(bgc); p["exposure"].value = float(self.exposure); p["floor_fade"].value = float(self.radius * 3.2)
        p["transparent"].value = (2.0 if self.bare else 1.0) if transparent else 0.0
        p["floor_c"].value = (float(self.center[0]), float(self.center[2])); p["shadow_r"].value = float(self.radius * 1.5)
        p["frame_px"].value = float(S)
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
        for o in (fbo, col_rb, dep_rb, sfbo, stex, ftex):
            o.release()
        return im

    def views(self, out_prefix=None, which=("front", "34", "side", "back"), **kw):
        ims = {}
        if not out_prefix:
            return {v: self.render(VIEWS[v], **kw) for v in which}
        # GL stays on its owning thread. Encode the last view while drawing the next.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="png") as pool:
            pending = []
            for v in dict.fromkeys(which):
                ims[v] = self.render(VIEWS[v], **kw)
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
