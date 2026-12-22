"""Studio renderer (moderngl, OpenGL 3.3): soft key light with shadow, ambient occlusion baked per vertex from many
directions, yarn sheen and groove darkening, glossy safety eyes, a soft floor. Renders the four views used by
the concept turntables (front, 3/4, side, back).
"""
from __future__ import annotations
from contextlib import ExitStack
import numpy as np
import moderngl
from PIL import Image

VIEWS = {"front": 0.0, "34": 35.0, "side": 90.0, "back": 180.0}
# measured by calibrate.py (input grey -> rendered lit-front grey, sRGB); its inverse is applied to colours
CAL_IN = np.array([0.0, 0.05, 0.169, 0.287, 0.406, 0.525, 0.644, 0.762, 0.881, 1.0])
# (re-measured 2026-12-09 on llvmpipe, the server's backend, for the horizontal-rows stitch: the top-loop strand and
# the crease between rounds; exposure 0.56, yarn-lit folds and shadows, the hue-true inverse below. White yarn's lit
# front is 0.957: a lit cream of the concepts (#f8ebd7) is within reach, and white yarn still keeps its stitch
# shading. Another backend: cal_out_for.)
CAL_OUT = np.array([0.0, 0.075, 0.184, 0.298, 0.424, 0.549, 0.678, 0.816, 0.922, 0.957])


# the share of a colour's saturation the albedo keeps (measured by calibrate.py on the CHECK yarns)
CAL_SAT = 0.98
# and how much richer a pale bright yarn renders than its albedo (yarn lights yarn the more the paler it is): the
# exponent 1 + CAL_K * m^CAL_N * q on a channel's ratio q to the strongest channel m. Fitted on calibrate.CHECK
# (17 yarns, every one within 6/255 on llvmpipe; refitted 2026-12-09 for the horizontal-rows stitch, whose deeper
# crease between rounds lights pale yarns a touch richer).
CAL_K, CAL_N = 0.45, 6.0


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
    return np.clip(C * (np.interp(m, CAL_OUT if cal_out is None else cal_out, CAL_IN) / m), 0.0, 1.0)


_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in float in_ao; in float in_h; in float in_mat;
in vec3 in_nb; in vec2 in_uv; in float in_amp; in float in_asp;
out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out float v_ao; out float v_h; out float v_mat; out vec4 v_ls;
out vec3 v_nb; out vec2 v_uv; out float v_amp; out float v_asp;
void main(){
  v_pos=in_pos; v_nrm=in_nrm; v_col=in_col; v_ao=in_ao; v_h=in_h; v_mat=in_mat;
  v_nb=in_nb; v_uv=in_uv; v_amp=in_amp; v_asp=in_asp;
  v_ls = light_mvp*vec4(in_pos,1.0);
  gl_Position = mvp*vec4(in_pos,1.0);
}
"""

_FS = """
#version 330
uniform vec3 cam; uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir;
uniform sampler2D shadow_map; uniform float shadow_texel; uniform float exposure; uniform vec3 bg_col; uniform float floor_fade;
uniform float transparent; uniform vec2 floor_c; uniform float shadow_r; uniform float frame_px;
uniform bool chenille;
in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in float v_ao; in float v_h; in float v_mat; in vec4 v_ls;
in vec3 v_nb; in vec2 v_uv; in float v_amp; in float v_asp;
out vec4 frag;
STITCH_GLSL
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
void main(){
  vec3 N = normalize(v_nrm);
  vec3 V = normalize(cam - v_pos);
  float hpx = v_h;
  float yarn_var = 1.0;
  float fiber = 0.5;
  float detail = 0.0;
  if(chenille && v_amp > 0.0 && v_mat < 0.5){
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
    float pd = 1.0 - smoothstep(STITCH_PDLO, STITCH_PDHI, max(fw.x, fw.y));
    // near a pole (mr 6, the last rounds of a closing) a stitch's width along its round shrinks to a sliver of its
    // height: the Vs' legs, grooves and fibres crowd into a dark radial star. The fabric there is gathered, not
    // cut: the relief and its grooves soften as the stitch narrows (v_asp: its width over its height on the
    // surface, Renderer.stitch_aspect), the stitches and their count stay as they are.
    float pin = mix(STITCH_POLE, 1.0, smoothstep(STITCH_PLO, STITCH_PHI, v_asp));
    vec4 sy = stitch_yarn(v_uv, pd);
    sy = mix(vec4(0.62, 1.0, 0.5, 0.5), sy, pin);
    hpx = mix(0.62, sy.x, detail);
    yarn_var = mix(1.0, sy.y * (0.95 + 0.05 * sy.w) * STITCH_GAIN, detail);
    fiber = sy.z;
    N = bump_normal_s(normalize(v_nb), hpx, v_amp * STITCH_RELIEF);
  } else if(v_mat > 1.5 && v_mat < 2.5){
    // embroidery floss: two plies twisted round the strand (v_uv = mm along the strand, angle round it)
    float tw = 0.5 + 0.5 * cos(2.0 * v_uv.y + v_uv.x * 5.2);
    float fl = vnoise(vec2(v_uv.x * 9.0, v_uv.y * 3.0));
    hpx = tw;
    fiber = fl;
    N = bump_normal(N, 0.20 * tw + 0.04 * fl);
  }
  if(dot(N,V) < 0.0 && v_mat < 3.5) N = -N;
  vec3 alb = to_lin(v_col);
  float shd = shadow();
  float sh = mix(0.64, 1.0, shd);     // bright studio tent softbox: airy, soft translucent shadows, never harsh black
  float ao = v_ao;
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
  if(v_mat < 0.5 || v_mat > 2.5){
    // soft milk-cotton amigurumi yarn: plump rounded bead stitches with warm self-scattered crevices (richer yarn
    // colour inside stitch grooves, never dark grey/black pits) and generous subsurface-like diffuse wrap.
    float cav_lo = (v_amp > 0.0) ? STITCH_CAV : 0.85;
    float cav = (v_mat < 0.5) ? mix(cav_lo, 1.0, smoothstep(0.16, 0.78, hpx)) : 1.0;
    float mx = max(max(alb.r, alb.g), max(alb.b, 1e-3));
    vec3 sat_w = 1.0 - alb / mx;
    vec3 cavc = pow(vec3(cav), vec3(1.0) + STITCH_RICH * sat_w);
    // subtle warm interreflection in shaded folds (keeps creases clean yarn chroma rather than muddy grey)
    vec3 ao_chroma = pow(vec3(mix(0.70, 1.0, pow(ao, 0.92))), 0.45 * sat_w);
    float wrap = chenille ? .35 : .58;
    float dk = max((dot(N,key_dir)+wrap)/(1.0+wrap), 0.0);
    float df = max((dot(N,fill_dir)+0.68)/1.68, 0.0);
    float ndv = max(dot(N,V), 0.0);
    float crown = (v_mat < 0.5) ? smoothstep(0.32, 0.88, hpx) : 1.0;
    vec3 yalb = alb * yarn_var * (0.962 + 0.076 * fiber);
    vec3 light = keyc*dk*shc*ao_key + fillc*df*ao_fill + amb*ao_amb;
    col = yalb * light * cavc * ao_chroma;
    // soft plush fuzz halo: loose cotton fibres catch the studio tent light at grazing angles (warm lifted yarn
    // tint, zero plastic glare)
    float fres = pow(1.0 - ndv, 2.2);
    vec3 fuzz_col = yalb * 1.16 + vec3(0.075, 0.068, 0.056);
    float lit = 0.46 + 0.54 * dk * sh;
    col += fuzz_col * fres * (0.34 + 0.10 * fiber) * (0.42 + 0.58 * crown) * ao_amb * lit;
    float rim = pow(max(dot(-V, rim_dir)*0.5+0.5, 0.0), 1.4) * pow(1.0 - ndv, 2.3);
    col += fuzz_col * rim * rimc * 0.44 * ao;
    // subtle broad cotton sheen on stitch crowns facing the key
    vec3 H = normalize(key_dir + V);
    col += yalb * keyc * STITCH_SHEEN * pow(max(dot(N,H),0.0), 5.0) * crown * sh * ao_key;
    if(chenille) col += fuzz_col * fres * .32 * lit * ao_amb;
  } else if(v_mat < 1.5 && v_amp > 1.5){
    // a catchlight on a safety eye: the soft box itself, pure white whatever the light does (never grey)
    frag = vec4(1.0, 1.0, 1.0, 1.0);
    return;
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
    float glow = 1.00 + 0.25 * pow(low, 1.5);
    // (glass deepens a colour as it darkens it: the ring keeps its chroma, EYE_RING_SAT, or it turns to grey mud)
    vec3 iris_s = max(mix(vec3(dot(iris_c, vec3(0.3, 0.59, 0.11))), iris_c, 1.10), vec3(0.0));
    vec3 ring_c = iris_s * fib * limb * inner * glow * vec3(1.04, 1.0, 0.94);
    // a plain black bead has the same warm crescent, faint: deep brown glass, not a hole
    float bead = (1.0 - has_iris) * smoothstep(0.60, 0.88, rho) * (1.0 - smoothstep(0.92, 0.98, rho)) * pow(low, 2.2);
    vec3 base = mix(vec3(0.0070, 0.0048, 0.0034), ring_c, ring) + vec3(0.050, 0.026, 0.012) * bead;
    float dk = max(dot(N,key_dir),0.0);
    col = base * (keyc * (0.36 + 0.30 * dk) * mix(0.8, 1.0, sh) + amb * 0.9) * mix(0.75, 1.0, ao);
    vec3 R = reflect(-V, N);
    float fr = pow(1.0-max(dot(N,V),0.0),5.0);
    // with drawn catchlights the lens mirrors the room only softly (a third glint beside the two reads as noise);
    // without them the key soft box is its catchlight
    float rk = max(dot(R,key_dir),0.0);
    float spec = (1.0 - v_h) * (smoothstep(0.978, 0.991, rk)*5.8*sh + pow(rk, 46.0)*0.38*sh);
    vec3 room = mix(gnd*1.1, sky*1.45, smoothstep(-0.15, 0.35, R.y)) * (0.58 + 0.42*smoothstep(0.0, 0.12, abs(R.y)));
    // (the room in the glass only toward the rim: a flat veil over the whole lens turns the black pupil grey)
    col += vec3(1.0,0.99,0.97)*spec + room*(0.003 + 0.30*fr)*mix(1.0, ao, 0.45);
    // a soft sheen across the top of the dome: the big soft box seen wide and dim in the glass
    // (only over the upper part of the picture: the pupil's middle and lower half stay deep black)
    col += vec3(1.0,0.98,0.95) * 0.10 * pow(max(dot(N, normalize(key_dir + V)), 0.0), 5.0) * sh
           * smoothstep(0.25, 0.90, v_uv.y);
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
  if(v_mat > 3.5){
    // floor: receives shadow and AO only, fades into the backdrop
    float d = length(v_pos.xz);
    // a soft studio floor: the key's cast shadow is soft, and the contact shadow (AO) grounds the toy
    // (only the occlusion proper counts: the faint AO far out on the floor would lay a grey slab under the toy)
    float lit = (0.86 + 0.14*shd) * mix(0.30, 1.0, smoothstep(0.15, 0.88, ao));
    float fade = smoothstep(floor_fade*0.5, floor_fade, d);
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

# the single crochet's shape (stitch units, one cell = one stitch x one round): each stitch is a V of two plump
# legs of twisted yarn, as the right side of crocheted fabric shows it. FOOT / TOP: half-distance of the two legs at
# the V's foot and its top, BOT / END: the V's foot and top in the round, W: a leg's half-thickness, PLIES: the
# strands twisted in the yarn, PITCH: one twist along a leg, PLY: the depth of the groove between plies, FUZZ: the
# loose cotton fibres' relief, BACK: the level of the yarn showing between legs, GAIN: the crown's tone (calibrate
# keeps the lit crown at the yarn's card colour).
STITCH = {"FOOT": 0.10, "TOP": 0.34, "BOT": 0.22, "END": 0.90, "W": 0.215, "PLIES": 3.0, "PITCH": 0.40,
          "PLY": 0.16, "FUZZ": 0.05, "BACK": 0.32, "BLEND": 0.08, "GAIN": 1.32, "RELIEF": 3.0,
          "CAV": 0.42, "RICH": 0.80, "SHEEN": 0.28, "PDLO": 0.10, "PDHI": 0.24,
          "BARY": 0.09, "BARW": 0.165, "BARH": 0.84, "ROWG": 0.55, "ROWW": 0.06,
          "POLE": 0.30, "PLO": 0.12, "PHI": 0.62}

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
// A hand-crocheted single crochet as the right side of a toy shows it: a V of two plump legs (the same V as the
// mesh's relief, piece.stitch_height), each leg a round strand of yarn whose plies twist along it, soft cotton fuzz
// over all of it. Neighbouring Vs press into each other; the round above lies over the feet of this one; between
// the legs the yarn under them shows, close under (a soft warm dip, never a hole).
// uv = (stitches along the round, rounds): one V per stitch of the pattern, never more or fewer.
// pd: how much of the fine detail (plies, fibres) the pixel can show, 0..1.
// Returns (height 0..1, tone of this stitch, fibre grain 0..1, ply 0..1 = on a ply's crown).
vec4 stitch_yarn(vec2 uv, float pd){
  float row0 = floor(uv.y);
  float y0 = clamp(fract(uv.y + 1e-4), 0.0, 1.0);
  float h = 0.0, tone = 1.0, ply = 0.5, fib = 0.5, top = 0.0;
  for(int dr = -1; dr <= 1; dr++){
    float row = row0 + float(dr);
    float y = y0 - float(dr);
    for(int k = -1; k <= 1; k++){
      vec2 id = vec2(floor(uv.x) + float(k), row);
      // hand-made charm: every stitch a little different in place, size, spread and tone
      float r1 = hash21(id) - 0.5;
      float r2 = hash21(id + vec2(19.7, 7.3)) - 0.5;
      float r3 = hash21(id + vec2(3.1, 41.9)) - 0.5;
      float x = uv.x - id.x;
      for(int lg = 0; lg < 2; lg++){
        float s = (lg == 0) ? -1.0 : 1.0;
        vec2 p0 = vec2(0.5 + s * STITCH_FOOT + r1 * 0.03, STITCH_BOT + r2 * 0.02);
        vec2 p1 = vec2(0.5 + s * (STITCH_TOP + r3 * 0.03) + r1 * 0.03, STITCH_END + r2 * 0.02);
        vec2 d = p1 - p0;
        float L = length(d);
        vec2 ax = d / L;
        vec2 rel = vec2(x, y) - p0;
        float al = dot(rel, ax);
        float ac = dot(rel, vec2(-ax.y, ax.x)) * s;          // (+ = toward the V's outside, both legs)
        float t = al / L;
        float tc = clamp(t, 0.0, 1.0);
        // a leg is fullest in its middle, its foot tucked under the round below's top and its top under the next
        float W = STITCH_W * (1.0 + r2 * 0.06) * (0.80 + 0.20 * sin(3.14159265 * tc));
        float ex = (t < 0.0) ? -al : max(al - L, 0.0);
        float dd = (ac * ac + ex * ex * 1.6) / (W * W);
        if(dd >= 1.0) continue;
        float e = sqrt(1.0 - dd);                            // a round strand in section
        e *= 0.80 + 0.20 * sin(3.14159265 * tc);
        // plies: PLIES strands twisted round the leg; seen from outside they cross it at a slant, the groove
        // between two plies narrow and soft (cos^2 crowns), mirrored on the two legs (they twist the same way
        // round their own axis, which leans apart)
        float ang = asin(clamp(ac / W, -1.0, 1.0)) / 3.14159265;     // -0.5..0.5 round the visible half
        float ph = STITCH_PLIES * (al / STITCH_PITCH + ang * s * 0.9 + r1 * 2.0);
        float tw = 0.5 + 0.5 * cos(6.2831853 * ph);
        float groove = pow(1.0 - tw, 2.5);
        float hst = e * (1.0 - STITCH_PLY * pd * groove) * (1.0 + r3 * 0.05);
        if(dr < 0) hst *= 0.90;                              // the round above lies over this one's feet
        if(hst > top){
          top = hst; ply = tw; tone = 1.0 + r1 * 0.032 + r2 * 0.016;
          // cotton fibres run along the plies
          vec2 fq = vec2(ph * 1.7, ac * 26.0 + id.x * 3.1 + id.y * 5.7);
          fib = 0.6 * vnoise(fq) + 0.4 * vnoise(fq * vec2(2.3, 2.9) + 11.0);
        }
        h = (h > 0.0) ? smax(h, hst, STITCH_BLEND) : hst;
      }
    }
  }
  // the top loops of the round below: the next round's legs are worked under them, so they lie across the cell's
  // foot as one continuous twisted strand along the round, a little under the Vs' crowns (one gentle swell per
  // stitch, the loop's own). Between the Vs' feet they show; it is what makes a round read as a row.
  {
    float yb = y0 - STITCH_BARY;
    float bw = STITCH_BARW * (1.0 + 0.05 * (hash21(vec2(floor(uv.x), row0) + 2.7) - 0.5));
    float db = (yb * yb) / (bw * bw);
    if(db < 1.0){
      float xs = fract(uv.x);
      float e = sqrt(1.0 - db) * (0.86 + 0.14 * cos(6.2831853 * (xs - 0.5)));
      float phb = STITCH_PLIES * (uv.x / STITCH_PITCH * 0.5 + asin(clamp(yb / bw, -1.0, 1.0)) / 3.14159265 * 0.9);
      float twb = 0.5 + 0.5 * cos(6.2831853 * phb);
      float hb = STITCH_BARH * e * (1.0 - STITCH_PLY * pd * pow(1.0 - twb, 2.5));
      if(hb > top){
        top = hb; ply = twb; tone = 0.985 + 0.02 * hash21(vec2(floor(uv.x), row0) + 5.1);
        vec2 fq = vec2(phb * 1.7, yb * 26.0 + row0 * 5.7);
        fib = 0.6 * vnoise(fq) + 0.4 * vnoise(fq * vec2(2.3, 2.9) + 11.0);
      }
      h = (h > 0.0) ? smax(h, hb, STITCH_BLEND) : hb;
    }
  }
  // between the legs the yarn under them shows, close under: a shallow warm dip, never a hole
  {
    float back = STITCH_BACK + 0.08 * vnoise(vec2(uv.x * 6.0 + row0 * 1.7, uv.y * 5.0));
    if(back > h){ ply = 0.5; fib = vnoise(vec2(uv.x * 13.0 + 7.0, uv.y * 5.0 + row0 * 3.3)); tone = 0.99; }
    h = smax(h, back, 0.12);
  }
  // the crease between two rounds: the Vs' tops of one round meet the next round's top-loop strand in one
  // continuous line along the round, deeper than any valley between two stitches of a round (rounds read as rows
  // of stitches, never as columns)
  {
    float yc = min(y0, 1.0 - y0);
    h *= 1.0 - STITCH_ROWG * exp(-(yc * yc) / (STITCH_ROWW * STITCH_ROWW));
  }
  // soft fuzz: loose fibres lift the surface a hair everywhere
  h = clamp(h + (fib - 0.5) * STITCH_FUZZ * pd, 0.0, 1.0);
  return vec4(h, tone, fib, ply);
}
"""
# embroidery floss (satin noses, mouths, brows): SHEEN / TIGHT the strength and tightness of the strands' broad
# sheen, RIM the pale rim where a strand turns away. They keep a black nose and mouth legible on a dark muzzle.
THREAD = {"SHEEN": 0.045, "TIGHT": 9.0, "RIM": 0.075}
for _k, _v in THREAD.items():
    _FS = _FS.replace("THREAD_" + _k, repr(float(_v)))
for _k, _v in STITCH.items():
    STITCH_GLSL = STITCH_GLSL.replace("STITCH_" + _k, repr(float(_v)))
    _FS = _FS.replace("STITCH_" + _k, repr(float(_v)))
from .chenille import PILE_GLSL
_FS = _FS.replace("STITCH_GLSL", STITCH_GLSL + PILE_GLSL)

def stitch_aspect(V, UV, F, on):
    """Per vertex: a stitch's width along its round over its height (round to round) on the surface, from the mesh
    and its stitch coordinates (u = stitches along the round, v = rounds). About 1 over a piece's fabric; it falls
    to 0 towards a pole (mr 6, a closing), where the round's stitches are gathered to a point. 1 where there are no
    stitch coordinates (on = False) or no cell to measure."""
    V = np.asarray(V, float); UV = np.asarray(UV, float); F = np.asarray(F, int)
    out = np.ones(len(V))
    if not len(F) or not np.any(on):
        return out
    F = F[on[F].all(axis=1)]
    if not len(F):
        return out
    e1 = V[F[:, 1]] - V[F[:, 0]]; e2 = V[F[:, 2]] - V[F[:, 0]]
    t1 = UV[F[:, 1]] - UV[F[:, 0]]; t2 = UV[F[:, 2]] - UV[F[:, 0]]
    det = t1[:, 0] * t2[:, 1] - t2[:, 0] * t1[:, 1]
    # (a triangle across a seam of the stitch coordinates, or a degenerate one, is no stitch cell)
    ok = (np.abs(det) > 1e-9) & (np.abs(t1).max(1) < 1.5) & (np.abs(t2).max(1) < 1.5)
    F, e1, e2, t1, t2, det = F[ok], e1[ok], e2[ok], t1[ok], t2[ok], det[ok]
    dpu = (e1 * t2[:, 1:2] - e2 * t1[:, 1:2]) / det[:, None]
    dpv = (e2 * t1[:, 0:1] - e1 * t2[:, 0:1]) / det[:, None]
    asp = np.linalg.norm(dpu, axis=1) / np.maximum(np.linalg.norm(dpv, axis=1), 1e-9)
    w = np.abs(det)
    num = np.zeros(len(V)); den = np.zeros(len(V))
    for k in range(3):
        np.add.at(num, F[:, k], w * asp); np.add.at(den, F[:, k], w)
    has = den > 0
    out[has] = num[has] / den[has]
    return out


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
        self.ctx.enable(moderngl.DEPTH_TEST)

    # scene ------------------------------------------------------------------------------------------------
    def set_scene(self, parts, floor=True, ao_dirs=96):
        self.prog["chenille"].value = any(p.get("chenille", False) for p in parts)
        V = []; N = []; C = []; H = []; M = []; F = []; off = 0
        self._eye_spans_new = []
        NB = []; UV = []; AMP = []
        for p in parts:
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
                H[-1] = np.full(n_v, 1.0 if eye.get("glints") else 0.0)
                # (in_col.r of the dome = its own radial coordinate, 0 at the dome's centre .. 1 at its rim)
                cc = np.array(C[-1], float); cc[:n_d, 0] = eye["rho"]; C[-1] = cc
                self._eye_spans_new.append((off - n_v, off - n_v + n_d))
                continue
            NB.append(nb if nb is not None else p["N"])
            UV.append(p["UV"] if (nb is not None and "UV" in p) else np.zeros((len(p["V"]), 2)))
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
            V = np.vstack([V, gv]); N = np.vstack([N, np.tile([0, 1.0, 0], (len(gv), 1))])
            C.append(np.tile([0.9, 0.9, 0.9], (len(gv), 1))); H.append(np.ones(len(gv))); M.append(np.full(len(gv), 4.0))
            F.append(gf + off)
        self.V = V.astype("f4"); self.N = N.astype("f4")
        self.NB = np.concatenate(NB).astype("f4"); self.UV = np.concatenate(UV).astype("f4")
        self.AMP = np.concatenate(AMP).astype("f4")
        self.ASP = stitch_aspect(self.V, self.UV, np.concatenate(F), self.AMP > 0).astype("f4")
        C = np.concatenate(C)
        # inverse of the measured transfer curve (calibrate.py): dark yarns otherwise come out lifted by the
        # studio's ambient and sheen; applied to everything but the floor
        Mcat = np.concatenate(M)
        obj = Mcat < 3.5
        keep = [C[a:b, 0].copy() for a, b in self._eye_spans_new]
        if self.use_calibration:
            C[obj] = calibrated(C[obj], self.cal_out)
        for (a, b), k in zip(self._eye_spans_new, keep):
            C[a:b, 0] = k
        self.C = C.astype("f4"); self.H = np.concatenate(H).astype("f4")
        self.M = np.concatenate(M).astype("f4"); self.F = np.concatenate(F).astype("i4")
        self.n_obj = n_obj
        self.F_obj = np.concatenate(F[:len(parts)]).astype("i4")
        self.AO = self._bake_ao(ao_dirs).astype("f4")
        if self._floor_ng:
            ng = self._floor_ng
            self.AO[n_obj:] = _box_blur(self.AO[n_obj:].reshape(ng, ng), 9).ravel()
        self._upload()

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
                          self.NB, self.UV, self.AMP[:, None], self.ASP[:, None]]).astype("f4")
        self.vbo = ctx.buffer(data.tobytes())
        self.ibo = ctx.buffer(self.F.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 3f 1f 1f 1f 3f 2f 1f 1f",
                                                 "in_pos", "in_nrm", "in_col", "in_ao", "in_h", "in_mat",
                                                 "in_nb", "in_uv", "in_amp", "in_asp")], self.ibo)
        self.vbo_d = ctx.buffer(self.V.tobytes())
        self.ibo_d = ctx.buffer(self.F_obj.tobytes())
        self.vao_d = ctx.vertex_array(self.dprog, [(self.vbo_d, "3f", "in_pos")], self.ibo_d)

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
        p["bg_col"].value = tuple(bgc); p["exposure"].value = float(self.exposure); p["floor_fade"].value = float(self.radius * 3.2)
        p["transparent"].value = 1.0 if transparent else 0.0
        p["floor_c"].value = (float(self.center[0]), float(self.center[2])); p["shadow_r"].value = float(self.radius * 1.5)
        p["frame_px"].value = float(S)
        self.vao.render(moderngl.TRIANGLES)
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
        for o in (fbo, col_rb, dep_rb, sfbo, stex):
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
