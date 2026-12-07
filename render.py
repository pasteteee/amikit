"""Studio renderer (moderngl, OpenGL 3.3): soft key light with shadow, ambient occlusion baked per vertex from many
directions, yarn sheen and groove darkening, glossy safety eyes, a soft floor. Renders the four views used by
the concept turntables (front, 3/4, side, back).
"""
from __future__ import annotations
import numpy as np
import moderngl
from PIL import Image

VIEWS = {"front": 0.0, "34": 35.0, "side": 90.0, "back": 180.0}
# measured by calibrate.py (input grey -> rendered lit-front grey, sRGB); its inverse is applied to colours
CAL_IN = np.array([0.0, 0.05, 0.169, 0.287, 0.406, 0.525, 0.644, 0.762, 0.881, 1.0])
# (re-measured 2026-12-07 for the deep stitch relief, the lower fill / ambient and the ACES curve at exposure 0.72.
# White yarn's lit front is 0.92, not 0.99: as in a photo, white yarn keeps its shading instead of clipping.)
CAL_OUT = np.array([0.010, 0.029, 0.122, 0.271, 0.452, 0.612, 0.733, 0.818, 0.878, 0.919])

_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in float in_ao; in float in_h; in float in_mat;
in vec3 in_nb; in vec2 in_uv; in float in_amp;
out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out float v_ao; out float v_h; out float v_mat; out vec4 v_ls;
out vec3 v_nb; out vec2 v_uv; out float v_amp;
void main(){
  v_pos=in_pos; v_nrm=in_nrm; v_col=in_col; v_ao=in_ao; v_h=in_h; v_mat=in_mat;
  v_nb=in_nb; v_uv=in_uv; v_amp=in_amp;
  v_ls = light_mvp*vec4(in_pos,1.0);
  gl_Position = mvp*vec4(in_pos,1.0);
}
"""

_FS = """
#version 330
uniform vec3 cam; uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir;
uniform sampler2D shadow_map; uniform float shadow_texel; uniform float exposure; uniform vec3 bg_col; uniform float floor_fade;
uniform float transparent; uniform vec2 floor_c; uniform float shadow_r; uniform float frame_px;
in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in float v_ao; in float v_h; in float v_mat; in vec4 v_ls;
in vec3 v_nb; in vec2 v_uv; in float v_amp;
out vec4 frag;
STITCH_GLSL
vec3 to_lin(vec3 c){ return pow(c, vec3(2.2)); }
// ACES filmic curve (Narkowicz fit): a soft shoulder keeps lit yarn from clipping to chalk and a toe keeps the
// shaded folds deep. Colours stay true because calibrate.py measures this very curve and render.py inverts it.
vec3 aces_raw(vec3 x){ return (x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14); }
// (white point at 2.2: the curve reaches 1 there, so white yarn keeps its shading instead of living on the shoulder)
vec3 aces(vec3 x){ return clamp(aces_raw(x) / aces_raw(vec3(2.2)), 0.0, 1.0); }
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
void main(){
  vec3 N = normalize(v_nrm);
  vec3 V = normalize(cam - v_pos);
  float hpx = v_h;
  float yarn_var = 1.0;
  float fiber = 0.5;
  float detail = 0.0;
  if(v_amp > 0.0 && v_mat < 0.5){
    // per-pixel hand-crocheted single crochet: a plump V of two twisted yarn legs and the top loop, deep
    // holes between the stitches, every stitch a little different
    vec2 fw = fwidth(v_uv);
    // far away (a stitch under ~3 px) the relief fades to its average, so distant views neither shimmer nor
    // change brightness
    detail = 1.0 - smoothstep(0.22, 0.50, max(fw.x, fw.y));
    vec4 sy = stitch_yarn(v_uv);
    hpx = mix(0.62, sy.x, detail);
    yarn_var = mix(1.0, sy.y * (0.93 + 0.07 * sy.w), detail);
    fiber = sy.z;
    N = bump_normal(normalize(v_nb), v_amp * 1.45 * (hpx - 0.46));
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
  float sh = mix(0.42, 1.0, shd);     // a big soft box: shadows are soft, never black, but they are shadows
  float ao = v_ao;
  vec3 col;
  // studio: one warm key soft box, a weak cool fill, a rim, and a dim room. The fill and the room are kept low
  // on purpose - with them high every fold fills in and yarn turns to chalk.
  vec3 keyc = vec3(1.0,0.955,0.89)*2.30; vec3 fillc = vec3(0.93,0.94,1.0)*0.56; vec3 rimc = vec3(1.0,0.96,0.90)*0.70;
  vec3 sky = vec3(0.93,0.95,1.0)*0.50; vec3 gnd = vec3(0.92,0.83,0.73)*0.62;   // warm bounce off the backdrop
  vec3 amb = mix(gnd, sky, N.y*0.5+0.5);
  // ambient occlusion at photo strength: it closes the room light fully, and the soft boxes partly (a fold
  // under a chin or inside a curled ear is hidden from most of a big light too)
  float ao_amb = pow(ao, 1.25);
  float ao_key = mix(1.0, ao, 0.30);
  float ao_fill = mix(1.0, ao, 0.55);
  if(v_mat < 0.5 || v_mat > 2.5){
    // cotton / milk-cotton amigurumi yarn
    // the holes between stitches and the grooves between rounds: down to 0.40 of the yarn's brightness in the
    // deepest point, as in a macro photo; the yarn inside them is lit by yarn, so they go deeper in colour,
    // not grey
    // (a mesh without per-pixel stitches - a folded cuff's back layer, a rim - carries no hole depth: its own
    // relief shades it, softly)
    float cav_lo = (v_amp > 0.0) ? 0.40 : 0.80;
    float cav = (v_mat < 0.5) ? mix(cav_lo, 1.0, smoothstep(0.03, 0.66, hpx)) : 1.0;
    float mx = max(max(alb.r, alb.g), max(alb.b, 1e-3));
    vec3 cavc = pow(vec3(cav), vec3(1.0) + 0.10 * (1.0 - alb / mx));
    float wrap = 0.38;
    float dk = max((dot(N,key_dir)+wrap)/(1.0+wrap), 0.0);
    float df = max((dot(N,fill_dir)+0.6)/1.6, 0.0);
    float ndv = max(dot(N,V), 0.0);
    float crown = (v_mat < 0.5) ? smoothstep(0.30, 0.90, hpx) : 1.0;
    vec3 yalb = alb * yarn_var * (0.965 + 0.07 * fiber);
    vec3 light = keyc*dk*sh*ao_key + fillc*df*ao_fill + amb*ao_amb;
    col = yalb * light * cavc;
    // fuzzy halo: loose fibres catch the light at grazing angles. Warm and muted, the yarn's own colour a
    // little lifted - never a white plastic gloss
    float fres = pow(1.0 - ndv, 2.4);
    vec3 fuzz_col = yalb * 1.20 + vec3(0.085, 0.070, 0.052);
    float lit = 0.35 + 0.65 * dk * sh;
    col += fuzz_col * fres * (0.30 + 0.14 * fiber) * (0.40 + 0.60 * crown) * ao_amb * lit;
    float rim = pow(max(dot(-V, rim_dir)*0.5+0.5, 0.0), 1.4) * pow(1.0 - ndv, 2.5);
    col += fuzz_col * rim * rimc * 0.50 * ao;
    // cotton has a faint broad sheen on the crowns of the plies facing the key (micro-roughness, no gloss)
    vec3 H = normalize(key_dir + V);
    col += yalb * keyc * 0.035 * pow(max(dot(N,H),0.0), 9.0) * crown * sh * ao_key;
    col *= mix(1.0, ao, 0.12);
  } else if(v_mat < 1.5){
    // glossy safety eye / nose: a deep dark dome that mirrors the studio
    float dk = max(dot(N,key_dir),0.0);
    float lum = dot(alb, vec3(0.3,0.59,0.11));
    float chroma = max(max(alb.r, alb.g), alb.b) - min(min(alb.r, alb.g), alb.b);
    float er = length(v_uv);                      // 0 at the dome's centre .. 1 at its rim (eyes only)
    float iris = smoothstep(0.02, 0.06, chroma + lum * 0.5) * step(0.001, er);
    vec3 base = alb;
    if(iris > 0.0){
      // a coloured iris under the lens: fine radial fibres, a dark limbal ring round it and round the pupil,
      // and the warm glow the lens throws on the side opposite the catchlight
      float ang = atan(v_uv.y, v_uv.x);
      float fib = 0.70 + 0.60 * vnoise(vec2(ang * 14.0, er * 4.0));
      float limb = 1.0 - 0.62 * smoothstep(0.74, 0.96, er);
      float glow = 0.85 + 1.5 * smoothstep(0.15, 0.85, 0.5 - 0.5 * dot(N, key_dir) * 1.25);
      base = mix(alb, alb * fib * limb * glow * vec3(1.06, 1.0, 0.92), iris);
    }
    col = base * (keyc*dk*sh*mix(0.55, 0.35, iris) + amb*ao*mix(1.0, 1.9, iris));
    vec3 R = reflect(-V, N);
    // the key soft box: one crisp window in the upper-left quadrant, with a soft bloom round it; the fill is a
    // faint second glint. Two equal reflections on opposite sides read as noise, not as a glossy eye.
    float rk = max(dot(R,key_dir),0.0);
    float spec = smoothstep(0.972, 0.989, rk)*5.5*sh + pow(rk, 60.0)*0.55*sh
               + smoothstep(0.990, 0.997, max(dot(R,fill_dir),0.0))*0.55;
    float fr = pow(1.0-max(dot(N,V),0.0),5.0);
    float env = 0.030 + 0.42*fr;
    // the room in the dome: bright backdrop above, the warm floor below, a dark line at the horizon
    vec3 room = mix(gnd*1.5, sky*2.0, smoothstep(-0.15, 0.35, R.y)) * (0.55 + 0.45*smoothstep(0.0, 0.12, abs(R.y)));
    col += vec3(1.0,0.985,0.96)*spec + room*env*mix(1.0, ao, 0.6);
  } else {
    // embroidery thread: twisted floss, smoother than yarn, a soft sheen along the strand
    float dk = max((dot(N,key_dir)+0.25)/1.25,0.0);
    float groove = mix(0.50, 1.0, smoothstep(0.05, 0.6, hpx));
    vec3 talb = alb * (0.94 + 0.12 * fiber) + vec3(0.012, 0.010, 0.009) * fiber;   // (black floss is never a hole)
    col = talb*(keyc*dk*sh*ao_key*0.72 + fillc*0.5 + amb*ao_amb) * groove;
    vec3 H = normalize(key_dir+V);
    col += (talb*0.6 + vec3(0.05,0.045,0.04))*keyc*0.16*pow(max(dot(N,H),0.0),22.0)*sh*hpx;
    col += (talb + vec3(0.03))*pow(1.0-max(dot(N,V),0.0), 3.0)*0.10*ao;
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
  col = aces(col * exposure);
  frag = vec4(pow(col, vec3(1.0/2.2)), 1.0);
}
"""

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
// One strand of yarn from a to b, a round cord of radius rad (stitch units): its dome height 0..1, and where
// the point is along it (s 0..1) and across it (ac -1..1) for the ply twist.
float yarn_leg(vec2 p, vec2 a, vec2 b, float rad, out float s, out float ac){
  vec2 d = b - a; vec2 q = p - a;
  s = clamp(dot(q, d) / dot(d, d), 0.0, 1.0);
  vec2 r = q - s * d;
  ac = dot(r, normalize(vec2(-d.y, d.x))) / rad;
  float t2 = dot(r, r) / (rad * rad);
  return t2 < 1.0 ? pow(1.0 - t2, 0.55) : 0.0;
}
// A single crochet seen from the right side, the same V as the mesh relief (piece.stitch_height): two plump
// legs that meet at the bottom centre and open to the top corners, the top loop lying in the groove between
// rounds, and nothing but a deep hole between them (beside the V's foot and inside its mouth).
// uv = (stitches along the round, rounds). Neighbour stitches are drawn too, so legs overlap across borders.
// Returns (height 0..1, tone of this stitch, fibre grain 0..1, ply 0..1 = on a ply's crown).
vec4 stitch_yarn(vec2 uv){
  float row = floor(uv.y);
  float y = clamp(fract(uv.y + 1e-4), 0.0, 1.0);
  float h = 0.0, tone = 1.0, ply = 0.5, fib = 0.5;
  for(int k = -1; k <= 1; k++){
    vec2 id = vec2(floor(uv.x) + float(k), row);
    // hand work: every stitch its own place, lean, height and tone (+-2..3 %), from its integer (row, stitch)
    float r1 = hash21(id) - 0.5;
    float r2 = hash21(id + vec2(19.7, 7.3)) - 0.5;
    float r3 = hash21(id + vec2(3.1, 41.9)) - 0.5;
    float x = uv.x - id.x;
    float jx = r1 * 0.05, lean = r2 * 0.06, hs = 1.0 + r3 * 0.06;
    for(int j = 0; j < 2; j++){
      float sg = (j == 0) ? -1.0 : 1.0;
      vec2 a = vec2(0.5 + jx + sg * 0.085, 0.13);
      vec2 b = vec2(0.5 + jx + sg * 0.335 + lean, 0.85 + r3 * 0.03);
      float s, ac;
      float e = yarn_leg(vec2(x, y), a, b, 0.285, s, ac);
      if(e <= 0.0) continue;
      // 3-4 plies twisted along the strand: slanted bands, grooves between them
      float tw = 0.5 + 0.5 * cos(6.2831853 * (s * 2.7 + ac * 0.50 + r1 * 3.0));
      float hh = e * (0.80 + 0.20 * sin(3.14159265 * s)) * hs * ((j == 1) ? 1.0 : 0.94) * (0.87 + 0.13 * tw);
      if(hh > h){
        h = hh; ply = tw;
        tone = 1.0 + r1 * 0.05 + r2 * 0.02;
        fib = vnoise(vec2(s * 13.0 + id.x * 3.1, ac * 4.0 + id.y * 5.7));
      }
    }
  }
  // the top loop: a strand lying along the round in the groove between two rounds, lower than the legs
  {
    float yy = (y < 0.5) ? y + 1.0 : y;
    float t = (yy - 0.995) / 0.105;
    float e = 1.0 - t * t;
    if(e > 0.0){
      float tw = 0.5 + 0.5 * cos(6.2831853 * (uv.x * 2.6 + t * 0.5));
      float hb = 0.50 * pow(e, 0.55) * (0.88 + 0.12 * tw);
      if(hb > h){ h = hb; ply = tw; fib = vnoise(vec2(uv.x * 13.0, t * 4.0 + row * 5.7)); tone = 1.0; }
    }
  }
  // inside the V's mouth and beside its foot there is no empty hole with a flat floor: the stitch's own post
  // crosses behind the legs (a strand lying across, half a leg deep) and under it the yarn of the fabric's
  // back, uneven and dark. A flat floor read as a clean cut-out triangle - plastic, not yarn.
  {
    float t = (y - 0.50) / 0.20;
    float e = max(1.0 - t * t, 0.0);
    float tw = 0.5 + 0.5 * cos(6.2831853 * (uv.x * 3.1 + t * 0.5 + row * 0.37));
    float post = 0.34 * pow(e, 0.6) * (0.85 + 0.15 * tw);
    float back = 0.10 + 0.12 * vnoise(vec2(uv.x * 6.0 + row * 1.7, uv.y * 5.0));
    float fl = max(post, back);
    if(fl > h){ h = fl; ply = tw; fib = vnoise(vec2(uv.x * 13.0 + 7.0, t * 4.0 + row * 3.3)); tone = 0.97; }
  }
  h = clamp(h + (fib - 0.5) * 0.07 * step(0.001, h), 0.0, 1.0);
  return vec4(h, tone, fib, ply);
}
"""
_FS = _FS.replace("STITCH_GLSL", STITCH_GLSL)

_DEPTH_VS = """
#version 330
uniform mat4 mvp; in vec3 in_pos;
void main(){ gl_Position = mvp*vec4(in_pos,1.0); }
"""
_DEPTH_FS = """
#version 330
void main(){}
"""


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
        self.use_calibration = True      # calibrate.py measures the raw transfer curve with this off
        self.bump = 1.0                  # per-pixel stitch relief strength (0 = the mesh's own relief only)
        self.exposure = 0.72
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.dprog = self.ctx.program(vertex_shader=_DEPTH_VS, fragment_shader=_DEPTH_FS)
        self.ctx.enable(moderngl.DEPTH_TEST)

    # scene ------------------------------------------------------------------------------------------------
    def set_scene(self, parts, floor=True, ao_dirs=96):
        V = []; N = []; C = []; H = []; M = []; F = []; off = 0
        NB = []; UV = []; AMP = []
        for p in parts:
            V.append(p["V"]); N.append(p["N"]); C.append(p["C"]); H.append(p["H"])
            M.append(np.full(len(p["V"]), float(p["mat"]))); F.append(p["F"] + off); off += len(p["V"])
            # per-pixel stitch relief (yarn pieces made by toy._mesh_piece): base normal, stitch coords, amplitude
            nb = p.get("NB")
            NB.append(nb if nb is not None else p["N"])
            UV.append(p["UV"] if (nb is not None and "UV" in p) else np.zeros((len(p["V"]), 2)))
            AMP.append(p["AMP"] * self.bump if (nb is not None and "AMP" in p) else np.zeros(len(p["V"])))
        V = np.concatenate(V); N = np.concatenate(N)
        lo, hi = V.min(0), V.max(0)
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
        C = np.concatenate(C)
        # inverse of the measured transfer curve (calibrate.py): dark yarns otherwise come out lifted by the
        # studio's ambient and sheen; applied to everything but the floor
        Mcat = np.concatenate(M)
        obj = Mcat < 3.5
        if self.use_calibration:
            C[obj] = np.interp(C[obj], CAL_OUT, CAL_IN)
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
                          self.NB, self.UV, self.AMP[:, None]]).astype("f4")
        self.vbo = ctx.buffer(data.tobytes())
        self.ibo = ctx.buffer(self.F.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f 3f 1f 1f 1f 3f 2f 1f",
                                                 "in_pos", "in_nrm", "in_col", "in_ao", "in_h", "in_mat",
                                                 "in_nb", "in_uv", "in_amp")], self.ibo)
        self.vbo_d = ctx.buffer(self.V.tobytes())
        self.ibo_d = ctx.buffer(self.F_obj.tobytes())
        self.vao_d = ctx.vertex_array(self.dprog, [(self.vbo_d, "3f", "in_pos")], self.ibo_d)

    def _depth_view(self, d, res):
        """Orthographic depth map of the toy seen from direction d (looking along -d)."""
        c = self.center; R = self.radius * 1.15
        eye = c + d * R * 3
        up = (0, 1, 0) if abs(d[1]) < 0.95 else (0, 0, 1)
        view = look_at(eye, c, up)
        proj = ortho(R, R * 1.0, R * 5.0)
        mvp = proj @ view
        if not hasattr(self, "_dfbo") or self._dfbo_res != res:
            self._dtex = self.ctx.depth_texture((res, res))
            self._dfbo = self.ctx.framebuffer(depth_attachment=self._dtex)
            self._dfbo_res = res
        self._dfbo.use(); self._dfbo.clear(depth=1.0)
        self.dprog["mvp"].write(_gl(mvp))
        self.vao_d.render(moderngl.TRIANGLES)
        depth = np.frombuffer(self._dtex.read(alignment=1), dtype="f4").reshape(res, res)
        return mvp, depth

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
        for v in which:
            ims[v] = self.render(VIEWS[v], **kw)
            if out_prefix:
                ims[v].save(f"{out_prefix}{v}.png")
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
