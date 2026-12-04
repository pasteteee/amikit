"""Studio renderer (moderngl, OpenGL 3.3): soft key light with shadow, ambient occlusion baked per vertex from many
directions, yarn sheen and groove darkening, glossy safety eyes, a soft floor. Renders the four views used by
the concept turntables (front, 3/4, side, back).
"""
from __future__ import annotations
import numpy as np
import moderngl
from PIL import Image

# the one backdrop colour of every render (the guide fox's cream); set AMIKIT_BACKGROUND to change it everywhere
import os as _os
BACKGROUND = _os.environ.get("AMIKIT_BACKGROUND", "#FBF3E7")

VIEWS = {"front": 0.0, "34": 35.0, "side": 90.0, "back": 180.0}
# measured by calibrate.py (input grey -> rendered lit-front grey, sRGB); its inverse is applied to colours
CAL_IN = np.array([0.0, 0.05, 0.169, 0.287, 0.406, 0.525, 0.644, 0.762, 0.881, 1.0])
# (re-measured 2026-10-09 after the per-pixel stitch relief; the 2026-10-08 softer light had left the old curve
# 5-12 % too dark in the mid-tones, so colours rendered lighter / paler than entered)
CAL_OUT = np.array([0.089, 0.103, 0.201, 0.324, 0.455, 0.582, 0.710, 0.838, 0.953, 0.990])

_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
uniform float stitch_scale;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in float in_ao; in float in_h; in float in_mat;
in vec3 in_nb; in vec2 in_uv; in float in_amp;
out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out float v_ao; out float v_h; out float v_mat; out vec4 v_ls;
out vec3 v_nb; out vec2 v_uv; out float v_amp;
void main(){
  v_pos=in_pos; v_nrm=in_nrm; v_col=in_col; v_ao=in_ao; v_h=in_h; v_mat=in_mat;
  v_nb=in_nb; v_uv=in_uv * stitch_scale; v_amp=in_amp / stitch_scale;
  v_ls = light_mvp*vec4(in_pos,1.0);
  gl_Position = mvp*vec4(in_pos,1.0);
}
"""

_FS = """
#version 330
uniform vec3 cam; uniform vec3 key_dir; uniform vec3 fill_dir; uniform vec3 rim_dir;
uniform sampler2D shadow_map; uniform float shadow_texel; uniform float exposure; uniform vec3 bg_col; uniform float floor_fade;
uniform float transparent; uniform float relief_k; uniform float leg_r; uniform float ply_n; uniform float ply_tilt; uniform float leg_open; uniform float ply_depth; uniform float leg_y0; uniform float leg_y1; uniform float row_drop; uniform float relief_light; uniform float cav_min; uniform float prof_k; uniform float stagger; uniform vec2 floor_c; uniform float shadow_r; uniform float frame_px; uniform float soft_look;
in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in float v_ao; in float v_h; in float v_mat; in vec4 v_ls;
in vec3 v_nb; in vec2 v_uv; in float v_amp;
out vec4 frag;
STITCH_GLSL
vec3 to_lin(vec3 c){ return pow(c, vec3(2.2)); }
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
void main(){
  vec3 N = normalize(v_nrm);
  vec3 V = normalize(cam - v_pos);
  float hpx = v_h;
  float yarn_var = 1.0;
  float crown_ply = 0.0;
  float cavity = 0.0;
  vec3 nb_keep = N;
  float far_k = 0.0;
  if(v_amp > 0.0 && v_mat < 0.5){
    // per-pixel single-crochet relief (stitch_yarn): plump twisted V-legs, plies, cotton nap; bump by the
    // surface gradient (Mikkelsen 2010)
    vec3 Nb = normalize(v_nb);
    // every other round sits half a stitch over (the next round's stitches nest between the previous round's
    // legs, as seen on a stuffed piece): a dense brick-like crochet texture instead of knit-like columns
    vec2 uvs = vec2(v_uv.x + stagger * 0.5 * floor(v_uv.y), v_uv.y);
    vec2 cell = floor(uvs);
    vec2 fuv = vec2(fract(uvs.x), clamp(fract(uvs.y + 1e-4), 0.0, 1.0));
    // a stitch ~ (1 / fw) pixels wide: plies and fibres need ~10 px a stitch to read without shimmer
    float fw = max(length(fwidth(v_uv)), 1e-5);
    float detail = 1.0 - smoothstep(0.06, 0.16, fw);
    vec4 sy = stitch_yarn(cell, fuv, detail);
    hpx = sy.x;
    yarn_var = sy.y;
    crown_ply = sy.z;
    cavity = sy.w;
    // seen from afar (a stitch ~10 px or less) a photo shows the fabric as a fine even texture: calm the relief
    far_k = smoothstep(0.05, 0.14, fw);
    float hw = v_amp * relief_k * mix(1.0, 0.55, far_k) * mix(1.0, 0.72, soft_look) * (hpx - 0.45);
    nb_keep = Nb;
    vec3 dpdx = dFdx(v_pos), dpdy = dFdy(v_pos);
    float dhdx = dFdx(hw), dhdy = dFdy(hw);
    vec3 r1 = cross(dpdy, Nb), r2 = cross(Nb, dpdx);
    float det = dot(dpdx, r1);
    vec3 grad = sign(det) * (dhdx * r1 + dhdy * r2);
    vec3 Nn = normalize(abs(det) * Nb - grad);
    if(abs(det) > 1e-12) N = Nn;
  }
  if(dot(N,V) < 0.0 && v_mat < 3.5) N = -N;
  vec3 alb = to_lin(v_col);
  // soft look (AI-photo yarn): colours a touch lighter and calmer, studio shadows lifted
  if(v_mat < 0.5 || v_mat > 2.5 && v_mat < 3.5){
    float lum = dot(alb, vec3(0.2126, 0.7152, 0.0722));
    alb = mix(alb, vec3(lum), 0.03 * soft_look);
    alb = mix(alb, vec3(1.0), 0.015 * soft_look);
  }
  float sh = mix(mix(0.56, 0.62, soft_look), 1.0, shadow());   // big soft boxes: shadows are soft and never black (photo-studio look)
  float ao = v_ao;
  vec3 col;
  vec3 keyc = vec3(1.0,0.96,0.90)*2.35; vec3 fillc = vec3(0.95,0.93,0.98)*0.72; vec3 rimc = vec3(1.0,0.97,0.93)*0.75;
  vec3 sky = vec3(0.95,0.95,0.99)*0.54; vec3 gnd = vec3(0.88,0.82,0.75)*1.04;   // warm creamy studio bounce
  vec3 amb = mix(gnd, sky, N.y*0.5+0.5);
  if(v_mat < 0.5 || v_mat > 2.5){
    // matte cotton yarn in a soft studio: wrapped diffuse, grooves between strands darkened in the yarn's own
    // deeper colour (light bounces between coloured fibres), a soft sheen along the plies' crowns, a short nap
    // on the silhouette. No plastic highlight.
    bool st = v_mat < 0.5;
    vec3 yalb = alb * (st ? yarn_var : 1.0);
    float wrap = 0.5;
    float dk = max((dot(N,key_dir)+wrap)/(1.0+wrap), 0.0);
    float df = max((dot(N,fill_dir)+wrap)/(1.0+wrap), 0.0);
    float ndv = max(dot(N,V), 0.0);
    float cv = st ? cavity * mix(1.0, 0.6, far_k) : 0.0;
    // a groove keeps ~45 % of the light and turns a deeper, more saturated shade of the yarn
    vec3 deep = pow(max(yalb, vec3(1e-4)), vec3(1.35));
    vec3 base = mix(yalb, deep, cv * 0.55);
    float occl = mix(1.0, mix(cav_min, 0.8, soft_look), cv * cv) * mix(1.0, ao, mix(0.55, 0.32, soft_look));
    col = base * (keyc*dk*sh + fillc*df + amb*mix(1.22, 0.86, soft_look)) * occl;
    // strands are lit by the key across their own roundness more than the soft studio shows on big forms
    if(st){
      vec3 nbf = (dot(nb_keep, V) < 0.0) ? -nb_keep : nb_keep;
      float rl = dot(N, key_dir) - dot(nbf, key_dir);
      col *= clamp(1.0 + rl * relief_light * mix(1.0, 0.5, far_k), 0.35, 1.6);
    }
    // sheen: cotton plies catch the key light as soft streaks across the strand
    vec3 H = normalize(key_dir + V);
    float sheen = pow(max(dot(N, H), 0.0), 9.0) * (st ? crown_ply : 0.4);
    col += mix(yalb, vec3(1.0), 0.45) * keyc * sheen * mix(0.075, 0.11, soft_look) * sh * ao;
    // soft look: a broad satin sheen over the forms (mercerised cotton in a photo), not only on the plies
    col += mix(yalb, vec3(1.0), 0.6) * keyc * pow(max(dot(nb_keep, H), 0.0), 6.0) * 0.045 * soft_look * sh * ao;
    // nap: short fibres light up along the silhouette
    vec3 nbv = st ? ((dot(nb_keep, V) < 0.0) ? -nb_keep : nb_keep) : N;
    float fres = pow(1.0 - max(dot(nbv, V), 0.0), 3.0);
    float rim = pow(max(dot(-V, rim_dir)*0.5+0.5, 0.0), 1.8) * fres;
    col += mix(yalb, vec3(1.0, 0.97, 0.93), 0.4) * (fres * 0.14 * (1.0 - cv) + rim * 0.30) * ao;
    // soft look: fuzz - loose fibres catch light where the surface turns away, broken up like a halo of nap
    float fz = vnoise(gl_FragCoord.xy * 0.9) * 0.6 + vnoise(gl_FragCoord.xy * 0.23) * 0.4;
    float edge = pow(1.0 - max(dot(nbv, V), 0.0), 2.0);
    col += mix(yalb, vec3(1.0, 0.98, 0.95), 0.25) * edge * (0.05 + 0.16 * fz) * soft_look * mix(0.6, 1.0, ao);
  } else if(v_mat < 1.5){
    // glossy plastic (safety eyes, noses)
    float dk = max(dot(N,key_dir),0.0);
    col = alb * (keyc*dk*sh*0.6 + amb*ao);
    vec3 R = reflect(-V, N);
    // one main catchlight (the key; printed glints sit there too) and a faint fill glint: two equal sharp
    // reflections on opposite sides read as noise, not as a glossy eye
    float spec = pow(max(dot(R,key_dir),0.0), 180.0)*9.0*sh + pow(max(dot(R,fill_dir),0.0), 90.0)*0.35;
    float soft = smoothstep(0.80, 0.97, dot(R, normalize(key_dir+vec3(0.0,0.3,0.0))))*0.6*sh;
    float env = 0.015 + 0.35*pow(1.0-max(dot(N,V),0.0),5.0);
    col += vec3(1.0)*(spec + soft*0.2) + mix(gnd,sky,R.y*0.5+0.5)*env*ao*1.5;
    // soft look: the big round catchlight of a toy photo's softbox, sharp-edged, upper side of the eye
    // fixed to the camera (photographers place it there): up and a little to the side of the eye's centre
    vec3 cdir = normalize(V + normalize(cross(V, vec3(0.0, 1.0, 0.0))) * 0.28 + vec3(0.0, 0.62, 0.0));
    float cl = smoothstep(0.952, 0.962, dot(N, cdir));
    float cl2 = smoothstep(0.985, 0.99, dot(N, normalize(V - normalize(cross(V, vec3(0.0, 1.0, 0.0))) * 0.25 - vec3(0.0, 0.42, 0.0))));
    col = mix(col, vec3(1.0), clamp((cl + 0.6 * cl2) * soft_look, 0.0, 1.0));
    // a glass / acrylic eye: the key light refracts through the dome and lights the iris on the far side
    // (the warm glow low in a brown eye of a photo); a black eye shows almost none of it
    vec3 kf = normalize(key_dir - dot(key_dir, V) * V);
    float glow = pow(max(dot(N - dot(N, V) * V, -kf), 0.0), 1.2);
    col += alb * keyc * 0.75 * glow * sh;
  } else {
    // embroidery thread: smoother than yarn, a little sheen
    float dk = max((dot(N,key_dir)+0.2)/1.2,0.0);
    col = alb*(keyc*dk*sh + amb*ao*1.2);
    vec3 H = normalize(key_dir+V);
    col += keyc*0.08*pow(max(dot(N,H),0.0),30.0)*sh;
  }
  if(v_mat > 3.5){
    // floor: receives shadow and AO only, fades into the backdrop
    float d = length(v_pos.xz);
    // a soft studio floor: the key's cast shadow is faint (big soft boxes), the contact shadow (AO) carries it
    float lit = (0.80 + 0.20*sh) * (0.42 + 0.58*ao);
    float fade = smoothstep(floor_fade*0.5, floor_fade, d);
    if(transparent > 0.5){
      // transparent preview: the floor is only its contact shadow, a warm dark veil over whatever is behind
      // the faint AO far out on the floor would read as a grey veil: keep only the shadow proper
      // and it falls off radially to nothing well inside the floor and the frame, so a tile never shows its edge
      float fall = 1.0 - smoothstep(shadow_r*0.45, shadow_r, length(v_pos.xz - floor_c));
      // and to nothing at the frame's border too (a tall toy's frame cuts the floor in front of it)
      vec2 fc = min(gl_FragCoord.xy, vec2(frame_px) - gl_FragCoord.xy);
      fall *= smoothstep(0.0, frame_px*0.08, min(fc.x, fc.y));
      float a = clamp(((1.0 - lit) - 0.05) * fall * 1.25, 0.0, 0.85);
      frag = vec4(0.17, 0.11, 0.09, a);
      return;
    }
    vec3 fl = to_lin(bg_col) * lit * 1.0;
    col = mix(fl, to_lin(bg_col), fade);
  }
  // filmic-ish tone map; exposure calibrated so a lit front surface shows the yarn's photo colour
  if(v_mat < 3.5) col *= exposure * (1.0 + 0.2 * soft_look);
  // soft look: the warm grade of a studio toy photo (whites read cream, not blue-white)
  if(v_mat < 3.5) col *= mix(vec3(1.0), vec3(1.0, 0.965, 0.9), soft_look);
  // linear up to 0.8, then a soft shoulder: yarn colours come out as entered (see calibrate.py)
  vec3 hi = 0.8 + 0.2*(1.0 - exp(-(col-0.8)/0.2));
  col = mix(col, hi, step(0.8, col));
  frag = vec4(pow(clamp(col,0.0,1.0), vec3(1.0/2.2)), 1.0);
}
"""

STITCH_GLSL = """
// Deterministic hash for per-stitch hand-made variation & fine cotton fiber grain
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

// One single crochet seen from the right side, as in a studio photo of a real toy: two plump round yarn legs
// that meet at the stitch's base and open into a fat "V", each leg a 3-ply Z-twisted cotton strand (the plies'
// grooves cross the leg on a diagonal), the top loop tucked under the next round's legs. Neighbouring stitches
// overlap (the fabric is dense: no holes), so every pixel takes the highest strand of the 3x3 stitches around it.
// `detail` (0..1) fades plies and fibres out once a stitch is only a few pixels wide.
// Returns vec4(height 0..1, albedo variation, ply crown 0..1, cavity 0..1 (1 = deep between strands))
vec4 stitch_one(vec2 cell, vec2 q0, out float o_along, out float o_side, out float o_ply){
  float r1 = hash21(cell) - 0.5;
  float r2 = hash21(cell + vec2(19.7, 7.3)) - 0.5;
  float r3 = hash21(cell + vec2(3.1, 41.9)) - 0.5;
  vec2 qq = q0 - vec2(r1 * 0.06, r2 * 0.05);           // hand-made: every stitch sits a little off the grid
  float h = -1.0; o_along = 0.0; o_side = 0.0; o_ply = 0.5;
  for(int k = 0; k < 2; k++){
    float sg = (k == 0) ? -1.0 : 1.0;
    vec2 p0 = vec2(0.50 + sg * 0.04, leg_y0);
    vec2 p1 = vec2(0.50 + sg * leg_open + r3 * 0.04, leg_y1);
    vec2 d = p1 - p0;
    float L2 = dot(d, d);
    vec2 q = qq - p0;
    float s = clamp(dot(q, d) / L2, 0.0, 1.0);
    vec2 e = q - s * d;
    float R = leg_r * (1.0 + r3 * 0.10) * (0.78 + 0.22 * sin(3.14159265 * s));
    float x = length(e) / R;
    if(x >= 1.0) continue;
    // a round strand: half-circle cross-section, highest along its middle; the right leg lies over the left
    float prof = pow(1.0 - x * x, prof_k) * (0.82 + 0.18 * sin(3.14159265 * s)) * ((k == 1) ? 1.0 : 0.95) + 0.06 * (1.0 - s);
    if(prof > h){
      h = prof;
      float acr = dot(e, normalize(vec2(-d.y, d.x))) / R;
      o_along = s * sqrt(L2) + r1 * 3.0;
      o_side = acr;
      // Z-twist: three plies wind round the strand, their grooves cross it on a diagonal
      float ph = o_along * ply_n + acr * ply_tilt + sg * 0.33;
      float g = abs(fract(ph) - 0.5) * 2.0;
      o_ply = 1.0 - g * g;
    }
  }
  // the top loop: a low rounded bar along the top, mostly under the next round's legs
  float dy = (qq.y - 0.98) / 0.16;
  if(abs(dy) < 1.0 && qq.x > -0.05 && qq.x < 1.05){
    float bar = sqrt(1.0 - dy * dy) * 0.55;
    if(bar > h){ h = bar; o_along = qq.x * 0.9 + r2; o_side = dy;
      float g = abs(fract(qq.x * ply_n * 0.8 - dy * ply_tilt * 0.6) - 0.5) * 2.0; o_ply = 1.0 - g * g; }
  }
  return vec4(h, r1, r2, 0.0);
}

vec4 stitch_yarn(vec2 cell, vec2 fuv, float detail){
  float h = 0.0, along = 0.0, side = 0.0, ply = 0.5, rr = 0.0;
  for(int j = -1; j <= 1; j++){
    for(int i = -1; i <= 1; i++){
      vec2 c = cell + vec2(float(i), float(j));
      float a_, s_, p_;
      vec4 r = stitch_one(c, fuv - vec2(float(i), float(j)), a_, s_, p_);
      // a stitch of the next round lies over this round's top loops
      float hh = r.x - abs(float(j)) * row_drop - abs(float(i)) * 0.03;
      if(hh > h){ h = hh; along = a_; side = s_; ply = p_; rr = r.y; }
    }
  }
  h = clamp(h, 0.0, 1.0);
  float fib = vnoise(vec2(along * 70.0, side * 9.0 + rr * 13.0));
  float fh = h + detail * ((ply - 0.6) * ply_depth * smoothstep(0.1, 0.5, h) + (fib - 0.5) * 0.05);
  float cav = 1.0 - smoothstep(0.0, 0.55, h);
  float var_col = 1.0 + rr * 0.08 + detail * ((ply - 0.6) * 0.08 + (fib - 0.5) * 0.06);
  return vec4(clamp(fh, 0.0, 1.0), var_col, ply * smoothstep(0.3, 0.8, h), cav);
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
        # tuned side by side with the AI preview photos (chunky cotton sc, clear V columns, bright studio light)
        self.exposure = 0.66
        self.leg_r, self.ply_n, self.ply_tilt, self.leg_open, self.ply_depth = 0.35, 4.5, 0.9, 0.44, 0.14
        self.leg_y0, self.leg_y1, self.row_drop, self.relief_light = 0.18, 0.86, 0.30, 0.7
        self.cav_min = 0.6
        self.prof_k = 1.2
        self.stagger = 0.0
        self.shadow_k = 0.8              # contact shadow radius x the toy's radius (transparent previews)
        self.soft_look = float(_os.environ.get("AMIKIT_LOOK_SOFT", "1"))   # 0 = the classic look
        self.relief_k = 1.6              # per-pixel relief height x the mesh's relief amplitude (plump yarn)
        if self.soft_look > 0:
            # soft look: plump smooth strands (a photo's yarn reads as round bulbs, not as ply grain)
            self.ply_depth, self.leg_r, self.prof_k = 0.06, 0.38, 0.85
        # stitch_scale < 1 draws fewer, bigger stitches than the pattern has (the AI previews' chunky yarn look)
        self.stitch_scale = float(_os.environ.get("AMIKIT_STITCH_SCALE", "0.62" if self.soft_look > 0 else "1"))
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
    def render(self, az_deg=0.0, elev_deg=8.0, fov=26.0, bg=None, fit=1.0, target=None, radius=None,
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
        sfbo.use(); sfbo.clear(depth=1.0)
        self.dprog["mvp"].write(_gl(lmvp)); self.vao_d.render(moderngl.TRIANGLES)
        # main pass
        col_rb = ctx.renderbuffer((S, S)); dep_rb = ctx.depth_renderbuffer((S, S))
        fbo = ctx.framebuffer(color_attachments=[col_rb], depth_attachment=dep_rb)
        fbo.use()
        bg = bg or BACKGROUND
        bgc = np.array([int(bg[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
        fbo.clear(*bgc, 0.0 if transparent else 1.0)
        stex.use(0)
        p = self.prog
        p["mvp"].write(_gl(mvp)); p["light_mvp"].write(_gl(lmvp)); p["cam"].value = tuple(eye)
        p["key_dir"].value = tuple(key); p["fill_dir"].value = tuple(fill); p["rim_dir"].value = tuple(rim)
        p["shadow_map"].value = 0; p["shadow_texel"].value = 1.0 / res
        p["bg_col"].value = tuple(bgc); p["exposure"].value = float(self.exposure); p["floor_fade"].value = float(self.radius * 3.2)
        p["transparent"].value = 1.0 if transparent else 0.0
        p["relief_k"].value = float(self.relief_k)
        if "stitch_scale" in p:
            p["stitch_scale"].value = float(self.stitch_scale)
        if "soft_look" in p:
            p["soft_look"].value = float(self.soft_look)
        for k_ in ("leg_r", "ply_n", "ply_tilt", "leg_open", "ply_depth", "leg_y0", "leg_y1", "row_drop", "relief_light", "cav_min", "prof_k", "stagger"):
            if k_ in p:
                p[k_].value = float(getattr(self, k_))
        p["floor_c"].value = (float(self.center[0]), float(self.center[2])); p["shadow_r"].value = float(self.radius * getattr(self, "shadow_k", 1.5))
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
