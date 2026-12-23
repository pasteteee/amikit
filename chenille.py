"""Chenille: rounded loop geometry plus short, unoriented nap in object space."""
import numpy as np


def loop_height(u, v, count, band):
    """One padded diagonal wrap and its returning leg per real stitch.

    Work in stitch coordinates. All phases are periodic around the seam and
    the displaced bands meet at the same height even at increases/decreases.
    """
    tau = 2 * np.pi
    t = u * (tau / count)
    irregular = np.sin(t * max(1, count // 3) + band * 5.41)
    tilt = np.sin(t * max(1, count // 5) + band * 8.31)
    x = u + 0.071 * irregular + (v - .5) * (.39 + .13 * tilt)
    y = v + .072 * np.sin(tau * (x + .08)) + .045 * tilt
    # Softly gathered core, with a compressed crease under the returning leg.
    dome = np.maximum(.0, .5 - .5 * np.cos(tau * x))
    lobe = np.maximum(.0, .5 - .5 * np.cos(tau * (x - .15 + .35 * y)))
    crown = np.maximum(.0, np.sin(np.pi * np.clip(y, 0., 1.)))
    body = (.89 * dome ** .58 + .11 * lobe ** 2) * crown ** .30
    env = np.sin(np.pi * np.clip(v, 0., 1.)) ** .35
    h = .26 + env * (-.09 + (.87 + .09 * irregular) * body)
    return np.clip(h, .17, 1.)


# Shared with the browser. Coordinates are in mm, fixed to the actual mesh.
# Noise bandwidth follows pixel footprint. Glancing rays see a softer surface.
PILE_GLSL = """
float pileHash(vec3 p) {
  p = fract(p * vec3(.1031,.1030,.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x+p.y)*p.z);
}
float pileNoise(vec3 p){
  vec3 i = floor(p), f = fract(p);
  f = f*f*(3.0-2.0*f);
  vec3 o = vec3(1.,0.,1.);
  return mix(mix(mix(pileHash(i),pileHash(i+o.xyy),f.x),
                 mix(pileHash(i+o.yxy),pileHash(i+o.xxy),f.x),f.y),
             mix(mix(pileHash(i+o.yyx),pileHash(i+o.xyx),f.x),
                 mix(pileHash(i+o.yxx),pileHash(i+o.xxx),f.x),f.y),f.z);
}
vec3 pileTexture(vec3 p){
  float px = max(length(dFdx(p)),length(dFdy(p)));
  float clump = pileNoise(p*1.55)-.5;
  vec3 bent = p + vec3(.15,-.13,.08)*clump;
  float tuft = (pileNoise(bent*4.7)-.5)*(1.-smoothstep(.18,.55,px));
  float fine = (pileNoise(bent*vec3(12.,6.5,13.))-.5)*(1.-smoothstep(.06,.23,px));
  // velvet, not speckles: the nap is told by its light, the yarn's own colour hardly varies
  return vec3(.12*clump+.055*tuft+.022*fine, 1.+.22*clump+.20*tuft+.16*fine, .5+tuft);
}
vec3 pileNormal(vec3 P, vec3 N, float h) {
  vec3 x=dFdx(P), y=dFdy(P), a=cross(y,N), b=cross(N,x);
  float den=dot(x,a);
  vec3 grad=sign(den)*(dFdx(h)*a+dFdy(h)*b);
  return normalize(max(abs(den),1.e-8)*N-grad);
}
"""
