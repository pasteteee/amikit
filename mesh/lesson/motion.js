// All distances in centimetres. No integration clock or gravity. Every
// contact is a function of the actuators, so a paused hand cannot cause drift.
import { Vector3 } from 'three'
const p = (...a) => new Vector3(...a)
const blend = (a, b, t) => a.clone().lerp(b, t)
const ramp = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}
function path(keys, t) {
  for (let i = 1; i < keys.length; i++) {
    const [b, ...end] = keys[i],
      [a, ...start] = keys[i - 1]
    if (t <= b) return blend(p(...start), p(...end), ramp(a, b, t))
  }
  return p(...keys.at(-1).slice(1))
}

// Length constraint in material coordinates. The clutch at the left index
// releases or retrieves the excess beyond the frame. Samples stay at the
// same arc distance from the tied end. The number of nodes never changes.
export function material(guide, length, segments) {
  const sum = [0]
  for (let i = 1; i < guide.length; i++)
    sum.push(sum[i - 1] + guide[i - 1].distanceTo(guide[i]))
  const extra = length - sum.at(-1)
  if (extra < 0) throw Error('Ran out of yarn')
  const end = guide
    .at(-1)
    .clone()
    .addScaledVector(guide.at(-1).clone().sub(guide.at(-2)).normalize(), extra)
  guide = [...guide, end]
  sum.push(length)
  let j = 1
  const points = []
  for (let i = 0; i <= segments; i++) {
    const d = (length * i) / segments
    while (j < sum.length - 1 && sum[j] < d) j++
    points.push(
      blend(
        guide[j - 1],
        guide[j],
        (d - sum[j - 1]) / Math.max(1e-9, sum[j] - sum[j - 1]),
      ),
    )
  }
  return { points, reserve: extra }
}

export function cinch(t) {
  // Six stitches have been worked around a running ring. The pinch stops
  // its left edge. The moving tail removes exactly 2*pi*dr of slack.
  const pull = 6.18 * ramp(0.14, 0.83, t)
  const r = 1.34 - pull / (2 * Math.PI),
    x = -1.48 + r
  const at = (a, q, z) => p(x + q * Math.cos(a), -0.25 + q * Math.sin(a), z)
  const pinch = p(-2.36, -0.29, 0),
    tension = p(-4.25, 2.88, 0.12)
  const grip = p(1.8 + pull * (1 - 1 / Math.PI), -0.75, 0.73)
  const g = [
    grip.clone().add(p(3.8, -0.47, -0.13)),
    grip,
    p(x + r + 0.14, -0.62, 0.42),
  ]
  for (let i = 0; i <= 72; i++) g.push(at((i * Math.PI) / 36, r, -0.02))
  for (let j = 0; j < 6; j++) {
    const a = (j * Math.PI) / 3,
      b = ((j + 1) * Math.PI) / 3
    g.push(
      at(a, r + 0.22, 0.19),
      at(a + 0.14, r + 0.86, 0.32),
      at(a + 0.48, r + 0.96, 0.13),
      at(a + 0.44, r + 0.15, -0.33),
      at(a + 0.4, r - 0.19, -0.21),
      at(a + 0.45, r - 0.2, 0.18),
      at(a + 0.69, r + 0.53, 0.37),
      at(b, r + 0.99, 0.26),
      at(b, r + 1.09, -0.14),
      at(b - 0.66, r + 1.17, -0.25),
      at(b - 0.72, r + 1.2, 0.08),
      at(b - 0.26, r + 1.31, 0.31),
      at(b + 0.05, r + 1.22, 0.1),
      at(b, r + 0.35, -0.27),
    )
  }
  g.push(
    at(0.1, r + 0.36, 0.5),
    at(0.6, r + 1.47, 0.65),
    p(-1.55, 2.7, 0.73),
    tension,
    p(-5.1, 2.4, -0.6),
    p(-13, -2, -1),
  )
  return {
    g,
    grip,
    pinch,
    tension,
    axis: p(1, 0.05, 0).normalize(),
    tip: null,
    roll: 0,
  }
}

export function work(kind, progress, liveOnly = false) {
  if (kind === 'ring') return cinch(progress)
  const chain = kind === 'chain',
    decrease = kind === 'dec',
    increase = kind === 'inc'
  const t = progress
  const enter = chain ? ramp(0.2, 0.32, t) : ramp(0.055, 0.23, t),
    capture = ramp(0.23, 0.32, t),
    draw = ramp(0.33, 0.51, t)
  const second = chain ? 0 : ramp(0.56, 0.68, t),
    pass = chain ? 0 : ramp(0.69, 0.87, t),
    tight = chain ? ramp(0.54, 0.72, t) : ramp(0.87, 0.98, t)
  const pinch = p(-3, -1.32, 0.05)
  const tension = p(
    -4.4 + 0.24 * draw - 0.76 * tight,
    3.05 + 0.18 * capture + 0.24 * second,
    0.23 - 0.62 * enter + 0.4 * draw,
  )
  const tip = chain
    ? path(
        [
          [0, -0.65, 0.5, 0.4],
          [0.2, -0.65, 0.5, 0.4],
          [0.32, -1.3, 0.48, -0.15],
          [0.5, -0.28, 1.35, 0.57],
          [0.56, -0.28, 1.35, 0.57],
          [1, -0.28, 1.35, 0.57],
        ],
        t,
      )
    : path(
        [
          [0, -0.48, 1.05, 1],
          [0.055, -0.48, 1.05, 1],
          [0.17, -1.1, -0.64, decrease ? 0.05 : -0.45],
          [0.23, decrease ? -2.12 : -1.44, -0.56, decrease ? -0.14 : -0.83],
          [0.32, decrease ? -2.12 : -1.48, -0.26, -0.87],
          [0.42, -0.76, -0.39, 0.72],
          [0.51, -0.78, 0.91, 0.98],
          [0.56, -0.78, 0.91, 0.98],
          [0.68, -1.13, 1.15, 0.25],
          [0.77, -0.12, 1.24, 0.66],
          [0.87, 1.08, 1.28, 0.95],
          [0.98, 0.35, 1.25, 0.8],
          [1, 0.35, 1.25, 0.8],
        ],
        t,
      )
  const axis = p(
    1,
    0.13 + 0.235 * enter - 0.26 * draw,
    0.07 + 0.32 * enter - 0.35 * draw,
  ).normalize()
  const normal = p(-axis.y, axis.x, 0).normalize(),
    z = axis.clone().cross(normal)
  const local = (x, y = 0, d = 0) =>
    tip
      .clone()
      .addScaledVector(axis, x)
      .addScaledVector(normal, y)
      .addScaledVector(z, d)
  const grip = local(6.25)
  const roll = 0.16 - 1.12 * capture + 1.02 * draw - 0.97 * second + 1.1 * pass
  const g = []
  const anchor = p(0.64, -0.22, 0.27)
  if (liveOnly) {
    g.push(anchor)
  } else if (!chain) {
    // Previously worked fabric. Consecutive rows share their edge, without
    // constructing separate meshes for new loops.
    g.push(p(-8, -7.8, -1.1), p(-5, -5.2, 0.34))
    for (let row = 0; row < 4; row++) {
      const sign = row % 2 === 0 ? -1 : 1
      for (let j = 0; j < 9; j++) {
        const y = -4.49 + row * 1.11,
          x = sign * (j - 4) * 1.13
        const push = (a, b, c) => g.push(p(x + sign * a, y + b, c))
        push(-0.54, 0.15, -0.12)
        push(-0.41, 0.72, 0.24)
        push(-0.04, 0.18, 0.4)
        push(0.1, -0.1, 0.18)
        push(-0.2, -0.2, -0.23)
        push(-0.19, 0.59, -0.36)
        push(0.35, 0.79, -0.31)
        push(0.45, 0.56, 0.01)
        push(0.09, 0.23, 0.37)
        push(-0.06, 0.13, 0.25)
        push(0.19, 0.94, 0.14)
        push(-0.48, 1.05, 0.27)
        push(-0.5, 1.14, -0.06)
        push(0.36, 1.1, -0.27)
        push(0.59, 0.98, 0.04)
      }
    }
    for (let i = 4; i >= 1; i--) {
      const x = i * 1.13
      g.push(
        p(x + 0.48, 0.05, -0.21),
        p(x, -0.53, 0.29),
        p(x - 0.24, -0.14, 0.35),
        p(x - 0.42, 0.48, -0.22),
        p(x + 0.26, 0.56, -0.35),
        p(x + 0.37, 0.63, 0.12),
        p(x - 0.47, 0.66, 0.21),
      )
    }
    if (increase)
      g.push(
        p(0.31, 0.68, 0.38),
        p(-0.71, -0.31, -0.29),
        p(-0.59, -0.61, 0.26),
        p(0.38, 0.34, 0.46),
        p(0.54, 0.75, 0.21),
      )
    g.push(anchor)
  } else {
    g.push(p(-12, -3.5, 0), p(-6, -2, 0))
    for (let i = 0; i < 5; i++) {
      const x = -4.65 + i * 0.97,
        y = -1.7 + i * 0.28
      g.push(
        p(x, y, 0.24),
        p(x + 0.56, y + 0.41, 0.26),
        p(x + 1.15, y + 0.16, -0.02),
        p(x + 0.98, y - 0.19, -0.24),
        p(x + 0.22, y - 0.12, -0.26),
        p(x + 0.41, y + 0.19, 0.07),
        p(x + 1, y + 0.28, 0.25),
      )
    }
    g.push(anchor)
  }
  const fixed = g.length - 1
  const close = chain ? draw : pass
  const settle = chain ? p(0.58, -0.09, 0.31) : p(0.43, 0.32, 0.31)
  const loop = (s, r, collapse, place) => {
    const pts = []
    for (let i = 0; i <= 10; i++) {
      const a = -1.07 + i * 0.535
      const d = r * Math.cos(a),
        h = r * Math.sin(a)
      const onHook = local(s, h, d)
      const seated = place
        .clone()
        .add(p(0.31 * Math.cos(a), 0.21 * Math.sin(a), 0.19 * Math.cos(a)))
      pts.push(blend(onHook, seated, collapse))
    }
    return pts
  }
  const old = loop(
    1.34 + 0.54 * enter - 0.47 * draw - 1.05 * close,
    0.35 - 0.03 * tight,
    ramp(0.09, 0.99, close),
    settle,
  )
  g.push(...old)
  const seat = p(decrease ? -1.13 : -0.62, -0.33, -0.33)
  // Throat rotates with the handle. The working strand is swept towards
  // the inner face of the lip while the hook enters the fabric.
  const catchAt = local(0.475, 0.315 * Math.cos(roll), 0.315 * Math.sin(roll))
  const over = loop(
    0.48 + 0.34 * draw - 0.47 * pass,
    0.365 - (chain ? 0.055 * tight : 0),
    chain ? 0 : ramp(0.01, 0.83, pass),
    p(-0.1, 0.32, 0.15),
  )
  // Only a caught strand travels with the hook. Feed between the existing
  // loop and the finger stays straight up to the point of contact.
  const feedAt = (from) => {
    const line = tension.clone().sub(from)
    const u = catchAt.clone().sub(from).dot(line) / line.lengthSq()
    return blend(from, tension, Math.max(0.04, Math.min(0.86, u)))
  }
  const firstPoint = feedAt(old.at(-1))
  const bight = over.map((q, i) =>
    blend(firstPoint, blend(catchAt, q, draw), capture),
  )
  if (!chain) {
    g.push(blend(old.at(-1), seat, capture))
    g.push(blend(bight[0], p(seat.x, -0.52, 0.31), draw))
  }
  g.push(...bight)
  if (!chain) {
    const leg = blend(bight.at(-1), p(seat.x - 0.15, -0.55, 0.15), draw)
    g.push(leg, blend(leg, p(seat.x - 0.14, -0.52, -0.32), draw))
    const contact = feedAt(g.at(-1))
    const newLoop = loop(0.47 + 0.24 * pass, 0.365 - 0.055 * tight, 0, settle)
    for (const q of newLoop)
      g.push(blend(contact, blend(catchAt, q, pass), second))
  }
  g.push(
    tension.clone().add(p(0.4, -0.085, 0.12)),
    tension,
    tension.clone().add(p(-0.48, 0.02, -0.36)),
    p(-5.87, 1.12, -1),
    p(-13, -3, -1.2),
  )
  return { g, fixed, tip, axis, roll, grip, pinch, tension }
}
