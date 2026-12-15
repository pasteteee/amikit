// Quasi-static, inextensible cord under prescribed hand and hook motion.
// No frame-rate based springs or autonomous motion. Each time step advances
// permanent material nodes in cm. A guide only specifies the routing of
// contacts (which loop sits on the shaft, which end feeds over the finger).
import { Vector3, CatmullRomCurve3 } from 'three'
import { work, material } from './motion.js'

const pitch = 0.088
const V = () => new Vector3()
function smooth(g) {
  const pts = g.filter((v, i) => !i || v.distanceToSquared(g[i - 1]) > 1e-9)
  return new CatmullRomCurve3(pts, false, 'centripetal').getPoints(
    (pts.length - 1) * 6,
  )
}
function changed(a, b) {
  return (
    !a ||
    a.roll !== b.roll ||
    !a.grip.equals(b.grip) ||
    !a.tension.equals(b.tension) ||
    !a.axis.equals(b.axis) ||
    !a.pinch.equals(b.pinch)
  )
}

// Distance projection between material nodes. Alternate the sweep direction
// to prevent a bias towards either hand, leaving the clamped end immobile.
function sweep(q, start, direction, delta) {
  for (
    let i = direction > 0 ? start + 1 : q.length - 1;
    i > start && i < q.length;
    i += direction
  ) {
    const a = q[i - 1],
      b = q[i]
    delta.subVectors(b, a)
    const dist = delta.length()
    if (dist < 1e-8) continue
    delta.multiplyScalar(1 - pitch / dist)
    if (i === start + 1) b.sub(delta)
    else {
      a.addScaledVector(delta, 0.5)
      b.addScaledVector(delta, -0.5)
    }
  }
}

// The shaft is a finite capsule with a taper towards the throat.
// A contact may slide along the axis. Friction acts in the tangent plane.
function shaft(node, pose, delta) {
  delta.subVectors(node, pose.tip)
  const proj = delta.dot(pose.axis)
  if (proj < -0.2 || proj > 3.9) return
  const axial = Math.min(3.56, Math.max(0.16, proj))
  delta.addScaledVector(pose.axis, -axial)
  const r = 0.245 + 0.058 * Math.min(1, Math.max(0, (axial - 0.35) / 0.72))
  const d = delta.lengthSq()
  if (d < r * r && d > 1e-12) node.addScaledVector(delta, r / Math.sqrt(d) - 1)
}

// Exclude nonadjacent sections of the working loop from each other.
// The lower limit is smaller than the visual thread diameter because
// strands flatten where the hook and fabric press them together.
function separate(q, delta) {
  const end = Math.min(q.length, 222)
  for (let i = 0; i < end; i += 2) {
    const a = q[i]
    for (let j = i + 6; j < end; j += 2) {
      const b = q[j]
      if (Math.abs(a.x - b.x) > 0.205) continue
      const d = a.distanceToSquared(b)
      if (d >= 0.205 ** 2 || d < 1e-12) continue
      delta.subVectors(a, b).multiplyScalar(0.37 * (0.205 / Math.sqrt(d) - 1))
      if (i) a.add(delta)
      b.sub(delta)
    }
  }
}

export function yarnSolver(kind, duration) {
  const initial = work(kind, 0)
  const isRing = kind === 'ring'
  // Do not even evaluate the finished fabric in the dynamics loop.
  const fabric = isRing ? [] : smooth(initial.g.slice(0, initial.fixed + 1))
  const length = fabric.reduce(
    (d, v, i) => d + (i ? v.distanceTo(fabric[i - 1]) : 0),
    0,
  )
  const n = Math.max(1, Math.round(length / pitch))
  const prefix = isRing ? [] : material(fabric, length, n).points.slice(0, -1)
  const steps = isRing ? 1350 : 550
  const liveLength = steps * pitch
  const total = length + liveLength
  let nodes,
    previous,
    reserve,
    state,
    tick = -1
  const hz = Math.round(duration * 50)
  const tmp = V(),
    dir = V(),
    old = V()
  function step(t) {
    const pose = work(kind, t, true)
    if (!changed(state, pose)) return
    const route = smooth(pose.g)
    const budget = material(route, liveLength, steps)
    reserve = budget.reserve
    const targets = budget.points
    const start = isRing
      ? Math.floor(pose.grip.distanceTo(pose.g[0]) / pitch)
      : 0
    if (!nodes) {
      nodes = targets.map((v) => v.clone())
      previous = targets.map((v) => v.clone())
    }
    for (let i = 0; i < nodes.length; i++) {
      const p = nodes[i],
        goal = targets[i]
      if (i <= start) {
        previous[i].copy(p)
        if (i === 0) p.copy(goal)
        else
          p.copy(nodes[i - 1]).addScaledVector(
            dir.subVectors(goal, nodes[i - 1]).normalize(),
            pitch,
          )
        continue
      }
      // Damped prediction, then compliant sliding guides. Strong contacts
      // at the index and shaft, lower stiffness on unsupported spans.
      tmp.subVectors(p, previous[i])
      previous[i].copy(p)
      const finger = goal.distanceToSquared(pose.tension) < 0.44
      const contact = pose.tip && goal.distanceToSquared(pose.tip) < 3.8
      const clamp = finger ? 0.88 : contact ? 0.55 : isRing ? 0.49 : 0.29
      p.addScaledVector(tmp, 0.32).lerp(goal, clamp)
    }
    const free = Math.max(start + 1, Math.ceil((liveLength - reserve) / pitch))
    for (let k = 0; k < 8; k++) {
      if (k < 4) {
        for (let i = start + 1; i < free; i++) {
          const p = nodes[i]
          // A two-neighbour bending restraint damps kinks without reducing
          // the arc length. Subsequent projections handle the edge lengths.
          dir.addVectors(nodes[i + 1], nodes[i - 1]).multiplyScalar(0.5)
          p.lerp(dir, 0.056)
          if (pose.tip && i < 230) shaft(p, pose, tmp)
        }
        if (!isRing && (k === 0 || k === 3)) separate(nodes, tmp)
      }
      sweep(nodes, start, k % 2 === 0 ? -1 : 1, tmp)
    }
    // Transport the constrained tangent field, reconstructing every edge
    // with its rest length. Unbounded residual material stays off-camera.
    for (let i = start + 1; i < nodes.length; i++) {
      const p = nodes[i],
        before = nodes[i - 1]
      dir.subVectors(p, before)
      if (dir.lengthSq() < 1e-12) dir.subVectors(targets[i], targets[i - 1])
      dir.normalize()
      // Pick the nearest point on the rest-length sphere consistent with
      // the distance the strand can slip in one substep. The old edge
      // guarantees a nonempty spherical cap by the triangle inequality.
      old.subVectors(previous[i], before)
      const distance = old.length()
      const travel = 0.088
      if (distance > 1e-8) {
        old.multiplyScalar(1 / distance)
        const cosine =
          (distance * distance + pitch * pitch - travel * travel) /
          (2 * pitch * distance)
        const radial = dir.dot(old)
        if (radial < cosine) {
          dir.addScaledVector(old, -radial)
          if (dir.lengthSq() < 1e-15) dir.set(-old.y, old.x, 0)
          if (dir.lengthSq() < 1e-15) dir.set(1, 0, 0)
          dir
            .normalize()
            .multiplyScalar(Math.sqrt(Math.max(0, 1 - cosine * cosine)))
          dir.addScaledVector(old, Math.min(1, cosine))
        }
      }
      p.copy(before).addScaledVector(dir, pitch)
    }
    state = pose
  }
  function sample(progress) {
    const next = Math.round(Math.min(1, Math.max(0, progress)) * hz)
    if (next < tick) {
      tick = -1
      nodes = null
      state = null
    }
    while (tick < next) step(++tick / hz)
    return {
      pose: state,
      points: prefix.concat(nodes),
      reserve,
      length: total,
      firstLive: prefix.length,
      pitch,
    }
  }
  return { sample }
}
