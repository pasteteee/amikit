// One smooth field per hand. All measures are centimetres, locally relative
// to the object being gripped. The fourth component is the tissue radius.
import * as THREE from 'three'

const V = (...a) => new THREE.Vector3(...a)
const ramp = (a, b, x) => THREE.MathUtils.smoothstep(x, a, b)
const rightHand = [
  // Wrist, palm and thenar pad
  [
    [15, -9, -2.5, 2.8],
    [10, -6, -2.1, 2.52],
    [7.35, -3.46, -1.49, 2.34],
    [5, -2, -1.27, 2.46],
    [4, -1.3, -1, 1.8],
  ],
  [
    [5.7, -2.2, 0.2, 1.62],
    [4.3, -1.6, 0.83, 1.26],
    [3, -1.15, 1.07, 0.93],
  ],
  // Little finger through to index. The handle runs through the valley.
  [
    [7.3, -2.9, -1.5, 1],
    [5.95, -4.36, -1.52, 0.72],
    [4.36, -4.74, -1.44, 0.57],
    [3.8, -4.25, -1.2, 0.54],
    [3.82, -3.4, -1.3, 0.53],
  ],
  [
    [6.4, -2.14, -1.5, 1],
    [4.37, -3.34, -1.14, 0.78],
    [2.88, -3.69, -0.8, 0.68],
    [2.2, -3.15, -0.73, 0.64],
    [2.21, -2.42, -0.88, 0.6],
  ],
  [
    [5, -1.52, -1.62, 1.25],
    [3.1, -2.19, -1.25, 0.87],
    [1.37, -2.5, -0.66, 0.77],
    [0.44, -1.84, -0.51, 0.69],
    [0.34, -0.95, -0.57, 0.64],
  ],
  [
    [5.2, -0.8, -1.68, 1.3],
    [4, 0.64, -1.2, 1.04],
    [2.18, 1.41, -0.93, 0.84],
    [0.87, 1.49, -0.79, 0.79],
    [-0.2, 0.96, -0.73, 0.69],
    [-0.74, 0.28, -0.91, 0.63],
  ],
  [
    [3.81, -1.33, 1.1, 1.08],
    [2.13, -0.94, 1.18, 0.85],
    [1.31, -0.55, 1.11, 0.8],
    [0.43, -0.2, 1.1, 0.795],
    [-0.24, -0.05, 1.09, 0.71],
  ],
]
const leftHand = [
  [
    [-15, -7, -3, 2.94],
    [-10, -4.6, -2.43, 2.44],
    [-7.7, -2.65, -1.8, 2.5],
    [-5.92, -1.08, -1.65, 2.27],
    [-5.35, -0.15, -1.6, 1.55],
  ],
  [
    [-7.46, -1.9, -0.25, 1.58],
    [-5.6, -1.47, 0.35, 1.49],
    [-4.12, -1.41, 0.69, 1.09],
  ],
  [
    [-7, -2.17, -1.3, 0.91],
    [-5.14, -3.64, -1.25, 0.78],
    [-3.5, -4.09, -1.02, 0.62],
    [-2.66, -3.73, -0.82, 0.54],
    [-2.56, -3.14, -0.83, 0.53],
  ],
  [
    [-6.4, -1.27, -1.38, 1],
    [-4.52, -2.55, -1.61, 0.86],
    [-2.61, -2.9, -1.47, 0.68],
    [-1.56, -2.44, -1.31, 0.64],
    [-1.35, -1.7, -1.14, 0.62],
  ],
  [
    [-5.6, -0.62, -1.2, 1.18],
    [-3.95, -0.07, -1.18, 0.85],
    [-2.16, 0.19, -1.04, 0.76],
    [-1.1, 0.25, -0.93, 0.715],
    [-0.21, 0.02, -0.8, 0.7],
  ],
  [
    [-4.25, -1.41, 0.69, 1.12],
    [-3.12, -1.18, 0.91, 0.94],
    [-2.09, -0.83, 0.96, 0.83],
    [-1.02, -0.38, 0.91, 0.835],
    [-0.28, -0.07, 0.86, 0.73],
  ],
  // Distal index. A strand sits on the top of the fingertip.
  [
    [-5.99, 0.03, -1.6, 1.1],
    [-5.1, 1.27, -1.11, 0.95],
    [-3.69, 2.38, -0.48, 0.815],
    [-2.37, 2.97, -0.26, 0.712],
    [-1.06, 3.23, 0.16, 0.649],
  ],
]

// Isosurface with one dual vertex per intersected cell. Smooth unions along
// a digit and softer unions at its root keep the silhouette continuous.
function surface(paths) {
  const h = 0.185,
    start = [paths === leftHand ? -19 : -3, -13, -7],
    dims = [120, 99, 64]
  const [nx, ny, nz] = dims,
    stride = [1, nx, nx * ny],
    size = nx * ny * nz
  const field = new Float32Array(size).fill(3)
  const finger = new Float32Array(size).fill(3)
  const indexWeights = new Float32Array(size)
  for (let pi = 0; pi < paths.length; pi++) {
    const path = paths[pi],
      last = pi === paths.length - 1
    const min = [nx, ny, nz],
      max = [0, 0, 0]
    const curve = new THREE.CatmullRomCurve3(path.map((p) => V(...p)))
    let prev = curve.getPoint(0),
      radius = path[0][3]
    for (let t = 1; t <= (path.length - 1) * 3; t++) {
      const q = curve.getPoint(t / ((path.length - 1) * 3))
      const k = Math.ceil(t / 3)
      const r = THREE.MathUtils.lerp(path[k - 1][3], path[k][3], t / 3 - k + 1)
      const a = prev.toArray(),
        b = q.toArray(),
        lo = [],
        hi = []
      for (let j = 0; j < 3; j++) {
        const pad = Math.max(r, radius) + 0.55
        lo[j] = Math.max(
          0,
          Math.floor((Math.min(a[j], b[j]) - pad - start[j]) / h),
        )
        hi[j] = Math.min(
          dims[j] - 1,
          Math.ceil((Math.max(a[j], b[j]) + pad - start[j]) / h),
        )
        min[j] = Math.min(lo[j], min[j])
        max[j] = Math.max(hi[j], max[j])
      }
      const d = q.clone().sub(prev),
        l = d.lengthSq() || 1
      for (let z = lo[2]; z <= hi[2]; z++)
        for (let y = lo[1]; y <= hi[1]; y++)
          for (let x = lo[0]; x <= hi[0]; x++) {
            const id = x + nx * (y + ny * z)
            const X = start[0] + x * h - prev.x,
              Y = start[1] + y * h - prev.y,
              Z = start[2] + z * h - prev.z
            const u = Math.max(
              0,
              Math.min(1, (X * d.x + Y * d.y + Z * d.z) / l),
            )
            const dist =
              Math.sqrt(
                (X - u * d.x) ** 2 + (Y - u * d.y) ** 2 + (Z - u * d.z) ** 2,
              ) -
              radius -
              u * (r - radius)
            if (dist < finger[id]) finger[id] = dist
          }
      prev = q
      radius = r
    }
    for (let z = min[2]; z <= max[2]; z++)
      for (let y = min[1]; y <= max[1]; y++)
        for (let x = min[0]; x <= max[0]; x++) {
          const id = x + nx * (y + ny * z),
            s = finger[id],
            f = field[id]
          const soft =
            pi === 1
              ? 0.76
              : 0.165 + 0.44 * ramp(2.4, 5.3, Math.abs(start[0] + x * h))
          if (last) indexWeights[id] = ramp(-0.5, 0.5, f - s)
          field[id] =
            Math.min(f, s) -
            Math.max(0, soft - Math.abs(f - s)) ** 2 / (4 * soft)
          finger[id] = 3
        }
  }
  const vertices = [],
    faces = [],
    weights = [],
    colors = [],
    normals = []
  const ids = new Int32Array(size).fill(-1)
  const corners = [
    0,
    1,
    nx,
    nx + 1,
    nx * ny,
    nx * ny + 1,
    nx * ny + nx,
    nx * ny + nx + 1,
  ]
  const c = new THREE.Color(),
    base = new THREE.Color('#dc9978'),
    blush = new THREE.Color('#e48c79')
  for (let z = 1; z < nz - 1; z++)
    for (let y = 1; y < ny - 1; y++)
      for (let x = 1; x < nx - 1; x++) {
        const i = x + y * nx + z * nx * ny,
          inside = field[i] < 0
        let m = 1
        while (m < 8 && field[i + corners[m]] < 0 === inside) m++
        if (m === 8) continue
        let X = 0,
          Y = 0,
          Z = 0,
          n = 0
        for (let j = 0; j < 8; j++)
          for (let axis = 0; axis < 3; axis++) {
            if (j & (1 << axis)) continue
            const k = i + corners[j],
              a = field[k],
              b = field[k + stride[axis]]
            if (a < 0 === b < 0) continue
            const t = a / (a - b)
            X += (j & 1) + (axis === 0 ? t : 0)
            Y += ((j >> 1) & 1) + (axis === 1 ? t : 0)
            Z += ((j >> 2) & 1) + (axis === 2 ? t : 0)
            n++
          }
        const xx = start[0] + h * (x + X / n),
          yy = start[1] + h * (y + Y / n),
          zz = start[2] + h * (z + Z / n)
        const vi = (ids[i] = vertices.length / 3)
        vertices.push(xx, yy, zz)
        weights.push(indexWeights[i] * ramp(-5.7, -1.9, xx))
        // Interpolate gradients at the actual crossing to avoid voxel faceting.
        const norm = V()
        for (let j = 0; j < 8; j++) {
          const k = i + corners[j]
          const blend =
            (j & 1 ? X / n : 1 - X / n) *
            (j & 2 ? Y / n : 1 - Y / n) *
            (j & 4 ? Z / n : 1 - Z / n)
          norm.x += blend * (field[k + 1] - field[k - 1])
          norm.y += blend * (field[k + nx] - field[k - nx])
          norm.z += blend * (field[k + nx * ny] - field[k - nx * ny])
        }
        normals.push(...norm.normalize().toArray())
        let ao = 0
        for (let u = -1; u <= 1; u++)
          for (let v = -1; v <= 1; v++)
            for (let w = -1; w <= 1; w++) {
              const j = i + 6 * (u + v * nx + w * nx * ny)
              if (field[j] < 0) ao++
            }
        c.copy(base)
          .lerp(blush, 0.58 * (1 - ramp(0.4, 3, Math.abs(xx))))
          .multiplyScalar(1 - 0.025 * Math.max(0, ao - 15))
        colors.push(c.r, c.g, c.b)
        for (let j = 0; j < 3; j++) {
          if (field[i + stride[j]] < 0 === inside) continue
          const da = stride[(j + 1) % 3],
            db = stride[(j + 2) % 3]
          const a = ids[i - da],
            b = ids[i - da - db],
            d = ids[i - db]
          if (a < 0 || b < 0 || d < 0) continue
          if (inside) faces.push(vi, a, b, vi, b, d)
          else faces.push(vi, d, b, vi, b, a)
        }
      }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3))
  g.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  g.setIndex(faces)
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3))
  return { g, weights }
}

function nail(parent, left) {
  const step = 24,
    segments = 32,
    p = [],
    f = [],
    col = []
  const sign = left ? 1 : -1
  const anchor = left ? V(-0.67, -0.23, 0.89) : V(0.15, -0.15, 1.09)
  const dir = V(sign, 0.36, 0).normalize(),
    ortho = V(-dir.y, dir.x, 0)
  const pink = new THREE.Color('#cc7173'),
    pearl = new THREE.Color('#f3b8a9')
  for (let i = 0; i <= step; i++)
    for (let j = 0; j <= segments; j++) {
      const t = i / step,
        side = (j / segments - 0.5) * 2
      const corner = 1 - Math.sqrt(Math.max(0, 1 - side ** 2))
      const x = (t - 0.48) * 1.23 + (0.39 - 0.68 * t) * corner
      const y = 0.485 * side * (0.93 + 0.07 * Math.sin(t * Math.PI))
      const z =
        0.908 -
        0.182 * side ** 2 -
        0.104 * t -
        0.086 * (1 - t) ** 5 -
        0.048 * side ** 12 -
        0.078 * t ** 10
      const a = anchor.clone().addScaledVector(dir, x).addScaledVector(ortho, y)
      p.push(a.x, a.y, a.z + z)
      const c = pink
        .clone()
        .lerp(pearl, 0.27 + 0.5 * ramp(0.87, 0.96, t))
        .multiplyScalar(1 - 0.22 * side ** 4)
      col.push(c.r, c.g, c.b)
      if (i < step && j < segments) {
        const k = i * (segments + 1) + j,
          next = k + segments + 1
        f.push(k, next, k + 1, next, next + 1, k + 1)
      }
    }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3))
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
  g.setIndex(f)
  g.computeVertexNormals()
  parent.add(
    new THREE.Mesh(
      g,
      new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.185,
        side: THREE.DoubleSide,
      }),
    ),
  )
}

export function hands(scene) {
  const skin = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.65,
  })
  const left = surface(leftHand),
    right = surface(rightHand)
  const L = new THREE.Mesh(left.g, skin),
    R = new THREE.Mesh(right.g, skin)
  L.name = 'Left grip'
  R.name = 'Hook hand'
  L.castShadow = R.castShadow = L.receiveShadow = R.receiveShadow = true
  scene.add(L, R)
  nail(L, true)
  nail(R, false)
  const pos = left.g.attributes.position
  const restNormals = left.g.attributes.normal.array.slice(),
    indexAxis = V(4.15, 2.1, 1.12).normalize()
  const original = pos.array.slice()
  const movable = left.weights.flatMap((w, i) => (w > 0.001 ? [i] : []))
  const initial = V(-1, 4, 0.2),
    axisX = V(1, 0, 0)
  let prior = V()
  return {
    update(hookGrip, pinch, tension, axis) {
      R.position.copy(hookGrip)
      L.position.copy(pinch)
      R.quaternion.setFromUnitVectors(axisX, axis.clone().normalize())
      const delta = tension.clone().sub(pinch).sub(initial)
      if (prior.distanceToSquared(delta) < 1e-10) return
      for (const i of movable) {
        const w = left.weights[i],
          k = i * 3
        pos.setXYZ(
          i,
          original[k] + w * delta.x,
          original[k + 1] + w * delta.y,
          original[k + 2] + w * delta.z,
        )
      }
      pos.needsUpdate = true
      // Posing changes the direction of the long axis of the second phalanx.
      // Rotate only its normals; stationary parts require no per-frame work.
      const q = new THREE.Quaternion().setFromUnitVectors(
        indexAxis,
        indexAxis.clone().multiplyScalar(5).add(delta).normalize(),
      )
      const normal = left.g.attributes.normal,
        point = V()
      for (const i of movable) {
        const k = i * 3
        point.fromArray(restNormals, k).applyQuaternion(q)
        normal.setXYZ(i, point.x, point.y, point.z)
      }
      normal.needsUpdate = true
      prior.copy(delta)
    },
  }
}
