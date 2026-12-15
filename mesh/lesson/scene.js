import * as T from 'three'
import { hands } from './hands.js'
import { yarnSolver } from './solver.js'
const p = (...a) => new T.Vector3(...a)
const cloth = '#f8f3ea',
  ink = '#16483f',
  rust = '#bc5939'
const kinds = {
  ring: [
    'Затягиваем кольцо',
    10,
    [
      [
        0,
        'Шесть сбн уже в кольце',
        'Удерживайте основание первого ряда левой рукой.',
      ],
      [
        0.36,
        'Тяните за короткий конец',
        'Рабочая нить остаётся на левом указательном пальце.',
      ],
      [
        0.76,
        'Сомкните середину',
        'Дотяните до закрытия отверстия. Поставьте маркер в первый сбн.',
      ],
    ],
  ],
  sc: [
    'Столбик без накида',
    18,
    [
      [
        0,
        'Под обе полупетли',
        'Введите головку спереди назад под обе дужки следующей петли.',
      ],
      [
        0.21,
        'Захват рабочей нити',
        'Поверните бородку к нити на левом указательном пальце.',
      ],
      [
        0.355,
        'Вытяните петлю',
        'Вернитесь через полотно. На стержне теперь две петли.',
      ],
      [
        0.56,
        'Ещё один захват',
        'Подведите крючок под рабочую нить и поверните головку.',
      ],
      [
        0.71,
        'Через две петли',
        'Протяните захваченную нить через обе петли на крючке.',
      ],
      [
        0.89,
        'Осталась одна петля',
        'Подтяните нить пальцем. Проверьте высоту столбика.',
      ],
    ],
  ],
  inc: [
    'Прибавка',
    14,
    [
      [0, 'Первый сбн уже связан', 'Введите крючок ещё раз в то же основание.'],
      [
        0.24,
        'Вытяните вторую петлю',
        'Захватите нить и вытяните её через то же отверстие.',
      ],
      [
        0.55,
        'Провяжите обе петли',
        'Захватите нить ещё раз. Проведите её через две петли.',
      ],
      [
        0.81,
        'Два столбика в одну петлю',
        'В новом ряду прибавилась одна петля. Сверьтесь с маркером.',
      ],
    ],
  ],
  dec: [
    'Невидимая убавка',
    16,
    [
      [0, 'Ближняя дужка', 'Подхватите переднюю полупетлю первого столбика.'],
      [
        0.17,
        'Следующая дужка',
        'Сразу подхватите переднюю полупетлю соседнего столбика.',
      ],
      [
        0.34,
        'Через две дужки',
        'Захватите нить. Протяните только через две передние полупетли.',
      ],
      [
        0.555,
        'На стержне две петли',
        'Ещё раз захватите нить и провяжите обе петли вместе.',
      ],
      [
        0.82,
        'Две петли стали одной',
        'Подтяните рабочую нить до высоты соседних столбиков.',
      ],
    ],
  ],
  chain: [
    'Воздушная петля',
    9,
    [
      [
        0,
        'Одна петля на крючке',
        'Левой рукой удерживайте цепочку чуть ниже крючка.',
      ],
      [
        0.23,
        'Захватите рабочую нить',
        'Поверните головку вниз и проведите нить через петлю.',
      ],
      [
        0.64,
        'Ещё одно звено',
        'Петлю на крючке не считайте. Оставьте цепочку свободной.',
      ],
    ],
  ],
}
function hook(scene) {
  const group = new T.Group()
  const metal = new T.MeshStandardMaterial({
    color: 0xd1d6d3,
    metalness: 0.3,
    roughness: 0.3,
  })
  const green = new T.MeshStandardMaterial({ color: 0x247a6e, roughness: 0.55 })
  const lathe = (shape, m) => {
    const g = new T.LatheGeometry(
      shape.map(([x, y]) => new T.Vector2(y, x)),
      32,
    )
    g.rotateZ(-Math.PI / 2)
    group.add(new T.Mesh(g, m))
  }
  lathe(
    [
      [0.11, 0],
      [0.17, 0.16],
      [0.45, 0.125],
      [1.08, 0.173],
      [3.7, 0.178],
      [4, 0.14],
      [4.05, 0],
    ],
    metal,
  )
  lathe(
    [
      [3.53, 0],
      [3.55, 0.22],
      [3.7, 0.34],
      [4, 0.42],
      [5.6, 0.41],
      [6.3, 0.37],
      [7.1, 0.37],
      [8.1, 0.47],
      [11, 0.49],
      [11.5, 0.42],
      [11.76, 0.27],
      [11.84, 0],
    ],
    green,
  )
  lathe(
    [
      [3.65, 0.335],
      [3.71, 0.37],
      [3.82, 0.39],
      [3.87, 0.37],
    ],
    new T.MeshStandardMaterial({
      color: 0xe8b063,
      roughness: 0.28,
      metalness: 0.5,
    }),
  )
  const path = new T.CatmullRomCurve3([
    p(0.51, -0.018, 0),
    p(0.21, 0, 0),
    p(0.1, 0.12, 0),
    p(0.14, 0.36, 0),
    p(0.265, 0.465, 0),
    p(0.435, 0.465, 0),
  ])
  group.add(new T.Mesh(new T.TubeGeometry(path, 32, 0.124, 14, false), metal))
  const lip = new T.Mesh(new T.SphereGeometry(0.124, 20, 16), metal)
  lip.position.copy(path.getPoint(1))
  group.add(lip)
  scene.add(group)
  return group
}
function threadTexture() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 128
  const ctx = canvas.getContext('2d'),
    im = ctx.createImageData(128, 128)
  for (let y = 0; y < 128; y++)
    for (let x = 0; x < 128; x++) {
      const a = ((y + 2 * x) / 128) * Math.PI * 2
      const b = Math.min(
        255,
        213 +
          28 * Math.sin(3 * a) +
          8 * Math.sin(13 * a) +
          6 * Math.cos(41 * a),
      )
      im.data.set([b, b, b, 255], (128 * y + x) * 4)
    }
  ctx.putImageData(im, 0, 0)
  const tex = new T.CanvasTexture(canvas)
  tex.wrapS = tex.wrapT = T.RepeatWrapping
  return tex
}
export function stage() {
  const gl = new T.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
  })
  gl.setSize(1280, 720)
  const scene = new T.Scene(),
    cam = new T.OrthographicCamera(-12, 12, 6.75, -6.75, 0.1, 80)
  scene.background = new T.Color(cloth)
  cam.position.set(0, 3.85, 32)
  cam.lookAt(0, 0, 0)
  scene.add(new T.HemisphereLight(0xfffbf6, 0xffebe5, 1.52))
  const light = (x, y, z, a) => {
    const l = new T.DirectionalLight(0xffffff, a)
    l.position.set(x, y, z)
    scene.add(l)
  }
  light(-6, 8, 5, 1.76)
  light(3, 3, -6, 1.04)
  light(5, -2, 5, 0.38)
  const rig = hands(scene),
    tool = hook(scene)
  const tex = threadTexture(),
    yarn = new T.MeshStandardMaterial({
      color: 0xf0ad51,
      map: tex,
      roughness: 0.9,
    })
  const thread = new T.Mesh(new T.BufferGeometry(), yarn)
  scene.add(thread)
  let yaw = 0,
    tilt = 0
  function orbit(a, b) {
    yaw = a
    tilt = b
  }
  let running, solver
  function animate(kind, t) {
    if (kind !== running) {
      running = kind
      solver = yarnSolver(kind, kinds[kind][1])
    }
    const { pose: a, points, reserve, length } = solver.sample(t)
    rig.update(a.grip, a.pinch, a.tension, a.axis)
    tool.visible = !!a.tip
    if (a.tip) {
      tool.position.copy(a.tip)
      tool.quaternion.setFromUnitVectors(p(1, 0, 0), a.axis)
      tool.rotateX(a.roll)
    }
    tex.repeat.set(length / 1.8, 1)
    const path = new T.CatmullRomCurve3(points, false, 'centripetal')
    // Material points already have fixed pitch.
    path.getPointAt = path.getPoint
    path.getTangentAt = path.getTangent
    thread.geometry.dispose()
    thread.geometry = new T.TubeGeometry(
      path,
      points.length - 1,
      0.126,
      9,
      false,
    )
    yarn.color.set(kind === 'chain' ? 0x53b397 : 0xf4b357)
    // Push into the hook during the two catches. Keep the tension
    // fingertip and the right-hand grip in frame as the camera moves.
    const ramp = (x) => {
      const s = Math.min(1, Math.max(0, x))
      return s * s * (3 - 2 * s)
    }
    const close = kind === 'ring' ? 0 : ramp(t / 0.19) * ramp((1 - t) / 0.14)
    cam.zoom = 1 + 0.47 * close
    cam.position.y = 3.85 + 0.59 * close
    cam.position.x = -0.17 * close
    const target = p(cam.position.x, cam.position.y - 3.85, 0)
    const elevation = Math.atan2(3.85, 32) + tilt
    cam.position
      .set(
        Math.sin(yaw) * Math.cos(elevation),
        Math.sin(elevation),
        Math.cos(yaw) * Math.cos(elevation),
      )
      .multiplyScalar(Math.hypot(3.85, 32))
      .add(target)
    cam.lookAt(target)
    cam.updateProjectionMatrix()
    gl.render(scene, cam)
    return reserve
  }
  return { gl, animate, orbit }
}

function label(ctx, text, x, y, font, color = ink, align = 'left') {
  ctx.fillStyle = color
  ctx.textAlign = align
  ctx.font = font
  ctx.fillText(text, x, y)
}
export function drawHands(ctx, world, kind, t) {
  const reserve = world.animate(kind, t)
  const [technique, , steps] = kinds[kind]
  const index = steps.filter((x) => x[0] <= t).length - 1
  const [, title, subtitle] = steps[index]
  ctx.drawImage(world.gl.domElement, 0, 0)
  ctx.fillStyle = cloth
  ctx.fillRect(0, 0, 1280, 85)
  label(ctx, technique, 55, 57, 'bold 35px Georgia')
  label(
    ctx,
    'ДЛЯ ПРАВОЙ РУКИ     /     ' + (index + 1) + ' ИЗ ' + steps.length,
    1227,
    54,
    'bold 19px Segoe UI',
    rust,
    'right',
  )
  ctx.fillStyle = '#16483f'
  ctx.fillRect(0, 581, 1280, 139)
  ctx.fillStyle = '#efb777'
  ctx.fillRect(0, 581, 1280 * t, 5)
  label(ctx, title, 55, 637, 'bold 33px Segoe UI', '#fff8e9')
  label(ctx, subtitle, 55, 686, '26px Segoe UI', '#fbecdb')
  return reserve
}
export { kinds, label }
