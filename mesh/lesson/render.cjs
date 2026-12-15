const fs = require('node:fs'),
  path = require('node:path')
const { chromium } = require('playwright'),
  { buildSync } = require('esbuild')
const { spawnSync } = require('node:child_process')

const file = (base, n) => path.join(base, n)
const build = (entry) =>
  buildSync({
    stdin: { contents: entry, resolveDir: __dirname },
    bundle: true,
    write: false,
    nodePaths: [
      path.resolve('node_modules'),
      path.resolve('../node_modules'),
      ...(process.env.NODE_PATH || '').split(path.delimiter),
    ],
  }).outputFiles[0].text
async function render() {
  const [, , mode, directory, cache] = process.argv
  const base = path.resolve(directory)
  const output = path.resolve(cache)
  fs.mkdirSync(output, { recursive: true })
  const b = await chromium.launch({
    headless: true,
    channel: process.env.YARNIFY_BROWSER || 'chrome',
    args: [
      '--enable-unsafe-swiftshader',
      '--disable-background-timer-throttling',
      '--ignore-gpu-blocklist',
    ],
  })
  try {
    const page = await b.newPage({ viewport: { width: 1280, height: 720 } })
    page.on('pageerror', (e) => console.error(e))
    page.on('console', (m) => {
      if (m.type() === 'error') console.error(m.text())
    })
    await page.setContent(
      '<!doctype html><body style="margin:0"><canvas id="c" width="1280" height="720"></canvas></body>',
    )
    if (mode === 'probe' || mode === 'motion') {
      await page.addScriptTag({
        content: build(`import {stage,drawHands,kinds} from './scene.js'
 const world=stage(),c=document.getElementById('c'),ctx=c.getContext('2d')
 window.mm=Object.entries(kinds).map(([kind,[name,duration]])=>({kind,name,duration}))
 window.frame=(kind,t)=>{const reserve=drawHands(ctx,world,kind,t);return {reserve,jpg:c.toDataURL('image/jpeg',0.944).split(',')[1]}}`),
      })
      const specs = await page.evaluate(() => window.mm)
      const list = []
      for (const s of specs) {
        const start = Date.now(),
          times =
            mode === 'probe'
              ? [0, 0.28, 0.51, 0.83, 0.99]
              : Array.from(
                  { length: Math.round(25 * s.duration) },
                  (_, i) => i / (25 * s.duration - 1),
                )
        for (let i = 0; i < times.length; i++) {
          // Give each completed draw a short pause to count the live loops.
          const u = times[i]
          const stop = s.kind === 'chain' ? 0.56 : 0.53
          const j =
            mode === 'probe' || s.kind === 'ring'
              ? u
              : u < stop - 0.022
              ? (u * stop) / (stop - 0.022)
              : u < stop + 0.022
              ? stop
              : stop + ((u - stop - 0.022) * (1 - stop)) / (1 - stop - 0.022)
          const frame = await page.evaluate(
            ([k, t]) => window.frame(k, t),
            [s.kind, j],
          )
          const name = s.kind + '-' + String(i).padStart(4, '0') + '.jpg'
          fs.writeFileSync(file(output, name), Buffer.from(frame.jpg, 'base64'))
          list.push({
            name,
            duration: 0.04,
            reserve: frame.reserve,
            kind: s.kind,
          })
          if (i % 50 === 0)
            console.log(s.kind, i, times.length, Date.now() - start)
        }
      }
      fs.writeFileSync(file(output, 'motion.json'), JSON.stringify(list))
    } else {
      await pages(page, base, output)
    }
  } finally {
    await b.close()
  }
}
render().catch((e) => {
  console.error(e)
  process.exitCode = 1
})

async function pages(page, base, output) {
  const read = (f) => fs.readFileSync(file(base, f))
  const spec = JSON.parse(read('plan.json'))
  const pattern = read('pattern.ru.md').toString('utf8')
  const lesson = JSON.parse(fs.readFileSync(file(output, 'motion.json')))
  const glb = read('formed.glb')
  await page.addScriptTag({
    content: build(`
  import * as T from 'three'
  import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js'
  import {cards} from './cards.js'
  const c=document.getElementById("c"), ctx=c.getContext("2d")
  let chapters,cam,gl,scene,root
  const text=(x,y,font,color,msg)=>{ctx.font=font;ctx.fillStyle=color;ctx.fillText(msg,x,y)}
  window.init=async(plan,pattern,bytes)=>{
    const data=Uint8Array.from(atob(bytes),c=>c.charCodeAt(0))
    const result=await new GLTFLoader().parseAsync(data.buffer,"")
    root=result.scene
    scene=new T.Scene()
    gl=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true})
    gl.setSize(640,720)
    cam=new T.OrthographicCamera(-.55,.55,.62,-.62,.01,20)
    scene.background=new T.Color('#f8f3ea')
    scene.add(new T.HemisphereLight(0xfffaf3,0xddd8de,1.65))
    for(const [x,y,z,a] of [[3,6,5,1.9],[-4,4,-3,1.35]]){const l=new T.DirectionalLight(0xffffff,a); l.position.set(x,y,z);scene.add(l)}
    const box=new T.Box3().setFromObject(root)
    const scale=1/box.getSize(new T.Vector3()).y
    root.scale.setScalar(scale);root.position.copy(box.getCenter(new T.Vector3())).multiplyScalar(-scale)
    scene.add(root)
    chapters=cards(plan,pattern)
    window.cover=(t,end)=>{
      ctx.fillStyle='#f8f3ea';ctx.fillRect(0,0,1280,720)
      const a=end?-.48*(1-t):.48*Math.sin(Math.PI*t*2)
      cam.position.set(3*Math.sin(a),.2,3*Math.cos(a));cam.lookAt(0,0,0);gl.render(scene,cam)
      ctx.drawImage(gl.domElement,625,0)
      const ink='#16483f',rust='#bc5939'
      text(70,115,'bold 20px Segoe UI',rust,end?'ПРОВЕРКА СБОРКИ':'АМИГУРУМИ     /     МАСТЕР-КЛАСС')
      const direct=!!plan.sections?.rays
      const h=plan.pieces.some(p=>p.name==='Scarf')
      text(66,235,'bold 72px Georgia',ink,direct?'Форма по модели':h?'Хомяк':'Малая панда')
      text(68,296,'42px Georgia',ink,direct?'круговые ряды':h?'в мятном шарфе':'в берете-клубнике')
      const lines=end&&direct?['Сверьте профиль с выкройкой.', 'Распределите наполнитель.', 'Спрячьте концы в полотне.']:end?['Сравните высоту глаз и опору лап.', 'Спрячьте концы нитей в полотне.',h?'Свободно завяжите шарф.':'Примерьте берет между ушками.', 'Одежду оставьте съёмной.']:['Плотность образца', '10 сбн × 10 рядов', (10*plan.gauge[0]).toFixed(1).replace(".",",")+' × '+(10*plan.gauge[1]).toFixed(2).replace(".",",")+' см', 'Приготовьте маркер, иглу и наполнитель.']
      lines.forEach((line,i)=>text(70,398+47*i,i===0?'bold 26px Segoe UI':'26px Segoe UI',ink,line))
      text(70,650,'22px Segoe UI',rust,end?'Сверьтесь с мерками на листе А4':'Приостанавливайте видео на нужном ряду')
      return c.toDataURL('image/jpeg',.94).split(',')[1]
    }
    window.card=(n)=>{ctx.save();ctx.fillStyle='#f8f3ea';ctx.fillRect(0,0,1280,720);chapters[n].draw(ctx);ctx.restore();return c.toDataURL('image/jpeg',.953).split(',')[1]}
    return chapters.map(ch=>ch.duration)
  }`),
  })
  const durations = await page.evaluate(
    ([plan, spec, bytes]) => window.init(plan, spec, bytes),
    [spec, pattern, glb.toString('base64')],
  )
  const records = []
  const unique = /^[a-zA-Z0-9_-]+$/.test(path.basename(base))
    ? path.basename(base)
    : 'lesson'
  const write = (name, jpg, duration) => {
    const n = unique + '-' + name + '.jpg'
    fs.writeFileSync(file(output, n), Buffer.from(jpg, 'base64'))
    records.push({ name: n, duration })
  }
  const renderCover = async (end) => {
    const count = end ? 16 : 32
    for (let i = 0; i < count; i++) {
      const jpg = await page.evaluate(
        ([t, end]) => window.cover(t, end),
        [i / (count - 1), end],
      )
      write((end ? 'finish' : 'start') + i, jpg, i === count - 1 ? 3.6 : 0.12)
    }
  }
  await renderCover(false)
  const hasStrip = spec.pieces.some((p) => p.kind === 'strip')
  records.push(...lesson.filter((l) => hasStrip || l.kind !== 'chain'))
  for (let i = 0; i < durations.length; i++) {
    const jpg = await page.evaluate((i) => window.card(i), i)
    write('page' + String(i).padStart(3, '0'), jpg, durations[i])
  }
  await renderCover(true)
  console.log(
    unique,
    durations.length,
    'cards',
    Math.round(records.reduce((n, r) => n + r.duration, 0)),
    'seconds',
  )
  fs.writeFileSync(
    file(output, unique + '.ffconcat'),
    'ffconcat version 1.0\n' +
      records
        .map(
          (r, i) =>
            'file ' +
            r.name +
            '\nduration ' +
            (i === records.length - 1 ? r.duration - 0.04 : r.duration) +
            '\n',
        )
        .join('') +
      'file ' +
      records.at(-1).name +
      '\n',
  )
  const meta = file(output, unique + '.ffmeta')
  const titles = {
    ring: 'Затягиваем кольцо',
    sc: 'Столбик без накида',
    inc: 'Прибавка',
    dec: 'Невидимая убавка',
    chain: 'Воздушная петля',
  }
  const parts = []
  let ms = 0
  for (const r of records) {
    const title =
      titles[r.kind] ||
      (r.name.includes('-start')
        ? 'Плотность вязания'
        : r.name.includes('-finish')
        ? 'Проверка сборки'
        : 'Ряды и сборка')
    if (parts.at(-1)?.title !== title) parts.push({ title, start: ms })
    ms += Math.round(1000 * r.duration)
    parts.at(-1).end = ms
  }
  fs.writeFileSync(
    meta,
    ';FFMETADATA1\n' +
      parts
        .map(
          ({ title, start, end }) =>
            '[CHAPTER]\nTIMEBASE=1/1000\nSTART=' +
            start +
            '\nEND=' +
            end +
            '\ntitle=' +
            title +
            '\n',
        )
        .join(''),
  )
  const proc = spawnSync(
    'ffmpeg',
    [
      '-nostdin',
      '-loglevel',
      'error',
      '-y',
      '-f',
      'concat',
      '-safe',
      '1',
      '-i',
      file(output, unique + '.ffconcat'),
      '-f',
      'ffmetadata',
      '-i',
      meta,
      '-map',
      '0:v',
      '-map_chapters',
      '1',
      '-vf',
      'fps=25,format=yuv420p',
      '-an',
      '-c:v',
      'libx264',
      '-threads',
      '4',
      '-preset',
      'veryfast',
      '-crf',
      '17',
      '-movflags',
      '+faststart',
      file(base, 'lesson.mp4'),
    ],
    { stdio: 'inherit', windowsHide: true },
  )
  if (proc.status !== 0) throw Error('ffmpeg did not encode the lesson')
}
