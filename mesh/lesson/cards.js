// Turn the same written instructions used by the maker into timed pause
// cards. No alternate rounds or seam positions are authored for the film.
const bg = '#f8f3ea',
  green = '#16483f',
  ink = '#263e37',
  rust = '#ad492f',
  rule = '#dcd4c4'
const fonts = (size, weight = 400, family = 'Segoe UI') =>
  weight + ' ' + size + 'px "' + family + '", sans-serif'

export function cards(plan, pattern) {
  const m = document.createElement('canvas').getContext('2d')
  const swatches = new Map(
    Object.entries(plan.color_names).map(([k, name]) => [
      name,
      plan.palette[k],
    ]),
  )
  const pieces = new Map(plan.pieces.map((p) => [p.ru, p]))
  const pages = []
  let section = '',
    heading = '',
    piece,
    items = [],
    height = 0,
    stitches = 0,
    reading = 0
  const span = 1152,
    maxHeight = 480
  function finish() {
    if (items.length) {
      const number = pages.length + 1
      const data = { items, section, heading, number, height }
      const duration = Math.min(12, Math.max(5, Math.round(2 + reading / 29)))
      pages.push({
        duration,
        draw(ctx) {
          draw(ctx, data, plan.title, pages.length)
        },
      })
    }
    items = []
    height = 0
    reading = 0
  }
  function add(item) {
    if (height + item.h > maxHeight) finish()
    if (item.h > maxHeight) throw new Error('Card block overflow in ' + heading)
    height += item.h
    items.push(item)
    reading += item.cost
  }
  // Preserve each stitch, colour and count as a unit across line breaks.
  function wrap(text, w, font) {
    m.font = font
    const words = text
      .replace(/(\d+) (пр|уб|сбн|вп|см|мм)/g, '$1\u00a0$2')
      .replace(/([рп]\.) (\d+)/g, '$1\u00a0$2')
      .replace(/× (\d+)/g, '×\u00a0$1')
      .split(/ +/)
      .filter(Boolean)
    const lines = []
    let current = [],
      used = 0
    for (const word of words) {
      const color = word.startsWith('[') && swatches.get(word.slice(1, -1))
      const advance = m.measureText(word).width + (color ? 26 : 0)
      if (current.length && used + advance > w) {
        lines.push(current)
        current = []
        used = 0
      }
      current.push({ word, color, x: used })
      used += advance + m.measureText(' ').width
    }
    if (current.length) lines.push(current)
    return lines
  }
  function paragraph(raw, emphasis = false) {
    const text = raw.replace(/^[-] /, '').replaceAll('**', '')
    const font = fonts(27, emphasis ? 600 : 400)
    const lines = wrap(text, span - 42, font)
    while (lines.length) {
      const batch = lines.splice(0, 11)
      add({
        type: 'note',
        lines: batch,
        font,
        emphasis,
        h: batch.length * 37 + 17,
        cost: batch.reduce(
          (n, l) => n + l.reduce((s, t) => s + t.word.length + 1, 0),
          0,
        ),
      })
    }
  }
  function row(match) {
    const [, num, col, instructions] = match
    const [first, last = first] = num.split(/[–-]/).map(Number)
    const rows = piece?.rows.slice(first - 1, last)
    if (!rows || rows.length !== last - first + 1)
      throw new Error('Row not in plan: ' + heading + ' ' + num)
    const n = rows[0].colors.length
    const total = instructions.match(/ \((\d+)\)$/)
    if (
      (total && Number(total[1]) !== n) ||
      rows.some((r) => r.colors.length !== n)
    )
      throw new Error('Count mismatch: ' + heading + ' ' + num)
    const text =
      (col ? '[' + col + '] ' : '') + instructions.replace(/ \(\d+\)$/, '')
    const font = fonts(26, 500)
    const lines = wrap(text, span - 216, font)
    add({
      type: 'round',
      num,
      n,
      lines,
      font,
      h: lines.length * 35 + 22,
      cost: text.length + 12,
    })
    stitches += rows.length
  }
  let seams = [],
    colors = [],
    shaping = ''
  function flushSeams() {
    while (seams.length) {
      const pair = seams.splice(0, 2)
      add({ type: 'seam', pair, h: 41, cost: pair.join('').length })
    }
  }
  function flushColors() {
    while (colors.length) {
      const pair = colors.splice(0, 2)
      add({ type: 'yarn', pair, h: 50, cost: 42 })
    }
  }
  function endSection() {
    flushSeams()
    flushColors()
    finish()
    if (shaping) {
      heading = 'Утяжка после набивки'
      paragraph(shaping)
      finish()
      shaping = ''
    }
  }
  for (const line of pattern
    .replaceAll('\r', '')
    .split('\n')
    .map((s) => s.trim())) {
    if (!line || line.startsWith('# ')) continue
    if (line.startsWith('## ')) {
      endSection()
      heading = line.slice(3)
      section = heading
      piece = null
      continue
    }
    if (line.startsWith('### ')) {
      endSection()
      heading = line.slice(4)
      piece = pieces.get(heading)
      continue
    }
    if (line.startsWith('|')) {
      const parts = line.split('|').map((s) => s.trim())
      if (parts[2]?.startsWith('#')) colors.push(parts.slice(1, 4))
      continue
    }
    flushColors()
    if (/^[-] р\. /.test(line)) {
      seams.push(line.slice(2))
      continue
    }
    flushSeams()
    if (line.startsWith('**Утяжка после набивки**')) {
      shaping = line.replace(/^\*\*Утяжка после набивки\*\*\.\s*/, '')
      continue
    }
    const match = line.match(
      /^- \*\*(\d+(?:[-–]\d+)?)(?: \[([^\]]+)\])?\*\* — (.*)$/,
    )
    if (match) row(match)
    else paragraph(line, /^- \*\*(Набивка|Глаза)/.test(line))
  }
  endSection()
  if (stitches !== plan.pieces.reduce((a, p) => a + p.rows.length, 0))
    throw new Error('Incomplete pattern. Check the Markdown against plan.json.')
  return pages
}

function draw(ctx, data, title, count) {
  ctx.save()
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.globalAlpha = 1
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, 1280, 720)
  ctx.textBaseline = 'alphabetic'
  function text(s, x, y, font, color = ink, align = 'left', width = 1160) {
    ctx.font = font
    ctx.fillStyle = color
    ctx.textAlign = align
    ctx.fillText(s, x, y, width)
  }
  function dot(x, y, r, c) {
    ctx.fillStyle = c
    ctx.beginPath()
    ctx.arc(x, y, r, 0, 2 * Math.PI)
    ctx.fill()
    ctx.lineWidth = 1
    ctx.strokeStyle = '#5e382533'
    ctx.stroke()
  }
  function line(y, x = 64, w = 1152, c = rule) {
    ctx.fillStyle = c
    ctx.fillRect(x, y, w, 1.5)
  }
  const section = data.section === data.heading ? 'Мастер-класс' : data.section
  text(section.toUpperCase(), 64, 50, fonts(21, 700), rust, 'left', 810)
  text(
    'ШАГ  ' + String(data.number).padStart(2, '0') + '  /  ' + count,
    1216,
    50,
    fonts(21, 600),
    green,
    'right',
  )
  const rows = data.items.some((i) => i.type === 'round')
  text(
    data.heading,
    62,
    111,
    fonts(46, 500, 'Georgia'),
    green,
    'left',
    rows ? 995 : 1152,
  )
  if (rows) text('ПЕТЕЛЬ', 1202, 107, fonts(19, 700), rust, 'right')
  line(139)
  let y = 150 + Math.min(44, (480 - data.height) / 4)
  for (const item of data.items) {
    const end = y + item.h
    if (item.type === 'seam') {
      item.pair.forEach((s, j) => {
        const x = 64 + j * 582
        const [a, b] = s.split(' → ')
        text(a, x + 12, y + 28, fonts(25, 500), green, 'left', 216)
        text('→', x + 245, y + 27, fonts(26, 600), rust, 'center')
        text(b, x + 282, y + 28, fonts(25), ink, 'left', 255)
      })
      line(end - 1)
    } else if (item.type === 'yarn') {
      item.pair.forEach(([name, color, n], j) => {
        const x = 64 + j * 582
        dot(x + 23, y + 24, 16, color)
        text(name, x + 57, y + 33, fonts(26, 500), ink, 'left', 240)
        text(n + ' п.', x + 525, y + 33, fonts(25, 600), green, 'right')
      })
      line(end - 1)
    } else {
      const round = item.type === 'round'
      if (round) {
        text(item.num, 75, y + 35, fonts(26, 700), rust, 'left', 85)
        text(String(item.n), 1193, y + 35, fonts(29, 700), green, 'right')
        line(end - 1)
      }
      if (item.emphasis) {
        ctx.fillStyle = '#ecddd0'
        ctx.fillRect(64, y + 3, 1152, item.h - 6)
        ctx.fillStyle = rust
        ctx.fillRect(64, y + 3, 5, item.h - 6)
      }
      item.lines.forEach((words, j) => {
        const base = (round ? 35 : 33) + y + j * (round ? 35 : 37)
        for (const { x, word, color } of words) {
          const tx = (round ? 174 : 82) + x
          if (color) dot(tx + 10, base - 9, 9, color)
          text(
            word,
            tx + (color ? 26 : 0),
            base,
            item.font,
            item.emphasis ? green : ink,
          )
        }
      })
    }
    y = end
  }
  line(652)
  ctx.fillStyle = green
  ctx.fillRect(64, 651, (1152 * data.number) / count, 4)
  text(title, 64, 694, fonts(22, 600), green, 'left', 740)
  text('Поставьте на паузу для работы', 1216, 694, fonts(21), rust, 'right')
  ctx.restore()
}
