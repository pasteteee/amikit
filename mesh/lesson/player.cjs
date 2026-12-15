// Local preview of the same solver and scene used to record the lessons.
const fs = require('node:fs'),
  path = require('node:path')
const { buildSync } = require('esbuild')
const script = buildSync({
  stdin: {
    contents: `
import {stage,kinds,drawHands} from './scene.js'
const q=id=>document.getElementById(id)
const world=stage(),canvas=q('view'),ctx=canvas.getContext('2d')
let kind='sc',t=0,active=false,angle=0,pitch=0,last=0
const sec=()=>kinds[kind][1]
const fmt=s=>s.toFixed(1).replace('.',',')+' с'
function draw(){
 world.orbit(angle,pitch)
 drawHands(ctx,world,kind,t)
 q('time').value=Math.round(t*1000)
 q('stamp').textContent=fmt(t*sec())+' / '+fmt(sec())
 const current=kinds[kind][2].filter(s=>s[0]<=t).length
 Array.from(q('phases').children).forEach((el,i)=>el.setAttribute('aria-current',i===current-1))
}
function play(b){
 active=b
 q('play').textContent=b?'Пауза':'Смотреть'
 last=performance.now()
}
function tick(now){
 if(active&&now-last>=35){
   t=Math.min(1,t+Math.min(.1,(now-last)/1000)*Number(q('rate').value)/sec())
   last=now
   draw()
   if(t>=1)play(false)
 }
 requestAnimationFrame(tick)
}
function jump(p){play(false);t=Math.min(1,Math.max(0,p));draw()}
function select(k){
 kind=k
 q('phases').replaceChildren()
 for(const [pos,title] of kinds[k][2]){
   const b=document.createElement('button')
   b.textContent=title;b.onclick=()=>jump(pos);q('phases').append(b)
 }
 q('motion').value=k
 angle=pitch=0
 jump(0)
}
for(const [key,[title]] of Object.entries(kinds)){
 const opt=document.createElement('option');opt.textContent=title;opt.value=key;q('motion').append(opt)
}
q('motion').onchange=e=>select(e.target.value)
q('time').oninput=e=>jump(Number(e.target.value)/1000)
q('prev').onclick=()=>jump(t-.04/sec())
q('next').onclick=()=>jump(t+.04/sec())
q('play').onclick=()=>{if(t>=1)t=0;play(!active)}
q('reset').onclick=()=>{angle=pitch=0;draw()}
let drag=null
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,angle,pitch]}
canvas.onpointermove=e=>{
 if(!drag)return
 angle=Math.max(-.93,Math.min(.93,drag[2]+(drag[0]-e.clientX)/330))
 pitch=Math.max(-.45,Math.min(.62,drag[3]+(e.clientY-drag[1])/320))
 draw()
}
canvas.onlostpointercapture=()=>drag=null
document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false)})
select(kind)
requestAnimationFrame(tick)`,
    resolveDir: __dirname,
  },
  write: false,
  bundle: true,
  minify: true,
  nodePaths: (process.env.NODE_PATH || '').split(path.delimiter),
}).outputFiles[0].text
const html = `<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Крючок и нить</title>
<style>*{box-sizing:border-box}body{background:#f8f3ea;margin:0;color:#16483f;font:16px/1.35 "Segoe UI",sans-serif}main{max-width:min(1160px,141vh);padding:1.5vh 16px;margin:auto}header,.row,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between;border-bottom:1px solid #dbd2bd;padding-bottom:12px}h1{font:600 clamp(22px,2.4vw,32px) Georgia;margin:0}select,button{border:1px solid #c8c4b6;background:#fffcf7;border-radius:24px;padding:9px 14px;cursor:pointer;font:600 15px "Segoe UI";color:inherit}canvas{width:100%;display:block;touch-action:none;cursor:grab}canvas:active{cursor:grabbing}button:hover,[aria-current=true]{background:#dbe9df;color:#13453b}#play{width:120px;background:#16483f;color:white}input{accent-color:#b85834;min-width:120px;flex:1}span{font-variant-numeric:tabular-nums}nav{margin:16px 0}nav button{font-size:14px;border:none}p{color:#6c6153;font-size:14px;margin:6px 0} .row{padding-top:14px}@media(max-width:700px){main{padding:10px}button,select{padding:8px}input{min-width:60%}}</style>
<main><header><h1>Крючок и нить</h1><select id="motion" aria-label="Приём"></select><button id="reset">Вид спереди</button></header>
<canvas id="view" width="1280" height="720"></canvas>
<div class="row"><button id="play">Смотреть</button><button id="prev" aria-label="Предыдущий кадр">−1 кадр</button><button id="next" aria-label="Следующий кадр">+1 кадр</button><input type="range" id="time" min="0" max="1000" value="0" aria-label="Положение в уроке"><span id="stamp"></span><select id="rate" aria-label="Скорость"><option value=".25">0,25×</option><option value=".5">0,5×</option><option value="1" selected>1×</option></select></div>
<nav id="phases" aria-label="Этапы"></nav><p>Потяните за сцену, чтобы рассмотреть петлю сбоку. Нажмите на название этапа для остановки на его начале.</p></main>
<script>${script.replaceAll('</script', '<\\/script')}</script></html>`
fs.writeFileSync(path.resolve(process.argv[2] || 'hook.html'), html)
