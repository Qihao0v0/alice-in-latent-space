const byId=id=>document.getElementById(id)
const log=byId('log'),inputs=[...document.querySelectorAll('#hand input')]
function reaction(value){
 const delta=Math.abs(value-24)
 if(delta===0)return '♥ ぴったり24！'
 if(delta<=1)return '就差一点点！'
 if(delta<=3)return '好像很接近了……'
 if(delta<=10)return '唔……再想想。'
 return '(´；ω；｀)果然好难啊……'
}
async function inference({cards,bytes}){
 const codec=await loadEye(bytes)
 let frames=[],n=1,last=performance.now()
 function flush(candidate){
  postMessage({frames,candidate})
  frames=[]
  last=performance.now()
 }
 Play24Factory().solve(cards,{
  limit:4096,
  trace(tick,loop,x){
   const text=codec.snapshot(new Uint8Array(x.buffer,x.byteOffset,x.byteLength))
   const tag=[n,tick,loop].map(i=>String(i).padStart(2,'0')).join(' / ')
   frames.push({tag,text})
   // Encode synchronously, but coalesce UI messages independently of candidate boundaries.
   if(performance.now()-last>=6)flush()
  },
  onCandidate(candidate){
   flush(candidate)
   n++
  }
 })
 postMessage(null)
}
let worker,best
const records=[],reel=byId('reel')
let height=0,shown=0,raf=0
const lineHeight=16,capacity=4096
let frozen=null
function render(){
 const offset=log.scrollTop-byId('boot').offsetHeight
 const start=Math.max(0,Math.floor(offset/height)-1)
 const end=Math.min(shown,Math.ceil((offset+log.clientHeight)/height)+1)
 reel.style.height=shown*height+'px'
 reel.replaceChildren()
 for(let i=start;i<end;i++){
  const item=document.createElement('article')
  item.style.top=i*height+'px'
  const tag=document.createElement('code')
  const record=(frozen||records)[i]
  tag.textContent=record.tag
  item.append(tag,record.text)
  reel.append(item)
 }
 syncBars()
}
function reveal(){
 const follow=following||log.scrollHeight<=log.clientHeight
 if(frozen&&!follow){raf=0;return}
 frozen=null
 shown=records.length
 reel.style.height=shown*height+'px'
 if(follow)bottom()
 render()
 raf=0
}
function appendFrames(frames){
 if(!frames.length)return
 if(!height)height=frames[0].text.split('\n').length*lineHeight
 if(records.length+frames.length>capacity){
  if(!frozen&&!following)frozen=records.slice(0,shown)
  records.splice(0,records.length+frames.length-capacity)
 }
 records.push(...frames)
 if(!raf)raf=requestAnimationFrame(reveal)
}
let following=true
let previousTop=0
log.onscroll=()=>{
 if(previousTop!==log.scrollTop||log.scrollHeight<=log.clientHeight){
  following=log.scrollHeight-log.clientHeight-log.scrollTop<=2
  previousTop=log.scrollTop
 }else{syncBars();return}
 if(frozen&&following){
  frozen=null
  shown=records.length
  reel.style.height=shown*height+'px'
  bottom()
 }
 if(height)render()
}
function lock(active){
 for(const el of [...inputs,byId('run'),byId('deal')])el.disabled=active
 byId('stop').disabled=!active
}
function finish(message){

 worker?.terminate()
 worker=null
 lock(false)
 byId('status').textContent=message
}
function bottom(){following=true;log.scrollTop=log.scrollHeight;previousTop=log.scrollTop;syncBars()}
byId('tail').onclick=()=>{
 frozen=null
 shown=records.length
 reel.style.height=shown*height+'px'
 bottom()
 if(height)render()
}
function reset(){
 if(worker)finish("Stopped")
 cancelAnimationFrame(raf)
 frozen=null
 following=true
 raf=shown=records.length=0
 reel.replaceChildren();reel.style.height="0px";previousTop=log.scrollTop=log.scrollLeft=0;best=null;syncBars()
 byId('result').textContent='？ × ？ ＝ 24'
 byId('status').textContent='Ready'
}
byId('hand').oninput=reset
byId('deal').onclick=()=>{
 for(const el of inputs)el.value=1+Math.floor(Math.random()*13)
 reset()
}
byId('stop').onclick=()=>{

 cancelAnimationFrame(raf);raf=0
 finish(best?reaction(best.value):'Stopped')
}
byId('hand').onsubmit=e=>{
 e.preventDefault()
 if(worker)finish(best?reaction(best.value):'Stopped')
 reset()
 const src=[Play24Factory,loadEye,inference].map(fn=>fn.toString()).join('\n')+
  '\nonmessage=e=>inference(e.data).catch(err=>postMessage({error:err.message}))'
 const url=URL.createObjectURL(new Blob([src],{type:'text/javascript'}))
 try{worker=new Worker(url)}catch{finish('无法启动 Worker');return}finally{URL.revokeObjectURL(url)}
 lock(true)
 byId('status').textContent='少女演算中・・・'
 worker.onerror=()=>finish('计算失败')
 worker.onmessage=({data,target})=>{
  if(target!==worker)return
  if(data?.error){finish("计算失败："+data.error);return}
  if(!data){
   finish(reaction(best.value))
   return
  }
  const {candidate,frames}=data
  appendFrames(frames)
  if(!candidate)return
  if(!best||Math.abs(candidate.value-24)<Math.abs(best.value-24)){
   best=candidate
   byId('status').textContent=reaction(best.value)
   const fmt=x=>Number(x.toPrecision(9))
   byId('result').textContent=best.expression.slice(1,-1).replaceAll('*','×').replaceAll('/','÷')+' = '+fmt(best.value)
  }

  byId('stop').disabled=false
 }
 byId('stop').disabled=true

 worker.postMessage({cards:inputs.map(el=>el.valueAsNumber),bytes:eyeBytes})
}

function makeRail(vertical){
 const rail=document.querySelector(vertical?'.vertical':'.horizontal')
 const [back,track,next]=rail.children,thumb=track.firstElementChild
 const pos=vertical?'scrollTop':'scrollLeft',axis=vertical?'clientY':'clientX'
 const size=vertical?'clientHeight':'clientWidth',extent=vertical?'scrollHeight':'scrollWidth'
 const start=vertical?'top':'left',length=vertical?'height':'width'
 let max=0,travel=0,drag=null
 function sync(){
  max=Math.max(0,log[extent]-log[size])
  const len=Math.min(track[size],Math.max(22,Math.round(track[size]*log[size]/Math.max(1,log[extent]))))
  travel=track[size]-len
  thumb.style[length]=len+'px'
  thumb.style[start]=(max?travel*log[pos]/max:0)+'px'
  back.disabled=log[pos]<=0
  next.disabled=log[pos]>=max-1
 }
 function move(value){
  log[pos]=Math.max(0,Math.min(max,value))
  if(vertical)following=max-log[pos]<=2
  sync()
 }
 back.onclick=()=>move(log[pos]-32)
 next.onclick=()=>move(log[pos]+32)
 track.onpointerdown=e=>{
  if(e.button!==0||!max)return
  log.focus({preventScroll:true})
  if(e.target!==thumb){
   move(log[pos]+(e[axis]<thumb.getBoundingClientRect()[start]?-1:1)*log[size]*.9)
   return
  }
  thumb.setPointerCapture(e.pointerId)
  drag={from:e[axis],at:log[pos]}
 }
 thumb.onpointermove=e=>{
  if(drag&&travel)move(drag.at+(e[axis]-drag.from)*max/travel)
 }
 thumb.onlostpointercapture=()=>{drag=null}
 return sync
}
const rails=[makeRail(true),makeRail(false)]
function syncBars(){rails.forEach(sync=>sync())}
new ResizeObserver(()=>{
 if(following)bottom()
 if(height)render()
 syncBars()
}).observe(log)
syncBars()
