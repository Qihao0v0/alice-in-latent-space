const $=id=>document.getElementById(id)
const code=$('code'), title=document.title
let worker,timer,start,compact=false
function read(){
 const s=code.value.toUpperCase().replace(/\s/g,'')
 if(!/^([01][LR][ABCDEZ]){2}(_([01][LR][ABCDEZ]){2}){4}$/.test(s)){
  $('note').textContent='／(？x？)＼请输入五组规则，以下划线分隔。每组含两条规则，如 1RB1LC。'
  return
 }
 code.value=s
 $('note').textContent=''
 return s.replaceAll('_','')
}
function tick(){
 const seconds=Math.floor((performance.now()-start)/1000)
 $('clock').textContent=[Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(x=>String(x).padStart(2,'0')).join(':')
 const i=Math.floor((performance.now()-start)/150)%17
 $('track').textContent='・'.repeat(i)+'🐇'+'・'.repeat(16-i)
}
const count=n=>n.toLocaleString('en-US')
const position=n=>String(n).replace('-', '−')
function bunnyQuote(result,seconds){
 if(result==='NON_HALT')return '「永遠に遅刻し続けるのかな……」'
 if(result!=='HALTED')return '「ああ、遅刻だ！遅刻だ！」'
 if(seconds<0.1)return '「えっ、もう終わり？」'
 if(seconds<1)return '「まだ間に合う！」'
 if(seconds<10)return '「急げ、急げ！」'
 if(seconds<60)return '「お茶の時間だ！」'
 return '「ああ、遅刻だ！遅刻だ！」'
}
$('full').ontoggle=()=>{
 $('full').querySelector('summary').textContent=$('full').open?'Close Tape':'View Full Tape ～ 足あとをたどる ～'
}
function finish(result){
 const seconds=(performance.now()-start)/1000
 if(!worker)return
 tick()
 $('track').hidden=false
 $('stats').hidden=!$('counts').textContent
 worker.terminate()
 worker=null
 clearInterval(timer)
 $('quote').textContent=bunnyQuote(result,seconds)
 $('status').textContent=result
 $('hint').textContent='耗时 '+seconds.toFixed(3)+' s'
 $('track').textContent='🐇'
 $('stop').hidden=$('bg').hidden=true
 $('go').disabled=code.disabled=$('load').disabled=$('random').disabled=false
 document.title=result+' | Busy Bunny 5'
}
$('go').onclick=()=>{
 const machine=read()
 if(!machine||worker)return
 const source='const controller='+JSON.stringify(controller)+',stepLimit='+stepLimit+',spaceLimit='+spaceLimit+';'+solve.toString()+';onmessage=e=>postMessage(solve(e.data,x=>postMessage(x)))'
 const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}))
 try{worker=new Worker(url)}catch{$('note').textContent='浏览器无法启动计算线程';return}finally{URL.revokeObjectURL(url)}
 $('paper').hidden=true
 start=performance.now()
 compact=false
 $('progress').hidden=$('stop').hidden=$('bg').hidden=false
 $('go').disabled=code.disabled=$('load').disabled=$('random').disabled=true
 $('bg').textContent='[ Run in Background ]'
 $('status').textContent='少女演算中・・・'
 $('hint').textContent='Please wait warmly until it is ready.'
 $('quote').textContent=bunnyQuote('Ready')
 $('stats').hidden=true
 $('counts').textContent=''
 tick()
 timer=setInterval(tick,150)
 worker.onerror=()=>finish('计算失败TT')
 worker.onmessage=({data:d})=>{
  $('stats').hidden=compact
  $('counts').textContent='Steps　'+count(d.steps)+'　♥　Space　'+count(d.space)+'　♥　Ones　'+count(d.ones)
  if(d.result)finish(d.result)
  if(d.result==='HALTED')showTape(d)
 }
 worker.postMessage(machine)
}
$('stop').onclick=()=>finish('Stopped')
$('bg').onclick=()=>{
 compact=!compact
 document.title=compact?'🐇 少女演算中・・・':title
 $('bg').textContent=compact?'[ Show Progress ]':'[ Run in Background ]'
 $('hint').textContent=compact?'可切换标签页ww。':'Please wait warmly until it is ready.'
 $('track').hidden=compact
 $('stats').hidden=compact||!$('counts').textContent
}
function clearResult(){
 $('paper').hidden=true
 finish('Stopped')
 $('status').textContent='Ready'
 $('quote').textContent=bunnyQuote('Ready')
 $('stats').hidden=true
 $('hint').textContent=$('counts').textContent=''
 $('track').hidden=false
 $('track').textContent='🐇 ・・・・・・・・・・・・・・・・'
 $('clock').textContent='00:00:00'
 updateRules()
 $('note').textContent=''
 document.title=title
}
function showTape({bits,left,head}){
 const slider=$('scrollTape'),width=Math.min(21,bits.length)
 $('paper').hidden=false
 $('full').open=false
 $('raw').value=bits
 $('copyBits').textContent='[ Copy Tape ]'
 $('toHead').textContent='♥ Head '+position(head)
 // Show a repeated block only when the expression covers the entire tape.
 let formula=bits.length<=40?bits:bits.length+' 格'
 outer:for(let offset=0;offset<=8;offset++){
  for(let n=1;n<=12;n++){
   const block=bits.slice(offset,offset+n)
   let end=offset
   while(end+n<=bits.length&&bits.startsWith(block,end))end+=n
   if(end-offset>=Math.max(12,3*n)&&bits.length-end<=8){
    formula=bits.slice(0,offset)+' ('+block+')<sup>'+((end-offset)/n)+'</sup> '+bits.slice(end)
    break outer
   }
  }
 }
 $('formula').innerHTML='… 0　'+formula+'　0 …'
 slider.min=0
 slider.max=bits.length-width
 slider.hidden=bits.length===width
 function draw(){
  const start=Number(slider.value)
  $('cells').replaceChildren()
  for(let i=start;i<start+width;i++){
   const cell=document.createElement('span')
   cell.textContent=bits[i]
   cell.title=String(left+i)
   if(bits[i]==='1')cell.classList.add('one')
   if(left+i===head)cell.classList.add('head')
   if(left+i===0)cell.classList.add('origin')
   $('cells').append(cell)
  }
  $('range').textContent='Position '+position(left+start)+' ～ '+position(left+start+width-1)+' ／ '+count(bits.length)+' cells'
 }
 function jump(x){
  slider.value=Math.max(0,Math.min(bits.length-width,x-left-10))
  draw()
 }
 slider.oninput=draw
 $('toHead').onclick=()=>jump(head)
 $('toZero').onclick=()=>jump(0)
 $('copyBits').onclick=async()=>{
  try{await navigator.clipboard.writeText(bits);$('copyBits').textContent='／(・x・)＼已复制'}
  catch{$('full').open=true;$('raw').select();$('copyBits').textContent='Ctrl+C'}
 }
 jump(head)
}
code.oninput=clearResult
$('reset').onclick=()=>{code.value=code.defaultValue;clearResult()}
$('load').onclick=()=>{clearResult();if(read())$('note').textContent='／(・x・)＼已导入输入框中的机器码。'}
$('copy').onclick=async()=>{
 try{await navigator.clipboard.writeText(code.value);$('note').textContent='／(＾x＾)＼已复制。'}
 catch{code.select();$('note').textContent='／(；x；)＼请按 Ctrl+C 复制。'}
}
$('random').onclick=()=>{
 clearResult()
 const pick=s=>s[Math.floor(Math.random()*s.length)]
 const halt=Math.floor(Math.random()*10)
 code.value=Array.from({length:10},(_,i)=>pick('01')+pick('LR')+(i===halt?'Z':pick('ABCDE'))).join('').match(/.{6}/g).join('_')
 updateRules()
}

function updateRules(){
 const values=code.value.toUpperCase().replace(/\s/g,'').split('_')
 $('rules').replaceChildren()
 for(const [i,state] of [...'ABCDE'].entries()){
  const row=$('rules').insertRow()
  row.append(document.createElement('th'))
  row.firstChild.textContent=state
  for(const offset of [0,3]){
   const value=values[i]?.slice(offset,offset+3)||''
   const cell=row.insertCell()
   cell.textContent=/^[01][LR][ABCDEZ]$/.test(value)?value:'—'
   if(cell.textContent.endsWith('Z')){
    cell.className='halt'
    cell.title='Zzz... 白兎は眠りにつきました。'
   }
  }
 }
}
updateRules()

