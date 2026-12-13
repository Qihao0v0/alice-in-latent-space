// DICE r24 CPU inference. All network activations use ordinary JS arrays.
function leducEngine(packed,tree){
const W={},zero=n=>Array(n).fill(0),one=(x,n)=>zero(n).map((_,i)=>+(i===x))
for(const [k,s] of Object.entries(packed))W[k]=new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer)
const sum=a=>a.reduce((s,x)=>s+x,0),norm=a=>a.map(x=>x/sum(a)),max=a=>Math.max(...a)
const sig=x=>1/(1+Math.exp(-x)),silu=x=>x*sig(x)
function linear(k,x,w=W[k+'.weight'],b=W[k+'.bias']){
 let j=0
 return Array.from(b,v=>{for(let i=0;i<x.length;i++)v+=x[i]*w[j++];return v})
}
function gru(k,l,x,h){
 const part=(s,v)=>linear('',v,W[k+'.weight_'+s+'_l'+l],W[k+'.bias_'+s+'_l'+l])
 const a=part('ih',x),b=part('hh',h),n=h.length
 return h.map((v,i)=>{
  const z=sig(a[n+i]+b[n+i])
  return v*z+(1-z)*Math.tanh(a[2*n+i]+sig(a[i]+b[i])*b[2*n+i])
 })
}
let memory,sessions
function remember(events){
 let h=zero(128)
 for(const e of events)h=gru('hand',0,linear('event',e),h)
 sessions[0]=gru('session',0,h,sessions[0])
 sessions[1]=gru('session',1,sessions[0],sessions[1])
 memory.push(sessions[1])
 if(memory.length>64)memory.shift()
}
function context(){
 const rows=memory.map(v=>linear('',linear('project',v),W['attention.in_proj_weight'],W['attention.in_proj_bias']))
 const y=zero(128)
 for(let s=0;s<128;s+=32){
  const p=norm(rows.map(r=>{
   let dot=0
   for(let i=s;i<s+32;i++)dot+=r[128+i]*rows.at(-1)[i]
   return Math.exp(dot/Math.sqrt(32))
  }))
  for(let i=s;i<s+32;i++)y[i]=sum(rows.map((r,j)=>p[j]*r[256+i]))
 }
 return memory.at(-1).concat(linear('attention.out_proj',y))
}
function predict(ctx,q){
 const v=linear('query.2',linear('query.0',q).map(silu))
 const z=linear('fusion.0',ctx.concat(v)),mu=sum(z)/256
 const scale=Math.sqrt(sum(z.map(x=>(x-mu)**2))/256+1e-5)
 const h=z.map((x,i)=>silu((x-mu)/scale*W['fusion.1.weight'][i]+W['fusion.1.bias'][i]))
 const out=linear('head',linear('residual.2',linear('residual.0',h).map(silu)).map((x,i)=>x+h[i]))
 const a=out.slice(0,4).map((x,i)=>(Math.log1p(Math.exp(x))+1e-5)*q[48+i]),p=norm(a)
 return [...p,Math.log1p(sum(a)),...out.slice(4).map(sig),max(p)]
}
const next=x=>(Math.imul(x,1664525)+1013904223)>>>0
const deck=[0,1,2,3,4,5],rank=c=>c>>1
function strength(c,b){return rank(c)+(rank(c)===rank(b)?3:0)}
function outcome(d,h){return Math.sign(strength(d[h],d[2])-strength(d[1-h],d[2]))}
function payoff(d,h,path){
 const g=tree[path],win=path.endsWith('2')?(g.p===h?-1:1):outcome(d,h)
 return win*(win>0?g.c[1-h]:g.c[h])
}
function query(c,b,path){
 const g=tree[path],moves=Array.from(path,a=>one(+a,4)).flat()
 return [...one(c,6),...one(g.up?b:6,7),...moves,...zero(32-moves.length),g.p,...g.c.map(x=>x/13),...one(-1,4).map((_,i)=>+g.l.includes(i))]
}
// Observations store only revealed cards. LCG draws advance twice on pre-board folds.
let states,previous,history,exact
function matches(x,o){
 const y=next(x),a=y%6,z=next(y),b=z%5+ +(z%5>=a)
 if((o[0]>=0&&o[0]!==a)||(o[1]>=0&&o[1]!==b))return -1
 if(o.length===2)return z
 const t=next(z),c=o[2]
 return c- +(a<c)- +(b<c)===t%4?t:-1
}
function observe(o){
 history.push(o)
 previous=states.map(x=>o.length===3?next(next(next(x))):next(next(x)))
 const keep=[]
 for(const x of states){const v=matches(x,o);if(v>=0)keep.push(v)}
 states=Uint32Array.from(keep)
}
// Recover all consistent states using an observed first seat as an affine anchor.
function enumerate(){
 let offset=0,stride=1,a=1,b=0
 outer:for(const o of history)for(let i=0;i<o.length;i++){
  a=Math.imul(1664525,a);b=next(b)
  if(!i&&o[0]>=0){offset=o[0];stride=6;break outer}
 }
 let inv=1
 for(let i=0;i<5;i++)inv=Math.imul(inv,2-Math.imul(a,inv))
 const mod=new WebAssembly.Module(Uint8Array.from(atob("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9IjRgABBAEHgiNGAADYC6IjRgABBAEHwiNGAADYC/IjRgABBAEHoiNGAADYC8IjRgABBAEH4iNGAADYChInRgABBAEHwiNGAADYC+IjRgABBAEGAidGAADYCjInRgABBAEH4iNGAADYCgInRgABBAEGIidGAADYClInRgABBAEGAidGAADYCiInRgABBAEGQidGAADYCnInRgABBAEGIidGAADYCkInRgABBAEGYidGAADYCpInRgABBAEGQidGAADYCmInRgABBAEGgidGAADYCrInRgABBAEGYidGAADYCoInRgABBAEGoidGAADYCtInRgABBAEGgidGAADYCqInRgABBAEGwidGAADYCvInRgABBAEGoidGAADYCsInRgABBAEG4idGAADYCxInRgABBAEGwidGAADYCuInRgABBAEHAidGAADYCzInRgABBAEG4idGAADYCwInRgABBACAGQQ9qQXhxIgBBeGoiAjYC5InRgABBAEHAidGAADYCyInRgABBACAGIABrIAlBWGoiAGpBCGoiBzYC3InRgAAgAiAHQQFyNgIEIAYgAGpBKDYCBEEAQYCAgAE2AvCJ0YAADAgLIAIgBk8NACAHIAJLDQAgACgCDCIHQQFxDQAgB0EBdiAFRg0DC0EAQQAoAvSJ0YAAIgAgBiAAIAZJGzYC9InRgAAgBiAJaiEHQbiH0YAAIQACQAJAAkADQCAAKAIAIgggB0YNASAAKAIIIgANAAwCCwsgACgCDCIHQQFxDQAgB0EBdiAFRg0BC0G4h9GAACEAAkADQAJAIAAoAgAiByACSw0AIAIgByAAKAIEaiIHSQ0CCyAAKAIIIQAMAAsLQQAgBkEPakF4cSIAQXhqIgg2AuSJ0YAAQQAgBiAAayAJQVhqIgBqQQhqIgQ2AtyJ0YAAIAggBEEBcjYCBCAGIABqQSg2AgRBAEGAgIABNgLwidGAACACIAdBYGpBeHFBeGoiACAAIAJBEGpJGyIIQRs2AgRBACkCuIfRgAAhCiAIQRBqQQApAsCH0YAANwIAIAhBCGoiACAKNwIAQQAgBTYCxIfRgABBACAJNgK8h9GAAEEAIAY2AriH0YAAQQAgADYCwIfRgAAgCEEcaiEAA0AgAEEHNgIAIABBBGoiACAHSQ0ACyAIIAJGDQcgCCAIKAIEQX5xNgIEIAIgCCACayIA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NgLYidGAAA8LIAIgA0F+cTYCBCAAIAFBAXI2AgQgACABaiABNgIACwJAIAFBgAJJDQAgACABEKmAgIAADwsCQAJAQQAoAtCJ0YAAIgJBASABQQN2dCIDcQ0AQQAgAiADcjYC0InRgAAgAUH4AXFByIfRgABqIgEhAgwBCyABQfgBcSIBQciH0YAAaiECIAFB0IfRgABqKAIAIQELIAIgADYCCCABIAA2AgwgACACNgIMIAAgATYCCA8LQQAgADYC5InRgABBAEEAKALcidGAACABaiIBNgLcidGAACAAIAFBAXI2AgQgAEEAKALgidGAAEcNAUEAQQA2AtiJ0YAAQQBBADYC4InRgAAPC0EAIAA2AuCJ0YAAQQBBACgC2InRgAAgAWoiATYC2InRgAAgACABQQFyNgIEIAAgAWogATYCAA8LCzgCAX8BfiOAgICAAEEQayIBJICAgIAAIAApAgAhAiABIAA2AgwgASACNwIEIAFBBGoQk4CAgAAACwsAIAAQmYCAgAAACw0AIAEgABCVgICAAAALLwEBfyOAgICAAEEQayICJICAgIAAIAIgATYCDCACIAA2AgggAkEIahCagICAAAALIQAgAEEIakEAKQK0gsCAADcCACAAQQApAqyCwIAANwIACyEAIABBCGpBACkCxILAgAA3AgAgAEEAKQK8gsCAADcCAAutAQEBfyOAgICAAEEQayIFJICAgIAAAkAgAiABaiIBIAJPDQBBAEEAELGAgIAAAAsgBUEEaiAAKAIAIgIgACgCBCABIAJBAXQiAiABIAJLGyICQQhBBCAEQQFGGyIBIAIgAUsbIgIgAyAEEJyAgIAAAkAgBSgCBEEBRw0AIAUoAgggBSgCDBCxgICAAAALIAUoAgghBCAAIAI2AgAgACAENgIEIAVBEGokgICAgAALmgEBA38jgICAgABBEGsiASSAgICAAAJAIAAoAgAiAigCBCIDQQFxRQ0AIAIoAgAhAiABIANBAXY2AgQgASACNgIAIAFB5ILAgAAgACgCBCAAKAIIIgAtAAggAC0ACRCegICAAAALIAFBgICAgHg2AgAgASAANgIMIAFBgIPAgAAgACgCBCAAKAIIIgAtAAggAC0ACRCegICAAAALCwAgABCbgICAAAALLAAgACgCACAAKAIEQQAoAoCK0YAAIgBBgYCAgAAgABsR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QQAhASANIAtrQf//A3EhAANAIAFB//8DcSICIABJIQwgAiAATw0DIAFBAWohASAKIAYgCSgCEBGCgICAAICAgIAARQ0ADAMLC0EBIQwgCiAEIAUgCSgCDBGBgICAAICAgIAADQEgACAONwIIQQAPC0EBIQwgACgCACIBIAAoAgQiCiAIIAIgAxC6gICAAA0AIAEgBCAFIAooAgwRgYCAgACAgICAACEMCyAMC8EEAQl/IAAhAyACIQQCQCAAQegHSQ0AIAFBfGohBUEAIQYgACEHAkACQANAIAcgB0GQzgBuIgNBkM4AbGsiCEH//wNxQeQAbiEJAkACQCACIAZqIgRBfGogAk8NACAFIAJqIgogCUEBdCILLQDghMCAADoAACAEQX1qIAJJDQEgBEF9aiACQaiGwIAAELeAgIAAAAsgBEF8aiACQaiGwIAAELeAgIAAAAsgCkEBaiALQeGEwIAAai0AADoAAAJAIARBfmogAk8NACAKQQJqIAggCUHkAGxrQQF0Qf7/B3EiCS0A4ITAgAA6AAAgBEF/aiACTw0CIApBA2ogCUHhhMCAAGotAAA6AAAgBUF8aiEFIAZBfGohBiAHQf+s4gRLIQQgAyEHIARFDQMMAQsLIARBfmogAkGohsCAABC3gICAAAALIARBf2ogAkGohsCAABC3gICAAAALIAIgBmohBAsCQAJAIANBCUsNACADIQogBCEHDAELIANB//8DcUHkAG4hCgJAAkAgBEF+aiIHIAJPDQAgASAHaiADIApB5ABsa0H//wNxQQF0IgYtAOCEwIAAOgAAIARBf2oiBCACTw0BIAEgBGogBkHhhMCAAGotAAA6AAAMAgsgByACQaiGwIAAELeAgIAAAAsgBCACQaiGwIAAELeAgIAAAAsCQAJAIABFDQAgCkUNAQsCQCAHQX9qIgcgAkkNACAHIAJBqIbAgAAQt4CAgAAACyABIAdqIApBAXQtAOGEwIAAOgAACyAHC0cBAX8jgICAgABBIGsiAySAgICAACADIAE2AhAgAyAANgIMIANBATsBHCADIAI2AhggAyADQQxqNgIUIANBFGoQkoCAgAAAC18CAX8BfiOAgICAAEEgayIDJICAgIAAIAMgATYCDCADIAA2AgggA0GRgICAAK1CIIYiBCADQQhqrYQ3AxggAyAEIANBDGqthDcDEEGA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"),c=>c.charCodeAt(0)))
 const w=new WebAssembly.Instance(mod).exports
 const obs=new Int32Array(w.memory.buffer,w.obs(),4096)
 history.forEach((o,i)=>obs.set([o[0],o[1],o[2]??-1],i*3))
 const keep=[],out=new Uint32Array(w.memory.buffer,w.out(),65536)
 for(let j=offset;j<4294967296;j+=stride*65536){
  const size=w.scan(history.length,Math.imul(j-b,inv),Math.min(65536,Math.ceil((4294967296-j)/stride)),Math.imul(stride,inv))
  for(let i=0;i<size;i++)keep.push(out[i])
 }
 states=Uint32Array.from(keep);exact=true
}
function scenarios(own,board,h,pool=states,prior=false){
 const bins=zero(20).map(()=>({count:0,f:zero(12)}))
 let seen=0
 for(let i=0;i<pool.length;i++){
  const x=next(pool[i]),y=next(x),a=x%6,b=y%5+ +(y%5>=a)
  if((h?b:a)!==own)continue
  seen++
  const c=h?a:b,z=next(y),bin=bins[(c- +(c>own))*4+z%4]
  bin.count++;bin.f[z%6]++;bin.f[6+next(z)%6]++
 }
 const worlds=[],joint=zero(9),res=zero(5)
 bins.forEach(({count,f},i)=>{
  if(!count)return
  const rest=deck.filter(c=>c!==own),other=rest.splice(i>>2,1)[0],b=rest[i%4]
  if(board!==6&&board!==b)return
  const key=rank(other)*3+rank(b)
  joint[key]+=count;res[i>>2]+=count
  worlds.push({d:h?[other,own,b]:[own,other,b],key,count,f:f.map(v=>v/count)})
 })
 const total=sum(joint)
 if(!prior&&!exact&&(seen<512||!total)){enumerate();return scenarios(own,board,h)}
 if(!total)return null
 const p=norm(joint),sorted=[...p].sort((a,b)=>b-a)
 const stats=[...p,...norm(res),+exact,Math.log2(total)/32,exact?1/total:0,sorted[0],sorted[0]-sorted[1],
 -sum(p.map(v=>v?v*Math.log2(v):0))/4,p[0]+p[4]+p[8],sum(p.filter((_,i)=>i%3===rank(own))),Math.min(1,history.length/64),+(board!==6)]
 return {worlds,stats,p}
}
function dice(own,board,h,path){
 const {worlds,stats,p}=scenarios(own,board,h)
 const old=previous&&scenarios(own,board,h,previous,true)
 const ctx=context(),cache=new Map(),root=tree[path],legal=root.l
 const chosen=worlds.findLast(w=>w.key===p.indexOf(max(p)))
 const queries=[]
 function pred(w,s){
  const c=w.d[1-h],b=tree[s].up?w.d[2]:6,key=c+':'+b+':'+s
  if(!cache.has(key))cache.set(key,predict(ctx,query(c,b,s)))
  return cache.get(key)
 }
 const distance=(a,b)=>sum(a.map((v,i)=>Math.abs(v-b[i])))/2
 let weights=norm(worlds.map(w=>w.count)),changes=[]
 for(let i=0;i<path.length;i++){
  const s=path.slice(0,i)
  if(tree[s].p===h)continue
  const updated=norm(worlds.map((w,j)=>{
   const out=pred(w,s)
   return weights[j]*Math.max(1e-8,out[5]*out[+path[i]]+(1-out[5])/tree[s].l.length)
  }))
  changes.push(distance(weights,updated));weights=updated
 }
 // Return EV, second moment, downside, perfect-information BR and minimax.
 function visit(w,s){
  const g=tree[s]
  if(!g.l.length){
   const r=payoff(w.d,h,s)
   return [r,r*r,Math.max(0,-r),r,r]
  }
  const mine=g.p===h
  let mix
  if(mine)mix=g.mix[own*7+(g.up?w.d[2]:6)][1]
  else{
   const out=pred(w,s)
   if(w===chosen)queries.push(out)
   mix=norm(out.slice(0,4))
  }
  const children=g.l.map(a=>visit(w,s+a))
  const avg=i=>sum(children.map((v,j)=>mix[g.l[j]]*v[i]))
  return [avg(0),avg(1),avg(2),mine?max(children.map(v=>v[3])):avg(3),
   (mine?Math.max:Math.min)(...children.map(v=>v[4]))]
 }
 const joint=zero(9),outcomeP=zero(3),future=zero(12)
 worlds.forEach((w,i)=>{
  w.mass=weights[i];joint[w.key]+=w.mass;outcomeP[1-outcome(w.d,h)]+=w.mass
  w.f.forEach((f,j)=>future[j]+=w.mass*f)
  w.v={}
  for(const a of legal)w.v[a]=visit(w,path+a)
  w.high=max(legal.map(a=>w.v[a][0]))
 })
 if(board!==6)future.fill(0,0,6)
 const top=joint.indexOf(max(joint)),wrong=worlds.filter(w=>w.key!==top)
 const mean=(fn,list=worlds)=>sum(list.map(w=>w.mass*fn(w)))
 const err=mean(()=>1,wrong)||1
 const vec=fn=>zero(4).map((_,a)=>legal.includes(a)?fn(a):0)
 const ev=vec(a=>mean(w=>w.v[a][0]))
 const extras=[...outcomeP,...joint,...future,1-sum(changes)/Math.max(1,changes.length),
  ...ev.map(v=>v/13),...vec(a=>Math.max(0,mean(w=>w.v[a][1])-ev[a]**2)/169),
  ...vec(a=>mean(w=>+(w.high-w.v[a][0]<1e-8))),
  ...vec(a=>mean(w=>w.high-w.v[a][0],wrong)/err/26),...vec(a=>mean(w=>w.v[a][2],wrong)/err/13),
  old?1-distance(p,old.p):-1]
 function after(s,reach){
  const g=tree[s]
  if(!g.l.length)return sum(reach.map(([w,m])=>m*payoff(w.d,h,s)))
  if(g.up&&!tree[s.slice(0,-1)].up){
   const groups=new Map()
   for(const pair of reach){
    const b=pair[0].d[2]
    if(!groups.has(b))groups.set(b,[])
    groups.get(b).push(pair)
   }
   if(groups.size>1)return sum([...groups.values()].map(group=>after(s,group)))
  }
  if(g.p===h)return max(g.l.map(a=>after(s+a,reach)))
  return sum(g.l.map(a=>after(s+a,reach.map(([w,m])=>[w,m*norm(pred(w,s).slice(0,4))[a]]))))
 }
 const bayes=vec(a=>after(path+a,worlds.map(w=>[w,w.mass])))
 const greedy=v=>norm(vec(a=>+(v[a]===max(legal.map(i=>v[i])))))
 const br=vec(a=>chosen.v[a][3]),mm=vec(a=>chosen.v[a][4]),[,,lcg]=root.mix[own*7+board]
 const cfr=root.mix[own*7+board][1],e1=greedy(br),e2=greedy(mm)
 const avg=zero(18).map((_,i)=>sum(queries.map(q=>q[i]))/Math.max(1,queries.length))
 const x=[...stats,...extras,...greedy(bayes),...bayes.map(v=>v/13),...avg,...query(own,board,path),
  ...e1,...e2,...cfr,...br.map(v=>v/13),...mm.map(v=>v/13),max(legal.map(a=>br[a]))/13,
  max(legal.map(a=>mm[a]))/13,+(e1.join()===e2.join()),max(cfr)].map(Math.fround)
 const q=linear('sel.correction.2',linear('sel.correction.0',x).map(silu)).map((v,i)=>v+bayes[i])
 const experts=[e1,e2,cfr,greedy(bayes),greedy(ev),greedy(ev.map((v,a)=>e2[a]?v:-Infinity)),lcg,...legal.map(a=>one(a,4))]
 const scores=experts.map(m=>sum(m.map((v,i)=>v*q[i])))
 return max(scores)-scores[3]>1e-6?experts[scores.indexOf(max(scores))]:experts[3]
}
const actions=['check','call','fold','raise'],cards=['SJ','HJ','SQ','HQ','SK','HK']
let name,draw,num,total,path,deal,h,foldRate,raiseRate,tilt,ended
function bot(){
 const g=tree[path],own=deal[h],b=g.up?deal[2]:6
 const [eq,cfr]=g.mix[own*7+b]
 const free=g.l.includes(0),raise=g.l.includes(3)?3:1
 const cost=Math.abs(g.c[0]-g.c[1]),odds=cost/(sum(g.c)+cost)
 function sample(p){
  let r=Math.random()*sum(p)
  for(const a of g.l)if((r-=p[a])<0)return a
  return g.l.at(-1)
 }
 switch(name){
  case 'DICE':return sample(dice(own,b,h,path))
  case 'random':return g.l[Math.floor(Math.random()*g.l.length)]
  case 'check_call':return free?0:1
  case 'check_fold':return free?0:2
  case 'always_raise':return raise
  case 'rank_pair':return rank(own)===(g.up?rank(b):2)?raise:free?0:2
  case 'pot_odds':return eq>.5?raise:free?0:eq>=odds?1:2
  case 'cfr_plus':return sample(cfr)
  case 'personality':{
   let p=Math.min(1,Math.max(0,eq+(free?0:(raiseRate-.55)*.32)))
   p+=(1-p)*.055
   const risk=.4*(1-p)*(1+sum(g.c)/12),t=.3*tilt
   const scores=[0,4*(p-odds)-risk+t,0,4*(p-.55)+Math.max(0,1-2*eq)+2*(foldRate-.35)-.8*Math.max(0,2*eq-1)-2*risk+3*t+(free?0:3*(p-odds))]
   return sample(scores.map((s,i)=>g.l.includes(i)?Math.exp(s/1.072):0))
  }
  default:throw Error('Unknown strategy')
 }
}
let buyIn=Infinity, cash, debt, fraction, overdue, result
function allowed(g){
 const cap=Math.min(cash,buyIn-total)
 const call=Math.max(...g.c)
 return g.l.filter(a=>{
  if(a===3)return call+(g.up?4:2)<=cap
  if(a===1)return call<=cap
  return true
 })
}
function account(){
 const g=tree[path]
 const available=cash-(ended?0:g.c[1-h])
 return {cash,available,debt,fraction,overdue,result,over:!!result,
  credit:Math.max(0,buyIn-debt),legal:allowed(g).map(a=>actions[a])}
}
function transfer(action,amount){
 const {available,credit}=account()
 const limit=action==='borrow'?credit:Math.min(debt,available)
 if(!Number.isSafeInteger(amount)||amount<1||amount>limit)throw Error('Invalid amount')
 const delta=action==='borrow'?amount:-amount
 cash+=delta
 debt+=delta
 if(debt<=buyIn)overdue=0
}
function settle(gain){
 cash+=gain
 if(!Number.isFinite(buyIn))return
 // Fractional interest compounds, but only whole chips are collectible.
 const interest=debt/200+fraction*1.005
 const whole=Math.floor(interest+1e-12)
 debt+=whole
 fraction=Math.max(0,interest-whole)
 overdue=debt>buyIn?overdue+1:0
 if(total>=buyIn)result='won'
 else if(overdue>=5&&cash<=debt-buyIn)result='forced'
}
function play(req){
 let action=req.action
 if(action!=='new'){
  if(action==='resign'&&ended&&(cash===0||result==='forced')&&result!=='won'){
   result='lost'
   return account()
  }
  if(result)throw Error('Match finished')
  if(action==='borrow'||action==='repay'){
   if(!Number.isFinite(buyIn))throw Error('Unlimited table')
   transfer(action,req.amount)
   return account()
  }
 }
 let forced=0
 if(action==='new'){
  if(req.buyIn!=null&&(!Number.isSafeInteger(req.buyIn)||req.buyIn<1||req.buyIn>Number.MAX_SAFE_INTEGER/2))throw Error('Invalid buy-in')
  buyIn=req.buyIn??Infinity
  cash=buyIn
  debt=fraction=overdue=0
  result=null
  name=req.name;num=total=0;ended=true;foldRate=raiseRate=.35;tilt=0
  draw=crypto.getRandomValues(new Uint32Array(1))[0]
  if(name==='DICE'){
   history=[];previous=null;exact=false;memory=[zero(256)];sessions=[zero(256),zero(256)]
   states=new Uint32Array(1<<20)
   for(let i=0;i<states.length;i+=16384)crypto.getRandomValues(states.subarray(i,i+16384))
  }
  action='deal'
 }
 if(action==='deal'){
  if(!ended||cash<1)throw Error('Cannot deal')
  if(overdue>=5){
   const minimum=debt-buyIn
   const maximum=Math.min(debt,cash-1)
   if(maximum<minimum){
    result='forced'
    return account()
   }
   if(!Number.isSafeInteger(req.amount)||req.amount<minimum||req.amount>maximum){
    return {...account(),payment:{minimum,maximum}}
   }
   forced=req.amount
   transfer('repay',forced)
  }
  h=1-num%2;num++;ended=false;path=''
  const rest=deck.slice()
  deal=[6,5].map(n=>rest.splice((draw=next(draw))%n,1)[0])
  deal.push(rest[next(draw)%4])
 }else{
  const a=actions.indexOf(action),g=tree[path]
  if(!allowed(g).includes(a)||g.p===h)throw Error('Illegal action')
  if(g.l.includes(2))foldRate+=.5*(+(a===2)-foldRate)
  if(allowed(g).includes(3))raiseRate+=.5*(+(a===3)-raiseRate)
  path+=a
 }
 while(tree[path].l.length&&tree[path].p===h){
  const options=allowed(tree[path])
  const choice=options.length===1?options[0]:bot()
  path+=options.includes(choice)?choice:options[0]
 }
 const g=tree[path],me=1-h,log=[],events=[]
 ended=!g.l.length
 const reveal=ended&&!path.endsWith('2')
 const gain=ended?payoff(deal,me,path):null
 for(let i=0;i<path.length;i++){
  const s=tree[path.slice(0,i)],a=+path[i]
  log.push([s.p===h?name:'You',actions[a]])
  if(!s.up&&tree[path.slice(0,i+1)].up)log.push(['Board',cards[deal[2]]])
  if(ended)events.push([1,...one(deal[h],6),...one(reveal?deal[me]:6,7),...one(s.up?deal[2]:6,7),...one(a,4),s.p^h,sum(s.c)/26,-gain/13])
 }
 if(ended){
  total+=gain
  settle(gain)
  if(g.up)draw=next(draw)
  if(name==='DICE'){
   const seen=deal.slice(0,g.up?3:2)
   if(!reveal)seen[me]=-1
   observe(seen);remember(events)
  }
  foldRate+=.1*(.35-foldRate);raiseRate+=.1*(.35-raiseRate);tilt=Math.min(1,.65*tilt+Math.max(0,gain)/8)
 }
 return {hand:num,first:h===1,you:cards[deal[me]],opponent:reveal?cards[deal[h]]:null,board:g.up?cards[deal[2]]:null,
 chips:[g.c[me],g.c[h]],log,gain,total,forced,...account()}
}
return play
}
