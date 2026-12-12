const fs=require('fs')
require('child_process').execFileSync('python',['-c',`
import zipfile,pickletools,json,pathlib
z=zipfile.ZipFile('Koko,Natsu/koko_last.pt')
d=z.read(z.namelist()[0])
v=[a for o,a,p in pickletools.genops(d) if p>5570 and o.name=='BINUNICODE'][1:4097]
assert v[0]=='<pad>' and len(v)==4096
pathlib.Path('four-vocab.tmp').write_text(json.dumps(v))
for i in range(3):pathlib.Path('four%d.tmp'%i).write_bytes(z.read('koko_ep04.pt/data/'+str(i)))
`])
const v=JSON.parse(fs.readFileSync('four-vocab.tmp'))
const [b,e,w]=[0,1,2].map(i=>new Float32Array(fs.readFileSync('four'+i+'.tmp').buffer))
const sig=x=>1/(1+Math.exp(-x))
function run(h,id){
 let x=e.subarray(id*256,id*256+256)
 for(let l=0;l<2;l++){
 let prev=h[l],y=new Float32Array(256),r,z
 for(let j=0;j<256;j++)for(let k=0;k<3;k++){
 let row=j+k*256,off=l*393216+row*256,a=w[786432+l*1536+row],c=w[787200+l*1536+row]
 for(let i=0;i<256;i++){a+=x[i]*w[off+i];c+=prev[i]*w[off+196608+i]}
 if(k===0)r=sig(a+c)
 if(k===1)z=sig(a+c)
 if(k===2)y[j]=z*prev[j]+(1-z)*Math.tanh(a+r*c)
 }
 x=h[l]=y
 }
 let scores=[]
 for(let j=4;j<4096;j++){
 let s=b[j];for(let i=0;i<256;i++)s+=x[i]*e[256*j+i]
 scores.push([j,s])
 }
 return scores.sort((a,b)=>b[1]-a[1])
}
let seed=824,lines=new Set()
while(lines.size<256){
 let h=[new Float32Array(256),new Float32Array(256)],scores=run(h,1),s=''
 for(const c of '旁白：'){scores=run(h,v.indexOf(c))}
 for(let i=0;i<32;i++){
 const top=scores.slice(0,12),p=top.map(t=>Math.exp((t[1]-top[0][1])/.94))
 let u=(seed=seed*16807%2147483647)/2147483647*p.reduce((a,b)=>a+b)
 const id=top.find((_,j)=>(u-=p[j])<=0)[0]
 if(v[id]==='\n')break
 s+=v[id];if(/[。?!]/.test(v[id]))break
 scores=run(h,id)
 }
 if(s.length>=7&&/[。?!]$/.test(s))lines.add(s)
 if(lines.size%16===0)fs.writeFileSync('carriers.js','const carriers='+JSON.stringify([...lines]))
}
