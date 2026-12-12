function koko([v,packed]){
const weights=new Float32Array(Uint8Array.from(atob(packed),c=>c.charCodeAt(0)).buffer)
const b=weights.subarray(0,4096),e=weights.subarray(4096,1052672),w=weights.subarray(1052672)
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
 const top=[]
 for(let j=4;j<4096;j++){
  let s=b[j]
  for(let i=0;i<256;i++)s+=x[i]*e[256*j+i]
  if(top.length===64&&s<=top[0].s)continue
  if(top.length===64)top.shift()
  let i=top.length
  while(i&&top[i-1].s>s)i--
  top.splice(i,0,{id:j,s})
 }
 // Huffman tree for the current conditional distribution.
 for(const t of top)t.s=Math.exp(t.s-top[63].s)
 while(top.length>1){
  const left=top.shift(),right=top.shift(),s=left.s+right.s
  let i=0
  while(i<top.length&&top[i].s<=s)i++
  top.splice(i,0,{left,right,s})
 }
 return top[0]
}
function codec(seed,bytes,text,emit){
 const h=[new Float32Array(256),new Float32Array(256)]
 let id=1,bit=0,chunk='',chars=0
 for(const c of '旁白：'){run(h,id);id=v.indexOf(c)}
 function mask(){
  seed=(Math.imul(seed,1664525)+1013904223)>>>0
  return seed>>>31
 }
 function find(node,target,path=''){
  if(node.id)return node.id===target?path:null
  return find(node.left,target,path+'0')??find(node.right,target,path+'1')
 }
 const input=text==null?null:Array.from(text)
 while(bit<2560){
  let node=run(h,id)
  if(input){
   id=v.indexOf(input[chars])
   const path=find(node,id)
   if(!path)throw Error('Invalid carrier')
   for(const c of path){
    if(bit===2560)break
    bytes[bit>>3]|=(Number(c)^mask())<<(bit%8)
    bit++
   }
  }else{
   while(!node.id){
    const digit=((bytes[bit>>3]>>(bit%8))&1)^mask()
    node=digit?node.right:node.left
    bit++
   }
   id=node.id
   chunk+=v[id]
   if(chars%20===19||bit>=2560){emit(chunk);chunk=''}
  }
  chars++
 }
 return bytes
}
return {
 encode:(seed,x,emit)=>codec(seed,new Uint8Array(x.buffer,x.byteOffset,320),null,emit),
 decode:(seed,text)=>new Float32Array(codec(seed,new Uint8Array(320),text).buffer)
}
}
