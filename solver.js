function solve(code,progress){
 const rules=code.match(/.../g).map(s=>'ABCDEZ'.indexOf(s[2])+8*Number(s[0])+16*(s[1]==='R'))
 const tape=new Uint8Array(2*spaceLimit+3)
 let pos=spaceLimit,min=pos,max=pos,state=0,ones=0,last=Date.now()
 for(let steps=1;steps<=stepLimit;steps++){
  const symbol=tape[pos],rule=rules[2*state+symbol]
  const next=pos+(rule&16?1:-1)
  const limit=steps>=stepLimit||Math.max(max,next)-Math.min(min,next)+1>=spaceLimit
  const out=controller[rule+32*symbol+64*(pos===min)+128*(pos===max)+256*(limit&&(rule&7)!==5)]
  if(((out>>5)&7)===4)return {steps,space:max-min+1,ones,result:'NON_HALT'}
  tape[pos]=(out>>4)&1
  ones+=tape[pos]-symbol
  pos+= (out&3)===1?1:-1
  min=Math.min(min,pos);max=Math.max(max,pos)
  state=rule&7
  if(state===5)return {steps,space:max-min+1,ones,result:'HALTED',bits:tape.slice(min,max+1).join(''),left:min-spaceLimit,head:pos-spaceLimit}
  if(!(steps%65536)&&Date.now()-last>100){last=Date.now();progress({steps,space:max-min+1,ones})}
 }
 throw Error('Limit')
}

