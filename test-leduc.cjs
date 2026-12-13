const fs=require('fs'),assert=require('assert')
eval(['leduc-data.js','leduc.js'].map(f=>fs.readFileSync(f,'utf8')).join('\n')+`
const play=leducEngine(packedDice,tree)
for(const name of ['random','check_call','check_fold','always_raise','rank_pair','pot_odds','personality','cfr_plus','DICE']){
 let total=0
 for(let i=0;i<(name==='DICE'?6:50);i++){
 let t=Date.now(),d=play({name,action:i?'deal':'new'})
 while(d.legal.length){
 assert(!d.opponent)
 d=play({action:d.legal[i%3===1?d.legal.length-1:0]})
 }
 total+=d.gain;assert.equal(total,d.total)
 if(name==='DICE')console.log(i,Date.now()-t,d.log)
 }
 console.log(name,'pass')
}`)
