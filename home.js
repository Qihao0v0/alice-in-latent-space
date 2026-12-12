// Beethoven, Für Elise (WoO 59). MIDI pitches, one slot per sixteenth.
function elise(ac){
  const phrase=[76,75,76,75,76,71,74,72,69,0,0,60,64,69,71,0,0,64,68,71,72,0,0,64]
  const ending=[76,75,76,75,76,71,74,72,69,0,0,60,64,69,71,0,0,64,72,71,69,0,0,0]
  const bridge=[71,72,74,76,79,77,76,0,0,62,77,76,74,0,0,60,76,74,72,0,0,59,76,0,64,0,76,0,64,0,76,75]
  const melody=[...phrase,...ending,...phrase,...ending,...bridge,...phrase,...ending]
  const rate=24000,beat=4200
  const buffer=ac.createBuffer(1,beat*melody.length,rate)
  const data=buffer.getChannelData(0)
  function note(slot,pitch,volume){
    if(!pitch)return
    const w=2*Math.PI*440*2**((pitch-69)/12)
    for(let i=0;i<rate;i++){
      const t=i/rate
      const wave=Math.sin(w*t)+.24*Math.sin(2*w*t)+.09*Math.sin(3*w*t)
      data[(slot*beat+i)%data.length]+=volume*wave*Math.min(1,t*250)*Math.exp(-5*t)
    }
  }
  melody.forEach((pitch,i)=>note(i,pitch,.15))
  const a=[45,52,57],e=[40,52,56],c=[48,55,60]
  const arp=(start,chord)=>chord.forEach((p,i)=>note(start+i,p,.09))
  for(const start of [0,48,128]){
    [a,e,a].forEach((chord,i)=>arp(start+8+i*6,chord))
    ;[a,e,a].forEach((chord,i)=>arp(start+32+i*6,chord))
  }
  ;[c,[43,55,59],a,e].forEach((chord,i)=>arp(98+6*i,chord))
  return buffer
}
const music=document.getElementById('music')
let audio,score,player
music.onclick=()=>{
  if(player){player.stop();player.disconnect();player=null;music.textContent='OFF';return}
  audio??=new AudioContext()
  audio.resume()
  score??=elise(audio)
  player=audio.createBufferSource()
  player.buffer=score
  player.loop=true
  player.connect(audio.destination)
  player.start()
  music.textContent='ON'
}
