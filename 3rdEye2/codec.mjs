export async function load(bytes) {
  const {instance:{exports:w}} = await WebAssembly.instantiate(bytes)
  w.init()
  const raw=new Uint8Array(w.memory.buffer,w.raw(),32768)
  const text=new Uint8Array(w.memory.buffer,w.txt(),1600000)
  const marker=new TextEncoder().encode('} /* 3rdEye2 */\n')
  function encoder(){
    const buf=new Uint8Array(raw.length)
    let n=0, sent=false, done=false
    function flush(){
      raw.set(buf.subarray(0,n))
      const size=w.encode(n)
      n=0
      sent=true
      return text.slice(0,size)
    }
    return function* (data,final=false){
      if(done) throw Error('closed')
      done=final
      for(let i=0;i<data.length;){
        const count=Math.min(buf.length-n,data.length-i)
        buf.set(data.subarray(i,i+count),n)
        n+=count
        i+=count
        if(n===buf.length) yield flush()
      }
      if(final&&(n||!sent)) yield flush()
    }
  }
  function decoder(){
    const buf=new Uint8Array(text.length)
    let n=0,sent=false,done=false
    return function* (data,final=false){
      if(done) throw Error('closed')
      done=final
      for(let i=0;i<data.length;){
        const end=data.indexOf(10,i)
        const stop=end<0?data.length:end+1
        if(n+stop-i>buf.length) throw Error('oversize')
        buf.set(data.subarray(i,stop),n)
        n+=stop-i
        i=stop
        if(end>=0&&n>=marker.length&&buf[n-marker.length]===marker[0]&&
          marker.every((b,j)=>buf[n-marker.length+j]===b)){
          text.set(buf.subarray(0,n))
          const size=w.decode(n)
          if(size<0) throw Error('invalid frame')
          sent=true
          n=0
          yield raw.slice(0,size)
        }
      }
      if(final&&(n||!sent)) throw Error('incomplete')
    }
  }
  return {encoder,decoder,memory:w.memory}
}
