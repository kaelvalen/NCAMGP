const fs=require('fs');(async()=>{
const e=(await WebAssembly.instantiate(fs.readFileSync('nca.wasm'))).instance.exports,M=()=>new Float32Array(e.memory.buffer);
const rd=p=>{const b=fs.readFileSync(p);return new Float32Array(b.buffer,b.byteOffset,b.length/4)};
const w=rd('/tmp/w.bin');let o=0;for(const[n,k]of[['pW1',7168],['pB1',128],['pW2',8192],['pB2',64],['pW3',512],['pB3',8],['pK',72]]){M().set(w.subarray(o,o+k),e[n]()/4);o+=k}
const N=72*128,s=rd('/tmp/s.bin');M().set(s.subarray(0,4*N),e.pStatic()/4);M().set(s.subarray(4*N,5*N),e.pFire()/4);M().set(s.subarray(5*N,6*N),e.pFuel()/4);
const T=+process.argv[2],t=performance.now();for(let i=0;i<T;i++)e.step(72,128);console.log('ms/adim',((performance.now()-t)/T).toFixed(1));
const r=new Float32Array(2*N);r.set(M().subarray(e.pFire()/4,e.pFire()/4+N));r.set(M().subarray(e.pFuel()/4,e.pFuel()/4+N),N);fs.writeFileSync('/tmp/o.bin',Buffer.from(r.buffer))})()
