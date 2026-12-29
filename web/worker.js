let vm,mode;
function binary(b){if(Uint8Array.fromBase64)return Uint8Array.fromBase64(b);const str=atob(b),a=new Uint8Array(str.length);for(let i=0;i<str.length;i++)a[i]=str.charCodeAt(i);return a}
async function init({code,model}){
 const t=performance.now(), mod=await WebAssembly.compile(binary(code));
 const wasi={};for(const a of WebAssembly.Module.imports(mod))if(a.module==='wasi_snapshot_preview1')wasi[a.name]=()=>{throw Error(a.name)};
 wasi.random_get=(p,n)=>{crypto.getRandomValues(new Uint8Array(vm.memory.buffer,p,n));return 0};
 const imp={env:{clockMS:()=>performance.now(),fail:p=>{
  const s=new Uint8Array(vm.memory.buffer,p,100);
  throw Error(new TextDecoder().decode(s.subarray(0,s.indexOf(0))))}},wasi_snapshot_preview1:wasi};
 vm=(await WebAssembly.instantiate(mod,imp)).exports;vm._initialize();
 let buf=binary(model);
 const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',buf))].map(b=>b.toString(16).padStart(2,'0')).join('');
 if(digest!=='8e74eaec2f4bc29740e75d79397170ce31d888a0af2cd716a15f27872742af81')throw Error('模型校验失败');
 let [, , n,raw]=new Uint32Array(buf.buffer,0,4);
 let stream=new Blob([buf.slice(16,16+n)]).stream().pipeThrough(new DecompressionStream('deflate'));
 let dict=new Uint8Array(await new Response(stream).arrayBuffer());
 if(dict.length!==raw)throw Error('词典校验失败');
 let addr=vm.prepare(buf.length,raw);
 new Uint8Array(vm.memory.buffer,addr,buf.length).set(buf);
 new Uint8Array(vm.memory.buffer,vm.lexptr(),raw).set(dict);
 vm.init();return {load:performance.now()-t};
}
function synth(text,style){
 const t=performance.now(), b=new TextEncoder().encode(text);
 if(!b.length||b.length>=1023)throw Error('请使用简短中文。');
 const dst=new Uint8Array(vm.memory.buffer,vm.textbuf(),1024);dst.set(b);dst[b.length]=0;
 const n=vm.run(style),total=performance.now()-t,first=vm.first();
 const x=new Float32Array(vm.memory.buffer,vm.samples(),n);
 const wav=new ArrayBuffer(44+n*2),d=new DataView(wav);
 function put(i,s){for(let j=0;j<s.length;j++)d.setUint8(i+j,s.charCodeAt(j))}
 put(0,'RIFF');d.setUint32(4,n*2+36,true);put(8,'WAVEfmt ');d.setUint32(16,16,true);d.setUint16(20,1,true);d.setUint16(22,1,true);d.setUint32(24,24000,true);d.setUint32(28,48000,true);d.setUint16(32,2,true);d.setUint16(34,16,true);put(36,'data');d.setUint32(40,n*2,true);
 let pk=0;for(let a of x)pk=Math.max(pk,Math.abs(a));
 if(!(pk>0.001&&Number.isFinite(pk)))throw Error('波形异常');
 const gain=32767*Math.min(1,0.95/pk);
 for(let i=0;i<n;i++)d.setInt16(44+i*2,Math.round(gain*x[i]),true);
 return {n,first,total,wav,pk};
}
onmessage=async({data})=>{
 try{
 if(data.code)postMessage(await init(data));
 else{const v=synth(data.text,data.style);postMessage(v,[v.wav]);}
 }catch(e){postMessage({error:e.message})}
}
