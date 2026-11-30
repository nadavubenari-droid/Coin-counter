// what fooled the system, with the right answer: close-ups of missed and misread coins -> training data
const fs=require('fs');const src=fs.readFileSync('/home/claude/coins-gh/worker.js','utf8');const cropCoin=new Function(src.slice(src.indexOf('const CROP = 128'),src.indexOf('async function classify'))+';return cropCoin;')();
const D=process.argv[2],tag=process.argv[3];const man=Object.fromEntries(JSON.parse(fs.readFileSync(D+'/manifest.json')).map(m=>[m.id,m]));
const fails=JSON.parse(fs.readFileSync(D+'/fails.json'));let n=0;const cache={};
for(const f of fails){ if(f.kind==='fake')continue; const m=man[f.id];
 // the true coin: nearest GT to the failure
 let g; if(f.kind==='missed') g={x:f.x,y:f.y,r:f.r,d:f.truth}; else { const c=f; g=m.GT.map(G=>G).sort((a,b)=>0)[0]; }
 if(f.kind==='wrong'){ // locate via the dumped coin index: use the coin's crop at the chosen scale
   const p=`${D}/v/${f.id}_${f.q}_0_1.rgb`; if(!fs.existsSync(p)) continue; fs.writeFileSync(`/tmp/mine/${f.truth}__lab${tag}_${f.id}_${f.q}_w.rgb`,fs.readFileSync(p)); n++; continue; }
 const key=f.id; if(!cache[key]){const [W,H]=fs.readFileSync(`${D}/s${f.id}.dim`,'utf8').split(' ').map(Number);cache[key]={W,H,full:new Uint8ClampedArray(fs.readFileSync(`${D}/s${f.id}.raw`))}}
 const {W,H,full}=cache[key];[0.95,1,1.05].forEach((s,j)=>{fs.writeFileSync(`/tmp/mine/${g.d}__lab${tag}_${f.id}_${Math.round(g.x)}_${j}.rgb`,Buffer.from(cropCoin(full,W,H,g.x,g.y,g.r*s).buffer));n++});}
console.log('mined',n);
