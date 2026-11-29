const fs=require('fs');delete globalThis.COIN_REFS;const {detectCoins}=require('/home/claude/coins-gh/detect.js');
const out=[];const P='/home/claude/proto/';
function run(f,labeler){const [w,h]=fs.readFileSync(f+'.dim','utf8').split(' ').map(Number);
 const r=detectCoins(new Uint8Array(fs.readFileSync(f+'.raw')),w,h,{wantDesc:true});let n=0;
 for(const c of r.coins){const d=labeler(c);if(!d||!c.desc)continue;const b=Buffer.alloc(c.desc.length);c.desc.forEach((v,i)=>b.writeInt8(Math.max(-127,Math.min(127,Math.round(v*32))),i));out.push([d,b.toString('base64')]);n++}
 console.error(f,n)}
run(P+'back.jpg',c=>{const row=c.y<200?0:c.y<400?1:2;return [['0.1','2'],['0.5','5'],['1','10']][row][c.x<400?0:1]});
run(P+'real.jpg',c=>c.d);
const gt=JSON.parse(fs.readFileSync('gt.json'));
for(const n of Object.keys(gt)){run(n+'.jpg',c=>{let b=null,bd=1e9;for(const g of gt[n]){const d=Math.hypot(c.x-g.x,c.y-g.y);if(d<g.r*0.5&&d<bd){bd=d;b=g.d}}return b})}
fs.writeFileSync('/home/claude/coins-gh/refs.js','/* engraving references (both faces of every current coin), polar relief descriptors */\n(typeof self !== "undefined" ? self : globalThis).COIN_REFS = '+JSON.stringify(out)+';\n');
const cnt={};out.forEach(o=>cnt[o[0]]=(cnt[o[0]]||0)+1);console.error(JSON.stringify(cnt));
