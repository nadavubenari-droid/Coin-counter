require('/home/claude/coins-gh/refs.js');const fs=require('fs');const {detectCoins}=require('/home/claude/coins-gh/detect.js');
const out={};for(const p of process.argv.slice(3)){const f='/home/claude/real20/'+p+'.jpg';const [w,h]=fs.readFileSync(f+'.dim','utf8').split(' ').map(Number);
const r=detectCoins(new Uint8Array(fs.readFileSync(f+'.raw')),w,h,{candidates:true});out[p]={w,h,c:r.candidates.map(c=>[c.x,c.y,c.r,...c.f])};console.error(p,r.candidates.length)}
fs.writeFileSync(process.argv[2],JSON.stringify(out));
