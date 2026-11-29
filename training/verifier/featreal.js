require('/home/claude/coins-gh/refs.js');const fs=require('fs');const {detectCoins}=require('/home/claude/coins-gh/detect.js');
const out={};for(const p of ['p1','p2','p3','p4','p5','p6','p7']){const f='/home/claude/real7/'+p+'.jpg';const [w,h]=fs.readFileSync(f+'.dim','utf8').split(' ').map(Number);
const r=detectCoins(new Uint8Array(fs.readFileSync(f+'.raw')),w,h,{candidates:true});out[p]={w,h,c:r.candidates.map(c=>[c.x,c.y,c.r,...c.f])};console.error(p,r.candidates.length)}
fs.writeFileSync('realcand.json',JSON.stringify(out));
