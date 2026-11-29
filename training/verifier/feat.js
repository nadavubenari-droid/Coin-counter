require('/home/claude/coins-gh/refs.js');const fs=require('fs');const {detectCoins}=require('/home/claude/coins-gh/detect.js');
const list=JSON.parse(fs.readFileSync(process.argv[2]));const out=[];
for(const it of list){const raw=new Uint8Array(fs.readFileSync(it.raw));const r=detectCoins(raw,it.w,it.h,{candidates:true});out.push({name:it.name,w:it.w,h:it.h,c:(r.candidates||[]).map(c=>[c.x,c.y,c.r,...c.f.map(v=>+v.toFixed(4))])});}
fs.writeFileSync(process.argv[3],JSON.stringify(out));
