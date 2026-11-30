// whole app pipeline offline on lab scenes. dump: every view of every found coin. apply: decisions + scoring by condition.
require('/home/claude/coins-gh/gbt.js');require('/home/claude/coins-gh/refs.js');require('/home/claude/coins-gh/mlp.js');
const fs=require('fs');const {detectCoinsTTA}=require('/home/claude/coins-gh/detect.js');
const src=fs.readFileSync('/home/claude/coins-gh/worker.js','utf8');
const body0=src.slice(src.indexOf('const CLASSES'),src.indexOf('async function classify'))+src.slice(src.indexOf('function engraving'),src.indexOf('async function detectML'))+src.slice(src.indexOf('/* ---------- thorough mode'),src.indexOf('self.onmessage'));const body=process.env.GKT?body0.replace('pn < 0.85','pn < '+process.env.GKT).replace('if (edge && sure < 0.6) return false;',process.env.NOEDGE?'':'if (edge && sure < 0.6) return false;'):body0;
const [mode,D]=process.argv.slice(2);const man=JSON.parse(fs.readFileSync(D+'/manifest.json'));const Y=JSON.parse(fs.readFileSync(D+'/yolo.json'));
const P=mode==='apply'?JSON.parse(fs.readFileSync(D+'/'+(process.env.AVG||'avg.json'))):null;const SC=12/128*0;
(async()=>{const stats={},fails=[];const add=(k,f,v)=>{stats[k]=stats[k]||{coins:0,found:0,right:0,fake:0,scenes:0,perfect:0};stats[k][f]+=v};
for(const m of man){const [W,H]=fs.readFileSync(`${D}/s${m.id}.dim`,'utf8').split(' ').map(Number);const full=new Uint8ClampedArray(fs.readFileSync(`${D}/s${m.id}.raw`));
 const k=800/Math.max(W,H),tw=Math.round(W*k),th=Math.round(H*k),S=W/tw;
 const G0=new Function('classify',body+';return {fuse,refineHR,cropCoin};')(null);
 let r;const DET=mode==='apply'&&fs.existsSync(D+'/det.json')?(global.__DJ=global.__DJ||JSON.parse(fs.readFileSync(D+'/det.json'))):null;
 if(DET){r={coins:DET[m.id].map(c=>Object.assign({},c,process.env.NOBIY?{both:false,yoloOnly:true}:{})),ml:true}}
 else if(process.env.NOBI){r={coins:(Y[m.id]||[]).filter(c=>c.conf>=0.35).map(c=>Object.assign({},c,{both:true,cls:'S'})),ml:true}}
 else {r=detectCoinsTTA(full,W,H,tw,th,{});r=G0.fuse(r,{coins:(Y[m.id]||[]).map(c=>Object.assign({},c))},tw,th);}
 if(!DET)r.coins.forEach((c,q)=>{c._q=q;let X=c.x*S,Yc=c.y*S,R=c.r*S;try{const f=G0.refineHR(full,W,H,X,Yc,R);if(f&&f.n>=0.5&&Math.abs(f.r/R-1)<0.12){X=f.x;Yc=f.y;R=f.r}}catch{}
   c._R=R;c._X=X;c._Y=Yc;if(mode==='dump')[1,0.85,0.72,0.6].forEach((k,si)=>[0.94,1,1.06].forEach((sc,j)=>fs.writeFileSync(`${D}/v/${m.id}_${q}_${si}_${j}.rgb`,Buffer.from(G0.cropCoin(full,W,H,X,Yc,R*k*sc).buffer))));c._crop=new Uint8ClampedArray(1)});
 if(mode==='dump'){global.__det=global.__det||{};__det[m.id]=r.coins.map(c=>{const o=Object.assign({},c);delete o._crop;delete o._views;return o});continue;}
 if(process.env.DIAG){const G=m.GT.map(g=>({x:g.x/S,y:g.y/S,r:g.r/S}));let hit=0,yo=0,bi=0;const bb=r.coins;G.forEach(g=>{const c=bb.find(c=>Math.hypot(c.x-g.x,c.y-g.y)<g.r*0.6);if(c){hit++;if(c.both);else if(c.yoloOnly)yo++;else bi++}});global.__d=(global.__d||{gt:0,hit:0,yo:0,bi:0,cand:0});__d.gt+=G.length;__d.hit+=hit;__d.yo+=yo;__d.bi+=bi;__d.cand+=bb.length;}
 const gp=Object.fromEntries(r.coins.map(c=>[c._q,P[m.id+'_'+c._q]]));r.coins.forEach(c=>{const k=gp[c._q].k;if(k&&k!==1){c.r*=k;c._R*=k;c.reframed=k}});
 const F=new Function('classify','__P',body.replace(/async function multiView\(sess, coins\) \{/,'async function multiView(sess, coins) { return coins.map(c=>__P[c._q][sess]);')+';return {sizeCheck,engraving,doubtful,goldExpert,gatekeeper,silverExpert,blurExpert};')(null,gp);
 const st=global.__st=(global.__st||{});const n0=r.coins.length;const T=(k)=>{st[k]=(st[k]||0)+(prev-r.coins.length);prev=r.coins.length};let prev=n0;
 r.coins.forEach(c=>c._crop=new Uint8ClampedArray(1));r=F.engraving(r,r.coins.map(c=>gp[c._q].cls));T('engraving(x)');const E=process.env;if(E.BLUR&&!E.NOBLUR)r=await F.blurExpert('blur',r);if(!E.NOSIL)r=await F.silverExpert('silver',r);if(!E.NOGOLD)r=await F.goldExpert('gold',r);if(!E.NOREAL)r=await F.gatekeeper('real',r);T('gatekeeper');if(!E.NODOUBT)r=F.doubtful(r,tw,th);T('doubtful');if(!E.NOSIZE)r=F.sizeCheck(r);T('sizeCheck');
 const G=m.GT.map(g=>({x:g.x/S,y:g.y/S,r:g.r/S,d:g.d}));const used=new Set();let right=0,fake=0;
 for(const c of r.coins){let bi=-1,bd=1e9;G.forEach((g,i)=>{if(used.has(i))return;const dd=Math.hypot(c.x-g.x,c.y-g.y);if(dd<g.r*0.6&&dd<bd){bd=dd;bi=i}});
  if(bi<0){fake++;fails.push({id:m.id,q:c._q,kind:'fake',said:c.d});continue}used.add(bi);if(c.d===G[bi].d)right++;else fails.push({id:m.id,q:c._q,kind:'wrong',truth:G[bi].d,said:c.d,R:c._R})}
 G.forEach((g,i)=>{if(!used.has(i))fails.push({id:m.id,kind:'missed',truth:g.d,x:g.x*S,y:g.y*S,r:g.r*S})});
 const perfect=(right===G.length&&fake===0)?1:0;
 for(const key of ['ALL','bg:'+m.cond.bg,'light:'+m.cond.light,'dist:'+m.cond.dist,'blur:'+m.cond.blur,'tilt:'+m.cond.tilt]){add(key,'coins',G.length);add(key,'found',used.size);add(key,'right',right);add(key,'fake',fake);add(key,'scenes',1);add(key,'perfect',perfect)}}
if(process.env.DIAG)console.log('removed by',JSON.stringify(global.__st));if(process.env.DIAG)console.log('DIAG candidates before filters:',JSON.stringify(global.__d));if(mode==='dump')fs.writeFileSync(D+'/det.json',JSON.stringify(global.__det||{}));if(mode==='apply'){const rows=Object.entries(stats).sort();for(const [k,s] of rows)console.log(k.padEnd(16),`scenes ${String(s.scenes).padStart(3)}  found ${(100*s.found/s.coins).toFixed(0).padStart(3)}%  right type ${(100*s.right/Math.max(1,s.found)).toFixed(0).padStart(3)}%  fake ${String(s.fake).padStart(3)}  perfect scenes ${(100*s.perfect/s.scenes).toFixed(0)}%`);
 fs.writeFileSync(D+'/fails.json',JSON.stringify(fails));const c={};fails.forEach(f=>{const k=f.kind+(f.truth?' '+f.truth+'→'+(f.said||''):' '+(f.said||''));c[k]=(c[k]||0)+1});console.log('failures:',JSON.stringify(Object.entries(c).sort((a,b)=>b[1]-a[1]).slice(0,15)))}})();
