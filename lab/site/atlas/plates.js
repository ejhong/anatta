// Illustrations for the essays. Coordinates are seeded and carry no measurements.
(()=>{
const tau=2*Math.PI, {sin,cos,abs,PI}=Math;
function paper(canvas,w,h,seed=58591){
 const ctx=canvas.getContext("2d");
 canvas.width=w; canvas.height=h;
 function rand(){ seed=(1664525*seed+1013904223)>>>0; return seed/4294967296; }
 function blur(){return rand()+rand()+rand()-1.5}
 function dot(x,y,r,c){
   ctx.beginPath();ctx.arc(x,y,r,0,tau);ctx.fillStyle=c;ctx.fill()
 }
 function line(pts,col,width=1,fill=false){
   ctx.beginPath();
   for(const [x,y] of pts)ctx.lineTo(x,y);
   if(fill){ctx.closePath();ctx.fillStyle=col;ctx.fill()}
   else {ctx.strokeStyle=col;ctx.lineWidth=width;ctx.stroke()}
 }
 function ring(x,y,r,col,l=1,q=1,a=0){
   ctx.strokeStyle=col;ctx.lineWidth=l;ctx.beginPath();ctx.ellipse(x,y,r,r*q,a,0,tau);ctx.stroke()
 }
 function wash(x,y,r,c){
   const g=ctx.createRadialGradient(x,y,0,x,y,r);
   g.addColorStop(0,c);g.addColorStop(1,c.slice(0,7)+'00');
   ctx.fillStyle=g;ctx.fillRect(x-r,y-r,2*r,2*r)
 }
 function gleam(x,y,r,col){dot(x,y,r*.24,col);line([[x-r,y],[x-r*.16,y-r*.13],[x,y-r*1.47],[x+r*.12,y-r*.17],[x+r,y],[x+r*.13,y+r*.15],[x,y+1.47*r],[x-r*.13,y+r*.17]],col,1,true)}
 function tooth(power=13){
   const img=ctx.getImageData(0,0,w,h), a=img.data;
   for(let i=0;i<a.length;i+=4){
     const q=(rand()+rand()-1)*power;
     a[i]+=q;a[i+1]+=q;a[i+2]+=q;
   }
   ctx.putImageData(img,0,0);
 }
 return {ctx,rand,blur,dot,line,ring,wash,gleam,tooth}
}

function landscape(canvas){
 const theme=canvas.dataset.scene;
 const dark=theme==='philosophy'||theme==='map';
 const small=canvas.clientWidth<=740, w=small?960:2200;
 const h=Math.round(w*canvas.clientHeight/canvas.clientWidth);
 const {ctx,rand,blur,dot,line,ring,wash,gleam,tooth}=paper(canvas,w,h);
 const compact=canvas.classList.contains("mini");
 const water=Math.floor(h*(small?.851:.737));
 const x=w*(small?.56:.751), y=h*(small?.704:compact?.419:.429);
 const R=Math.min(w*(small?.128:.084),h*.176);
 const bg=ctx.createLinearGradient(0,0,0,water);
 const colors=theme==="map"?['#0b1429','#1c2c4e','#776683','#e29165']:
  dark?['#071725','#13374a','#43717d','#c2afa1']:theme==='self'?
  ['#f8f1e2','#fae3c2','#e3af71','#e09762']:['#f7f4e8','#ecede1','#b7d1cb','#88b5b0'];
 [0,.5,.86,1].forEach((n,i)=>bg.addColorStop(n,colors[i]));
 ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
 if(!small){
  const g=ctx.createLinearGradient(0,0,w*.72,0);
  g.addColorStop(0,dark?colors[0]+'ff':'#f6f1e6');
  g.addColorStop(.55,dark?colors[0]+'d8':'#f6f1e6dc');
  g.addColorStop(1,colors[0]+'00');
  ctx.fillStyle=g;ctx.fillRect(0,0,w,water)
 }
 if(dark){
   for(let n=0;n<1800;n++){
     let px=w*rand(),py=water*rand();
     if(px<w*.51&&(!small||py<h*.47)&&rand()<.94)continue;
     dot(px,py,rand()**5*1.6+.24,rand()<.83?'#e3faff89':'#ffc27ac7')
   }
   for(let i=0;i<8000;i++){
     const a=blur()*w*.24,b=blur();
     dot(x+a,y-a*.55+R*(b-.28),rand()*1.4,'#ffecbd40')
   }
 }
 const warm=dark?'#ffce8a':'#915338';
 ctx.save();ctx.translate(x,y);
 const outer=small?1.63:2.24;
 for(let i=0;i<4;i++){
   if(i===2)ctx.setLineDash([1.4,6]);
   const r=R*(i===3?outer:1.13+i*.26);
   ring(0,0,r,warm+'6a',1.25);ctx.setLineDash([]);
   for(let j=0;j<7;j++){let a=rand()*tau;dot(cos(a)*r,sin(a)*r,rand()*3+.8,warm+'ac')}
 }
 if(theme==='map'){
   const r=R*1.05;
   for(const z of [-1,1]){
     const px=z*r*.95, py=-z*r*.36;
     wash(px,py,r*1.7,z>0?'#e68b4459':'#51ced451');
     for(let i=0;i<30;i++){
       ring(px,py,r*(.92+.07*sin(i*.2)),z>0?'#ffd39f50':'#a0efe74f',.86,.025+i*.032,i*.216)
     }
     for(let k=0;k<860;k++){
       const t=k*.63,a=k/860*PI;
       dot(px+r*cos(t)*sin(a),py+r*cos(a),.6+rand()*1.6,z>0?'#ffe0abdb':'#aefff2de')
     }
   }
   for(let k=0;k<12;k++){
     const t=k*tau/12;
     let a=[-.95*r+r*cos(t)*.76,.36*r+r*sin(t)*.77],b=[.95*r+r*cos(t+.83)*.76,-.36*r+r*sin(t+.83)*.77];
     line([a,b],'#fff5ba63',1.4);gleam(...a,5+rand()*6,'#ffe6bf');gleam(...b,5+rand()*6,'#ffe6bf')
   }
 }else if(theme==='self'){
   // One wheel, each spoke made of two offset leaves.
   wash(0,0,2.1*R,"#ffeed6ba");
   dot(0,0,R*1.055,'#ae4925');ring(0,0,R*1.015,"#ffe3a2",2);
   ring(0,0,R*.96,"#ffce8a",1.4);
   for(let j=0;j<20;j++){
     ctx.rotate(PI/10);
     for(let i=1;i<=9;i++)ring(R*.505,0,R*.433,'#ffefa4c0',.94,i*.036);
     dot(.98*R,0,2.2,'#fff2bc');
   }
   dot(0,0,R*.098,"#ffd797");
   for(let n=0;n<3200;n++){
     const a=blur()*2,d=R*(.7+rand()*.69), b=a*1.6;
     dot(d*cos(b),d*sin(b),.3+rand(),warm+'55')
   }
 }else{
   const moon=theme==='philosophy';
   wash(0,0,2.25*R,moon?'#f9c77048':'#fff6cdb0');
   wash(0,0,1.4*R,moon?'#fbeaaf55':'#fff4d596');
   dot(0,0,R*.81,moon?'#ffe6b1':'#f8f4da');
   if(moon){
     // Pale lunar maria with a soft rim, small crater rays and granular highlands.
     ctx.save();
     ctx.beginPath();ctx.arc(0,0,R*.805,0,tau);ctx.clip();
     const maria=[[-.46,-.1,.28],[-.23,.16,.18],[-.26,-.37,.2],[.16,-.25,.18],
       [.37,-.04,.16],[.44,.13,.15],[.17,.19,.11],[.64,-.27,.092],[-.58,.32,.1]];
     for(const [u,v,d] of maria){
       for(let j=0;j<630;j++){
         let t=rand()*tau,r=Math.sqrt(rand())*d*(.87+sin(4*t+v*10)*.14+sin(8*t)*.1+blur()*.27);
         dot(R*(u+r*cos(t)),R*(v+r*sin(t)),R*d*rand()*.29,'#9a6d4707')
       }
     }
     for(let i=0;i<2080;i++){
       let b=blur()*.78,d=blur()*.78,r=rand()**5*.028+.003;
       ring(R*b,R*d,R*r,'#ae794316',.7);
       dot(R*(b-.2*r),R*(d-.2*r),R*r*.8,'#fffae542')
     }
     for(const [u,v] of [[-.14,.53],[-.39,-.042],[.35,.31]]){
       for(let i=0;i<74;i++){
         const a=rand()*tau,r=R*(.04+rand()**4*.45);
         line([[R*u,R*v],[R*u+r*cos(a),R*v+r*sin(a)]],'#fffbe641',rand()*1.7)
       }
       dot(R*u,R*v,.025*R,'#fff9dc')
     }
     wash(-.22*R,-.5*R,1.41*R,'#fffcdf66');ctx.restore()
   }else{
     // A navigator's compass rose in the morning light.
     ring(0,0,.76*R,'#bd713d',1.2);
     for(let j=0;j<120;j++){
       const a=j*tau/120;
       line([[.76*R*cos(a),.76*R*sin(a)],[(j%5?.73:.69)*R*cos(a),(j%5?.73:.69)*R*sin(a)]],'#bd713d',1.25);
     }
     for(let j=0;j<16;j++){
       ctx.save();ctx.rotate(j*PI/8);
       const r=R*(j%2?.34:j%4?.54:.91);
       line([[0,-r],[.095*R,-.21*R],[0,0],[-.095*R,-.21*R]],'#e4b074',1,true);
       line([[0,-r],[0,0],[-.095*R,-.21*R]],j%4?'#a84121':'#184746',1,true);
       ctx.restore();
     }
     dot(0,0,.104*R,'#f3d294');dot(0,0,.06*R,'#b3502d');
   }
   ring(0,0,R*.83,'#ffeac2b8',1.2);
   if(moon){
     for(let j=0;j<190;j++){
       const a=tau*j/190;
       line([[R*.91*cos(a),R*.91*sin(a)],[R*(j%5?.93:1.02)*cos(a),R*(j%5?.93:1.02)*sin(a)]],'#feebbc77')
     }
     line([[0,-R*2],[0,-R*1.09]],warm+'85');
     gleam(0,-R*1.39,12,warm);
     ring(0,0,R*2.3,'#fce5aa8a',1,.53,-.56);
     for(const [a,b] of [[1.29,.24],[-1.47,-.75],[-1.98,.34],[1.63,-1.54]])gleam(R*a,R*b,9,warm)
   }
 }
 ctx.restore();
 const atmos=dark?['#456071','#2b4c5d','#1b3747','#0e2433']:theme==='self'?
 ['#d8a271','#bc754c','#884336','#472f2a']:['#91b4a8','#709a8e','#387471','#154d50'];
 function range(j,base,high){
   let pts=[], d=rand()*10;
   for(let i=0;i<=w;i++){
     const t=i/w;
     let n=0;
     for(let k=0;k<9;k++)n+=sin((t*(9+j)+d)*2**k+4*k)/1.84**k;
     const lift=Math.min(1,abs(i-x)/R*.61);
     const front=small?1:(.22+.78*Math.min(1,Math.max(0,t-.38)*4.1));
     const fall=high*(.32+n*.26+.65*lift)*front;
     pts.push([i,base-fall+blur()*(1.4+j)]);
   }
   const ink=atmos[j];
   line([...pts,[w,base],[0,base]],ink,1,true);
   for(let i=0;i<w;i++){
     let py=pts[i][1];
     if(j>=2&&rand()<.6&&py<base)line([[i-2,py+2],[i,py-rand()*j*5],[i+1,py+1]],ink,1,true);
     if(py>base)continue;
     ctx.fillStyle=dark?'#ffe3ae0d':'#fff5ca1a';
     for(let k=0;k<5;k++){ctx.fillRect(i,py+rand()**2*(base-py),1.5,rand()*6)}
   }
 }
 for(let i=0;i<4;i++)range(i,water,R*[.88,.67,.43,.21][i]);
 // Sample the actual skyline, vertically compressed, with horizontal wave displacement.
 const depth=h-water;ctx.fillStyle=dark?'#0c2636':'#ab9e84';ctx.fillRect(0,water,w,depth);
 const glint=ctx.createLinearGradient(0,water,0,h);
 glint.addColorStop(0,'#15344641');glint.addColorStop(1,dark?'#061926bc':'#21434793');
 for(let j=0;j<depth;j++){
   const p=j/depth,dy=Math.min(water-1,Math.max(1,Math.floor((water-y+R*1.64)*p+blur()*p*22)));
   ctx.drawImage(canvas,0,water-dy,w,1,blur()*R*.29*(p+.05),water+j,w,1)
 }
 ctx.fillStyle=glint;ctx.fillRect(0,water,w,depth);
 for(let i=0;i<6500;i++){
    const p=rand();ctx.fillStyle=rand()<.62?'#f9d18e36':'#10354759';
    ctx.fillRect(rand()*w,water+depth*p,rand()*46,.4+rand()*1.7)
 }
 for(let i=0;i<1650;i++){
   let p=rand();
   ctx.fillStyle=dark?"#ffe2ae70":"#ffe6bf65";
   ctx.fillRect(x+R*blur()*(p+.35),water+depth*p,rndWidth(p),1+rand());
 }
 function rndWidth(t){return rand()*(7+27*t)}
 // A dark headland with fine pine silhouettes.
 const shore=dark?'#061826':theme==='self'?'#312a27':'#0e3737';
 for(let side=0;side<2;side++){
   ctx.save();
   if(side){ctx.translate(w,0);ctx.scale(-1,1)}
   let ledge=side?.109:(small?.34:.53);
   const n=Math.ceil(w*ledge),base=water+depth*(side?.5:.61),points=[];
   for(let i=0;i<n;i++){
     const t=i/n,d=(1-t);
     const room=side||small?1:.44;
     let py=base-room*depth*(.86*d+sin(t*19)*.13*d+sin(t*6)*.34*d)+blur()*4;
     points.push([i,py]);
     if(rand()<.27){
       const ht=Math.max(1,rand()**2*d**1.7*R*.72*room);
       line([[i-ht*.12,py+8],[i,py-ht],[i+ht*.12,py+8]],shore,1,true);
       for(let q=0;q<ht;q+=4)line([[i,py-ht+q],[i+blur()*q*.22,py-ht+q*1.1]],shore,1.5);
     }
   }
   line([...points,[0,base]],shore,1,true);
   ctx.restore();
 }
 const sx=x-R*.66,sy=water+depth*.665;
 ctx.save();ctx.translate(sx,sy);ctx.scale(R/147,R/147);
 line([[-45,-6],[-33,1],[27,1],[44,-7],[28,-4],[-32,-4]],shore,1,true);
 if(dark){
   dot(-6,-21,3.5,shore);line([[-10,-18],[-3,-18],[3,-4],[-15,-4]],shore,1,true);
   line([[-17,-17],[28,5]],shore,1.9);
   wash(20,-10,21,'#ff981a9e');dot(20,-9,3.9,'#ffda7e')
 }else{
   line([[0,0],[0,-58]],shore,2);
   line([[3,-53],[23,-12],[3,-8]],'#fff3d5',1,true);
   line([[-3,-41],[-17,-14],[-3,-9]],'#e47543',1,true)
 }
 ctx.restore();tooth(dark?15:13)
}

function scaleArt(i,canvas=document.getElementById("scope-art")){
 const {ctx,line,rand,blur,dot,ring,wash}=paper(canvas,940,850);
 ctx.translate(470,425);
 const gold='#f5bc7d',milk='#fff1cb';
 for(let r of [185,259,346,357])ring(0,0,r,'#ffdb9650',1.1);
 wash(0,0,360,'#7297893b');
 for(let j=0;j<140;j++){
   ctx.rotate(tau/140);
   line([[346,0],[j%5?351:357,0]],'#ffe5b494',1.6)
 }
 for(let j=0;j<500;j++){
   const a=tau*rand(),r=rand()*364;
   dot(cos(a)*r,sin(a)*r,rand()*1.5,'#ffdec088')
 }
 if(i===0){
   // Seated figure
   const face=new Path2D("M-45 -126 C-122 -193 -46 -282 26 -249 Q69 -236 67 -196 L81 -173 L68 -169 Q69 -137 49 -142 L46 -116 C96 -103 101 -80 111 -15 L149 66 Q264 57 250 136 Q246 179 159 181 L-178 181 Q-267 177 -253 108 Q-244 68 -154 65 Q-119 28 -112 -34 Q-110 -109 -54 -118 Z");
   ctx.fillStyle='#123338';ctx.fill(face);ctx.strokeStyle=milk;ctx.lineWidth=3;ctx.stroke(face);
   ctx.save();ctx.clip(face);
   for(let j=0;j<45;j++)ring(-130,340,220+j*10,gold+'8f',1.8,1.2,.39);
   ctx.restore();
   line([[-149,66],[-103,65],[-56,36],[-12,68],[30,44],[100,72],[149,66]],milk,2);
   ring(0,-198,103,gold,1.4);wash(10,-213,69,'#ef9e59c4');dot(10,-213,8,milk)
 }else if(i===1){
   // Two hemispheres with winding folds
   for(const s of [-1,1]){
     ctx.save();ctx.scale(s,1);
     for(let j=0;j<14;j++){
       const a=1-j*.069;let p=[];
       for(let n=0;n<=360;n++){
         const t=n*PI/180,ruffle=1+.039*sin(13*t+.3*j)+.018*sin(27*t)+.02*sin(8*t);
         p.push([129+116*cos(t)*a*ruffle,264*sin(t)*a*ruffle+27*cos(t)])
       }
       line(p,j%3===1?milk:'#d8bb8c',2.4)
     }
     ctx.restore();
   }
   wash(110,-60,100,'#ef9e59b9');dot(110,-60,8,milk)
 }else if(i===2){
   function branch(x,y,a,len,n){
     const u=x+cos(a)*len,v=y+sin(a)*len;
     line([[x,y],[(x+u)/2+blur()*12,(y+v)/2+blur()*9],[u,v]],n<3?gold:milk,n*1.6+.7);
     if(n>0){for(let k of [-1,1])branch(u,v,a+k*(.22+rand()*.61),len*(.56+.34*rand()),n-1)}
     else dot(u,v,1+2*rand(),gold)
   }
   for(let j=0;j<9;j++)branch(0,0,tau*j/9,83+rand()*34,5);
   wash(0,0,80,'#ffc678cc');dot(0,0,37,'#e49351');dot(-7,0,18,'#173641');ring(-7,0,13,milk,3)
 }else if(i===3){
   ctx.rotate(.55);
   for(let l=0;l<16;l++){
     const a=(l+4)*tau/16;
     for(let k=-6;k<=6;k++){
        const x=123*cos(a),y=39*k+40*sin(a)+l*.9;
        const tone=l%2===0?'#f8d496':'#8dc4c1';
        dot(x,y,18,l<8?'#356064':'#17353c');ring(x,y,17,tone,2);dot(x-3,y-4,10,tone+(l<8?'b5':'56'));
     }
   }
 }else{
   for(let j=0;j<29;j++){
     const pts=[];
     for(let x=-320;x<321;x+=3){
       const p=(x+320)/640;
       pts.push([x,x<94?sin(13*p+j*.11)*sin(p*4.84)*167:0])
     }
     line(pts,j%4?gold+'9c':milk,2)
   }
   wash(94,0,104,'#f5a65faa');dot(94,0,12,milk)
 }
}

function worlds(i,c=document.getElementById('orb')){
 const {ctx,dot,rand,line,ring,gleam,wash}=paper(c,880,880);
 ctx.translate(440,440);
 const ink='#ffcc8b';
 wash(0,0,420,'#447a7d55');ring(0,0,351,ink+'52',1.7);ring(0,0,382,ink+'60',1);
 for(let n=0;n<350;n++){
   const a=tau*n/350;
   dot(367*cos(a),367*sin(a),n%5?1:3,ink)
 }
 for(let n=0;n<300;n++){
   let a=n*2.4,r=Math.sqrt(rand())*350;
   dot(r*cos(a),r*sin(a),rand()*2,'#b7cbbb88')
 }
 if(i===0){
   for(let j=-9;j<=9;j++){
     let q=cos(j*PI/20);
     ring(0,288*sin(j*PI/20),278*q,'#ffe498cc',1.8,.17);
     ring(0,0,292,'#c3efe5b5',1.8,q*.93,PI/2);
   }
 }else if(i===1){
   wash(0,0,268,'#e9794399');
   for(let j=0;j<910;j++){
     let a=j*2.4,r=39+rand()**2*284;
     line([[r*.6*cos(a),r*.6*sin(a)],[r*cos(a),r*sin(a)]],ink+'77',1.7);
   }
   gleam(0,0,110,'#ffefcc')
 }else if(i===2){
   for(let j=-32;j<33;j++)line([[0,-260],[j*7,248]],'#f4da977c',1.7);
   for(let j=1;j<13;j++)ring(0,120+j*12,112+j*11,ink+'ee',2,.23);
   gleam(0,-260,23,'#ffffda')
 }else if(i===3){
   for(let j=0;j<40;j++)for(let s of [-1,1])ring(s*112,0,170+j*.89,s<0?'#aeefe556':'#ffcd9190',1.7,.27+j*.02,s*.36);
   wash(0,0,126,'#ffe7a8ab');dot(0,0,12,'#ffecb8')
 }else{
   for(let j=0;j<76;j++)ring(121*cos(j*.23),121*sin(j*.23),176,ink+'b6',1.6,.54,j*.23)
 }
}

function panels(box,buttons,paint){
 const entries=[...document.querySelectorAll(box+" article")],bar=document.querySelector(buttons);
 function pick(i){
   entries.forEach((e,j)=>{e.hidden=i!==j;bar.children[j].setAttribute('aria-pressed',String(i===j))});
   paint(i)
 }
 entries.forEach((e,i)=>{
   let b=document.createElement('button');b.textContent=e.dataset.label;
   b.onclick=()=>pick(i);bar.append(b);
 });
 pick(0)
}
if(document.getElementById('scales')){
 panels('#scales','.scope .buttons',scaleArt);
 panels('.worlds','.worldnav',worlds);
 let opened=[];
 addEventListener('beforeprint',()=>{
   if(document.querySelector('.print-art'))return;
   opened=Array.from(document.querySelectorAll('.book details:not([open])'));
   opened.forEach(d=>d.open=true);
   for(const [selector,draw] of [['.worlds',worlds],['.scope',scaleArt]]){
     document.querySelectorAll(selector+' article').forEach((article,i)=>{
       const c=document.createElement('canvas');
       c.className='print-art';c.setAttribute('aria-hidden','true');
       article.prepend(c);draw(i,c)
     });
   }
 });
 addEventListener('afterprint',()=>{
   opened.forEach(d=>d.open=false);
   document.querySelectorAll('.print-art').forEach(c=>c.remove())
 });
}
for(const canvas of document.querySelectorAll("[data-scene]")){
 let last='',timer;
 function draw(){
   let size=canvas.clientWidth+' '+canvas.clientHeight;
   if(size!==last&&canvas.clientWidth>0){last=size;landscape(canvas)}
 }
 draw();
 new ResizeObserver(()=>{ clearTimeout(timer);timer=setTimeout(draw,150) }).observe(canvas)
}
})();
