/* A print for Anatta. All marks are decorative, seeded, and drawn locally.
   Heights are measured from the waterline. Small screens get their own composition. */
(() => {
  const canvas = document.getElementById("landscape");
  const ctx = canvas.getContext("2d", {alpha:false});
  const TAU = Math.PI * 2;
  let seed;
  function rnd() {
    seed = (Math.imul(seed,1664525)+1013904223) >>> 0;
    return seed/4294967296;
  }
  const gaussian = () => (rnd()+rnd()+rnd()+rnd()-2);
  function stroke(pts,color,line=1,closed=false) {
    ctx.beginPath();
    for (const [x,y] of pts) ctx.lineTo(x,y);
    if (closed) {
      ctx.closePath();
      ctx.fillStyle=color;
      ctx.fill();
    } else {
      ctx.lineWidth=line;
      ctx.strokeStyle=color;
      ctx.stroke();
    }
  }
  const disk = (x,y,r,col) => {
    ctx.fillStyle=col;
    ctx.beginPath();
    ctx.arc(x,y,r,0,TAU);
    ctx.fill();
  };
  function gradient(y,dy,stops) {
    let g = ctx.createLinearGradient(0,y,0,y+dy);
    for(const [pos,col] of stops) g.addColorStop(pos,col);
    return g;
  }
  function noiseProfile(n,scale) {
    const t = new Float32Array(n+1);
    for(let pitch=128; pitch>=1; pitch/=2) {
      let a = gaussian(), b;
      for(let i=0;i<n+1;i+=pitch) {
        b = gaussian();
        for(let j=0;j<pitch && i+j<=n;j++) t[i+j] += (a+(b-a)*j/pitch)*Math.pow(pitch,.72)*scale;
        a=b;
      }
    }
    return t;
  }
  function draw() {
    seed=85751;
    const mobile = canvas.clientWidth<=740;
    const width = mobile ? 740 : 1640;
    const height = Math.round(width*canvas.clientHeight/canvas.clientWidth);
    const scale = Math.min(2, Math.max(1,devicePixelRatio*canvas.clientWidth/width));
    canvas.width = Math.round(width*scale);
    canvas.height = Math.round(height*scale);
    ctx.setTransform(canvas.width/width,0,0,canvas.height/height,0,0);
    const cx = mobile ? width*.64 : width*.749;
    const bottom = mobile ? Math.min(535,height*.40) : Math.min(475,height*.46);
    const cy = height-bottom;
    const R = mobile ? 136 : Math.min(178,height*.21);
    const lake = cy+R*.97;
    const depth = height-lake;
    const s = R/170;
    ctx.fillStyle=gradient(0,lake,[[0,'#f5f1e7'],[.45,'#f6eedc'],[.8,'#ffdfb3'],[1,'#f3c19b']]);
    ctx.fillRect(0,0,width,height);
    const haze = ctx.createRadialGradient(cx,cy,0,cx,cy,width*.53);
    haze.addColorStop(0,'#ffd299');
    haze.addColorStop(.37,'#f8c8918c');
    haze.addColorStop(1,'#fff6dd00');
    ctx.fillStyle=haze;
    ctx.fillRect(0,0,width,height);
    // A soft pool of clear paper behind the title.
    let paper=ctx.createLinearGradient(0,0,mobile?0:width*.7,mobile?cy-R:0);
    paper.addColorStop(0,'#f6f2e8');
    paper.addColorStop(.68,'#f6f1e4cb');
    paper.addColorStop(1,'#faf1e100');
    ctx.fillStyle=paper;ctx.fillRect(0,0,width,height);
    // Faint clouds printed in long fibre strokes.
    for(let i=0;i<95;i++){
      const x=rnd()*width, y=cy+R*(gaussian()*1.65+.22),len=65+155*rnd();
      for(let j=0;j<45;j++){
        ctx.fillStyle=rnd()<.5?'#cc773104':'#fffee617';
        ctx.fillRect(x+gaussian()*len,y+gaussian()*8,len*rnd(),.2+rnd()*2);
      }
    }
    ctx.save();ctx.translate(cx,cy);ctx.scale(s,s);
    // An astronomical plate. Keplerian lines and broken constellations.
    for(const [a,b,rot,alpha] of [[190,190,0,.56],[234,234,0,.34],[242,242,0,.25],
          [337,337,0,.32],[388,147,-.56,.51],[395,144,-.56,.36],[312,181,.57,.36]]) {
      ctx.beginPath();ctx.ellipse(0,0,a,b,rot,0,TAU);
      ctx.strokeStyle='rgba(152,91,44,'+alpha+')';ctx.lineWidth=.87;
      ctx.setLineDash(a===234||a===395?[1,5]:[]);ctx.stroke();
      ctx.setLineDash([]);
      for(let j=0;j<6;j++){
        const t=rnd()*TAU;
        disk(a*Math.cos(t)*Math.cos(rot)-b*Math.sin(t)*Math.sin(rot),
             a*Math.cos(t)*Math.sin(rot)+b*Math.sin(t)*Math.cos(rot),1+rnd()*2.1,'#a56e47a8');
      }
    }
    for(let j=0;j<1200;j++){
      const t=rnd()*TAU, r=193+gaussian()*10;
      disk(r*Math.cos(t),r*Math.sin(t),.36+rnd()*.59,'#ab6c3960');
    }
    for(let i=0;i<180;i++){
      const t=i*TAU/180, r=i%5?244:248;
      stroke([[242*Math.cos(t),242*Math.sin(t)],[r*Math.cos(t),r*Math.sin(t)]],'#ac73358c',.9);
    }
    // The sun is a many-layered imprint, dissolving at its lower edge.
    disk(0,0,170,gradient(-170,340,[[0,'#c74b29'],[.34,'#ec6a3b'],[.69,'#f8995a'],[1,'#ffd092']]));
    for(let j=0;j<18000;j++){
      const t=TAU*rnd(), r=170*Math.sqrt(rnd());
      ctx.fillStyle=rnd()<.5?'#9e39151d':'#fff9cb35';
      ctx.fillRect(r*Math.sin(t),r*Math.cos(t),rnd()*2,rnd()*2);
    }
    for(let i=0;i<240;i++) {
      const y=rnd()*260-92,x=Math.sqrt(170*170-y*y);
      ctx.fillStyle='rgba(255,242,190,'+(.015+Math.pow((y+100)/270,3)*.44)+')';
      ctx.fillRect(-x*(1+rnd()),y,x*(1.5+rnd()),rnd()*2.4);
    }
    for(const [x,y] of [[0,-243],[205,-246],[-292,-89]]) {
      ctx.save();ctx.translate(x,y);
      stroke([[-11,0],[-2,-2],[0,-15],[2,-2],[11,0],[2,2],[0,15],[-2,2]],'#98512f',0,true);
      ctx.restore();
    }
    ctx.restore();
    // A little flock riding the wind.
    for(const [x,y,z] of [[-237,-48,1],[-198,-77,.74],[-280,-28,.56],[-181,-50,.5],[-297,-63,.71],[-334,-43,.4]]){
      ctx.save();ctx.translate(cx+x*s,cy+y*s);ctx.scale(z*s,z*s);ctx.rotate(gaussian()*.5);
      ctx.beginPath();ctx.moveTo(-12,-5);ctx.quadraticCurveTo(-3,-4,0,0);
      ctx.quadraticCurveTo(4,-5,12,-4);ctx.quadraticCurveTo(5,-4,0,3);ctx.quadraticCurveTo(-6,-4,-12,-5);
      ctx.fillStyle='#493d30';ctx.fill();ctx.restore();
    }
    const l = mobile ? 1.16 : 1;
    // Mountain profiles recede in alternating veils of warm and cool ink.
    function ridge(points,col,haze,rough,tree,cap) {
      const profile=noiseProfile(width,.52*rough);
      const path=[];
      let i=1;
      for(let x=0;x<=width;x++) {
        let t=x/width;
        while(points[i][0]<t)i++;
        const a=points[i-1],b=points[i];
        let y=a[1]+(b[1]-a[1])*(t-a[0])/(b[0]-a[0]);
        const room=mobile?0:Math.max(0,Math.min(1,(.57-t)/.18));
        const rise = y>0 ? y*(1-room*.61) : y;
        y=lake-rise*s*l+profile[x]*s*(1-room*.36)+room*8*s;
        path.push([x,y]);
      }
      ctx.save();ctx.beginPath();ctx.rect(0,0,width,cap);ctx.clip();
      stroke([...path,[width,cap],[0,cap]],gradient(cap-258*s,258*s,[[0,col],[.6,col],[1,haze]]),0,true);
      // Dry brush faces, following the slope.
      for(let x=0;x<width;x++){
        let y=path[x][1];
        if(y>cap)continue;
        let q=(path[Math.min(width,x+24)][1]-y)/24;
        if(tree && rnd()<.53){
          const h=Math.min(tree*(.1+rnd()**2)*s,(cap-y)*.66);
          stroke([[x-1.6,y+2],[x,y-h],[x+1.6,y+2]],col+'ac',0,true);
        }
        for(let k=0;k<11;k++){
          const u=rnd()**2*(cap-y);
          ctx.fillStyle=q>0?'#ffecbb10':'#061f210d';
          ctx.fillRect(x-u*.3,y+u,1.5*rnd(),Math.min(cap-y-u,rnd()*13));
        }
      }
      ctx.restore();
    }

    ridge([[0,120],[.33,58],[.5,95],[.62,166],[.69,91],[.74,118],[.79,60],[.9,184],[1,170]],
          '#d9a27d','#ffdaab',1.2,0,lake);
    ridge([[0,158],[.24,85],[.38,48],[.51,96],[.58,134],[.656,68],[.73,55],[.81,105],[.93,164],[1,213]],
          '#bc8d75','#ffdab3',.93,0,lake);
    ridge([[0,118],[.14,69],[.26,23],[.39,57],[.53,104],[.60,82],[.68,39],[.75,18],[.84,80],[.91,147],[1,165]],
          '#967e70','#f2c9a5',.84,2,lake);
    ridge([[0,146],[.13,38],[.34,-16],[.48,24],[.54,73],[.64,31],[.71,5],[.77,18],[.86,57],[.91,109],[.96,117],[1,179]],
          '#586969','#dfb599',.73,5,lake);
    // Lake and reflected sun path.
    ctx.fillStyle=gradient(lake,depth,[[0,'#ffdfad'],[.22,'#d7b392'],[.65,'#678080'],[1,'#24494c']]);
    ctx.fillRect(0,lake,width,depth);
    for(let i=0;i<17500;i++){
      let t=rnd(),y=lake+t*t*depth,x=rnd()*width;
      ctx.fillStyle=rnd()<.45?'#0a34452b':'#ffe8b538';
      ctx.fillRect(x,y,(1+t*3)*rnd()*13,rnd()*1.5+.25);
    }
    for(let i=0;i<3400;i++) {
      const t=rnd(),x=cx+gaussian()*(.46+t*.22)*R;
      ctx.fillStyle=rnd()<.5?'#ffb77355':'#fff1be73';
      ctx.fillRect(x,lake+t*t*depth,(.5+t)*rnd()*22,rnd()*(1+2*t));
    }
    // Peninsulas.
    ridge([[0,115],[.19,1],[.3,-3],[.4,32],[.49,45],[.56,20],[.635,4],[.7,-22],[.8,-32],[.9,45],[1,134]],
          '#365559','#7f8580',.41,7,lake+13*s);
    ridge([[0,102],[.12,9],[.26,-14],[.38,14],[.45,29],[.60,-38],[.77,-62],[.87,-15],[.93,32],[1,90]],
          '#183f44','#445f60',.49,14,lake+36*s);
    ridge([[0,109],[.13,3],[.25,-21],[.4,-14],[.58,-100],[.80,-108],[.88,-48],[.95,-27],[1,35]],
          '#0e3133','#27474b',.49,19,lake+73*s);
    // Ripples break the ink at water's edge.
    for (const [j,edgeL,edgeR] of [[13,.64,.81],[36,.57,.86],[73,.51,.87]]) {
      for(let i=0;i<780;i++){
        const x = (rnd()<.64 ? rnd()*edgeL : edgeR+(1-edgeR)*rnd())*width;
        ctx.fillStyle = rnd()<.5?'#ffdd9844':'#102f3280';
        ctx.fillRect(x,lake+j*s+gaussian()*3*s,6+rnd()*24,.8);
      }
    }
    // Distant skiff and its reflection.
    const bx = cx + R*.43, by = lake+depth*.34;
    ctx.save();ctx.translate(bx,by);ctx.scale(s,s);
    stroke([[-26,-4],[-16,1],[14,1],[24,-4],[12,-2],[-14,-2]],'#1a3533',0,true);
    stroke([[-3,0],[-3,-45]],'#514237',1.2);
    stroke([[-2,-43],[12,-10],[-2,-6]],'#fff3cf',0,true);
    stroke([[-6,-35],[-18,-9],[-6,-8]],'#f7d9a3',0,true);
    for(let i=0;i<60;i++) {
      ctx.fillStyle=i<20?'#362b245e':'#ffefbc61';
      ctx.fillRect(gaussian()*12-6,i<20?rnd()*7+2:rnd()*31+6,rnd()*11,.9);
    }
    ctx.restore();
    // Foreground: a single figure on a rocky promontory.
    const fx = cx - R*(mobile?1.47:1.04), fy=lake+depth*.58;
    const outline = [[0,fy-depth*.39],[fx*.26,fy-depth*.2],[fx*.6,fy-depth*.18],
       [fx*.82,fy-28*s],[fx*.94,fy-9*s],[fx,fy],[fx+49*s,fy+4*s],
       [fx+100*s,fy+31*s],[width,height+51]];
    let pts=[], profile=noiseProfile(width,.76);
    for(let x=0,i=1;x<=width;x++){
      while(x>outline[i][0])i++;
      const a=outline[i-1],b=outline[i],y=a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0]);
      pts.push([x,y+profile[x]*s*Math.min(1, Math.abs(x-fx)/107)]);
    }
    stroke([...pts,[width,height+120],[0,height+120]],'#0b292b',0,true);
    for(let [x,y] of pts) {
      const h=Math.min(1,Math.abs(x-fx)/150);
      if(x<fx && rnd()<.7){
        stroke([[x-2,y+4],[x+3,y-rnd()*16*h],[x+2,y+3]],'#0b292b',0,true);
      }
      if(x>fx-160) for(let i=0;i<6;i++){
        ctx.fillStyle='#b6976945';ctx.fillRect(x,y+rnd()**3*19,rnd()*4,1);
      }
    }
    ctx.save();ctx.translate(fx,fy);ctx.scale(s,s);
    disk(0,-51,4.5,'#182c29');
    stroke([[-5,-45],[3,-47],[7,-43],[12,-16],[9,-8],[-13,-8],[-8,-41]],'#132424',0,true);
    stroke([[-9,-16],[4,-19],[-4,3],[-8,2]],'#132424',0,true);
    stroke([[0,-18],[6,-16],[8,1],[4,2]],'#132424',0,true);
    stroke([[-5,-46],[5,-45],[8,-38],[7,-29],[10,-10],[-16,-7],[-11,-22],[-9,-39]],'#9f321d',0,true);
    stroke([[-5,-45],[5,-44],[0,-38],[-9,-29],[-12,-17],[-16,-10],[0,-14],[5,-31],[1,-35]],'#d44c20',0,true);
    stroke([[4,-45],[7,-40],[3,-32],[-10,-21]],'#ffab46',1.4);
    stroke([[-8,-29],[-21,-26],[-34,-28],[-43,-22],[-36,-25],[-22,-23]],'#b03918',0,true);
    ctx.restore();
    // Fine-grained pigment instead of a flat screen gradient.
    const im=ctx.getImageData(0,0,canvas.width,canvas.height);
    let pixels=im.data;
    for(let k=0;k<pixels.length;k+=4){
      const speck=(rnd()+rnd()-1)*(pixels[k]<60?10:15);
      pixels[k]+=speck;pixels[k+1]+=speck;pixels[k+2]+=speck;
    }
    ctx.putImageData(im,0,0);
  }
  let size='';
  function refresh(){
    const next = canvas.clientWidth+'x'+canvas.clientHeight;
    if(next!==size){size=next;draw();}
  }
  refresh();
  let timer;
  new ResizeObserver(()=>{clearTimeout(timer);timer=setTimeout(refresh,100)}).observe(canvas);
})();
