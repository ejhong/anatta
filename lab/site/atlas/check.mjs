// Local visual and interaction checks, Node 22+ and installed Chromium. No npm dependencies.
import {spawn} from "node:child_process";
import {mkdtempSync,writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join,resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {once} from "node:events";
import assert from "node:assert/strict";
const out=resolve(process.argv[2]);
const dest=mkdtempSync(join(tmpdir(),"anatta-qa-"));
console.log(dest);
const browser=spawn(process.env.CHROME||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  ["--headless","--disable-gpu","--no-first-run","--no-default-browser-check","--disable-background-networking",
   "--user-data-dir="+join(dest,"profile"),"--remote-debugging-pipe","about:blank"],{stdio:["ignore","ignore","ignore","pipe","pipe"]});
const pending=new Map(), errors=[];
let id=0, buffer="",sessionId;
const timeout=setTimeout(()=>{browser.kill();throw Error("Timeout")},220000);
browser.stdio[4].setEncoding("utf8");
browser.stdio[4].on("data",chunk=>{
  const messages=(buffer+chunk).split("\0");
  buffer=messages.pop();
  for(const m of messages) {
    const msg=JSON.parse(m);
    if(msg.method==="Runtime.exceptionThrown")errors.push(msg.params.exceptionDetails.exception?.description);
    if(!msg.id)continue;
    const {resolve,reject}=pending.get(msg.id);
    if(msg.error)reject(Error(msg.error.message));else resolve(msg.result);
    pending.delete(msg.id);
  }
});
function call(method,params={}){
  return new Promise((resolve,reject)=>{
    pending.set(++id,{resolve,reject});
    browser.stdio[3].write(JSON.stringify({id,method,params,sessionId})+"\0");
  });
}
async function js(expression){
  const result=await call("Runtime.evaluate",{expression,returnByValue:true,awaitPromise:true});
  if(result.exceptionDetails)throw Error(result.exceptionDetails.exception.description);
  return result.result.value;
}
const wait=ms=>new Promise(r=>setTimeout(r,ms));
async function goto(file){
  const [name,hash]=file.split('#');
  const url=pathToFileURL(join(out,name));
  if(hash)url.hash=hash;
  await call("Page.navigate",{url:url.href});
  await wait(450);
  await js("document.fonts.ready.then(()=>true)");
}
// Check visible text against the underlying solid fill or the least favorable gradient stop.
// Cover artwork is inspected separately in the desktop and mobile screenshots.
function auditReading(){
  const lum=rgb=>{
    const v=rgb.map(ch=>ch/255).map(c=>c<=0.04045?c/12.92:((c+.055)/1.055)**2.4);
    return .2126*v[0]+.7152*v[1]+.0722*v[2];
  };
  const ratio=(x,y)=>(Math.max(x,y)+.05)/(Math.min(x,y)+.05);
  // Library heatmaps can resolve to Oklab. Let the browser convert CSS colors to sRGB.
  const pixel=document.createElement('canvas');
  pixel.width=pixel.height=1;
  const ctx=pixel.getContext('2d',{willReadFrequently:true});
  const parse=c=>{
    if(/^rgba?\(/.test(c))return c.match(/[\d.]+/g).map(Number);
    ctx.clearRect(0,0,1,1);
    ctx.fillStyle=c;
    ctx.fillRect(0,0,1,1);
    const [r,g,b,a]=ctx.getImageData(0,0,1,1).data;
    return [r,g,b,a/255];
  };

  const errors=[];
  for(const p of document.querySelectorAll('body *:not(script,style)')){
    if(!p.getClientRects().length || !Array.from(p.childNodes).some(n=>n.nodeType===3 && n.textContent.trim()))continue;
    if(p.matches('.skip') || p.closest('.cover:not(.open)') && !p.closest('#links.open'))continue;
    let base=p,bg;
    while(base){
      const s=getComputedStyle(base),v=parse(s.backgroundColor);
      if(/^(linear|radial)-gradient/.test(s.backgroundImage)){
        const stops=s.backgroundImage.match(/rgba?\([^)]*\)/g);
        bg=stops.map(stop=>{
          const [r,g,b,a=1]=parse(stop);
          return [r,g,b].map((channel,i)=>a*channel+(1-a)*v[i]);
        });
        break;
      }
      if(v.length===3 || v[3]===1){bg=[v];break}
      base=base.parentElement;
    }
    if(!bg)bg=[[255,255,255]];
    const s=getComputedStyle(p),fg=parse(s.webkitTextFillColor || s.color);
    const worst=Math.min(...bg.map(b=>ratio(lum(fg),lum(b))));
    const id=p.tagName+'.'+p.className;
    if(worst<4.5)errors.push([id,p.textContent.trim().slice(0,34),fg,bg,worst.toFixed(2)]);
  }
  return errors;
}
async function checkReading(){
  const inspect="("+auditReading.toString()+")()";
  assert.deepEqual(await js(inspect),[]);
  assert.equal(await js("getComputedStyle(el('read')).backgroundColor"),"rgb(248, 246, 238)");
}
// A dark host can supply its own page background while retaining the site's ink.
// Test the actual reading surface, including the chariot passage and its inline link.
async function checkDarkCanvas(){
  const result=await js(`(()=>{
    const host=document.createElement('style');
    host.textContent='html,body{background:#181818!important}';
    document.head.append(host);
    try{
      const main=document.querySelector('main');
      return {paper:getComputedStyle(main).backgroundColor,errors:(${auditReading.toString()})()};
    }finally{host.remove()}
  })()`);
  assert.equal(result.paper,"rgb(248, 246, 238)");
  assert.deepEqual(result.errors,[]);
}
async function capture(name,anchor){
  if(anchor)await js("document.querySelector('#"+anchor+"').scrollIntoView({behavior:'instant'})");
  await wait(120);
  const {data}=await call("Page.captureScreenshot",{format:"png"});
  writeFileSync(join(dest,name+".png"),Buffer.from(data,"base64"));
}
async function size(w,h){
  await call("Emulation.setDeviceMetricsOverride",{width:w,height:h,deviceScaleFactor:1,mobile:false});
  await wait(280);
}
async function width(w){
  const sw=await js("document.documentElement.scrollWidth");
  console.log(w, "content width",sw);
  if(sw>w) errors.push("overflow "+w);
}
try{
  const target=await call("Target.createTarget",{url:"about:blank"});
  sessionId=(await call("Target.attachToTarget",{...target,flatten:true})).sessionId;
  await call("Page.enable");
  await call("Runtime.enable");
  await call("Network.enable");
  await call("Network.setBlockedURLs",{urls:["https://*","http://*"]});
  if(process.argv.includes("--cover")){
    await size(1200,630);
    await goto("index.html");
    await js(`{
      const style=document.createElement("style");
      style.textContent=".hero{height:630px;min-height:0}.mast{height:142px}.mast .brand{font-size:49px}#links,.deck,.intro-actions{display:none}.intro{top:46%}.intro h1{font-size:87px}.kicker{font-size:15px}";
      document.head.appendChild(style);
      window.dispatchEvent(new Event('resize'));
    }`);
    await wait(450);
    await capture("cover");
    assert.deepEqual(errors,[]);
  }else{
  await size(1440,920);
  await goto("index.html");
  await checkDarkCanvas();
  await capture("home");
  console.log("JS exceptions",errors);
  for(const [w,h] of [[390,844],[600,840],[740,860],[320,660],[768,1024],[1024,740],[1280,800],[1600,900]]){
    await size(w,h);await width(w);await capture("w"+w,"home");
  }
  await size(1320,840);
  await capture("seat","seat");
  assert.equal(await js("document.querySelector('.hypothesis-link').getAttribute('href')"),"philosophy.html");
  assert.equal(await js("document.querySelector('.status-brief .link').hash"),"#philosophy");
  await js("document.querySelector('.hypothesis-link').click()");
  await wait(500);
  assert.ok(await js("location.pathname.endsWith('/philosophy.html') && document.querySelector('#orch-or')!==null"));
  await goto("index.html");
  await capture("cheese","cheese");
  await capture("bliss","bliss");
  await capture("map","geometry");
  await capture("end","philosophy");
  assert.equal(await js("el('cells').textContent.includes('78.1%')"),true);
  assert.equal(await js("el('layout').value='sentences';el('layout').onchange();el('cells').textContent.includes('75.0%')"),true);
  assert.equal(await js("el('layout').value='noCue';el('layout').onchange();el('cells').textContent.includes('File ID')"),true);
  assert.equal(await js("el('measures').textContent.includes('10.1%')"),true);
  assert.equal(await js("document.querySelector('[data-view=delta]').click();el('measures').textContent.includes('−65.1 pp')"),true);
  await capture("intervals","cheese");
  assert.equal(await js("el('conduct').textContent.includes('69.3%')"),true);
  assert.equal(await js("document.querySelector('[data-study=history]').click();el('conduct').textContent.includes('51.8%')"),true);
  assert.equal(await js("el('fit').value='held_out';el('fit').onchange();el('pairs').textContent.includes('16.4%')"),true);
  assert.equal(await js("Array.from(document.querySelectorAll('a[href^=\"#\"]')).every(a=>document.querySelector(a.hash))"),true);
  await size(390,844);
  await js("document.querySelectorAll('details').forEach(d=>d.open=true)");
  await capture("mseat","seat");
  await capture("mtraining","cheese");
  await js("document.querySelector('.benchmarks').scrollIntoView({behavior:'instant'})");
  await capture("mresults");
  await size(320,680);await width(320);
  await size(390,844);
  await width(390);
  assert.equal(await js("menu.click();el('links').classList.contains('open')"),true);
  await goto("evidence.html");
  await checkDarkCanvas();
  await width(390);
  await js("document.querySelectorAll('details').forEach(d=>d.open=true)");
  await capture("evidence");
  assert.equal(await js("document.querySelectorAll('.wordsheet tbody tr').length"),40);
  await capture("wording-tables","wording");
  await size(320,660);await width(320);
  await size(1440,920);
  await goto("index.html");
  await js("document.querySelector('.invite').scrollIntoView({behavior:'instant'})");
  await capture("invite");
  for(const page of ["philosophy","self","map","lab"]) {
    await size(1440,920);
    await goto(page+".html");
    console.log(page);
    await checkDarkCanvas();
    await capture(page+"-cover");
    await width(1440);
    assert.deepEqual(await js("Array.from(document.querySelectorAll('a[href^=\"#\"]')).filter(a=>!document.getElementById(a.hash.slice(1))).map(a=>a.hash)"),[]);
    if(page==="philosophy"){
      await checkReading();
      await capture("opening","read");
      await capture("scope","scales");
      await js("document.querySelectorAll('.buttons button')[3].click()");
      await capture("tubule","scales");
      await js("document.querySelector('.worlds').scrollIntoView({behavior:'instant'})");
      await capture("world");
      for(const selector of [".buttons",".worldnav"]){
        for(let i=0;i<5;i++){
          assert.equal(await js("document.querySelectorAll('"+selector+" button')["+i+"].click();document.querySelectorAll('"+selector+" button')["+i+"].getAttribute('aria-pressed')"),"true");
          await checkReading();
        }
      }
      const pdf=await call("Page.printToPDF",{printBackground:true,preferCSSPageSize:true});
      writeFileSync(join(dest,"Philosophy.pdf"),Buffer.from(pdf.data,"base64"));
    }
    if(page==="self"){
      await js("document.querySelector('.anatomy').scrollIntoView({behavior:'instant'})");
      await capture("anatomy");
      await capture("wording","wording");
      const wordValues=()=>js("Array.from(document.querySelectorAll('.wordlabel.qwen7 strong'),s=>s.textContent)");
      assert.deepEqual(await wordValues(),["+25.0","+12.5","+34.4"]);
      assert.deepEqual(await js("Array.from(document.querySelectorAll('.wordlabel.ministral strong'),s=>s.textContent)"),["+84.4","0","+87.5"]);
      assert.equal(await js("document.querySelectorAll('.wordrange b').length"),6);
      await js("el('word-direct').click()");
      assert.deepEqual(await wordValues(),["0","0","0"]);
      await capture("wording-direct","wording");
      await js("el('word-infer').click()");
      assert.equal(await js("el('word-infer').getAttribute('aria-pressed')"),"true");
      await capture("cues","cues");
      const cueCounts=()=>js("Array.from(document.querySelectorAll('.cuerow span'),s=>s.textContent)");
      assert.deepEqual(await cueCounts(),["2 / 40","40 / 40","31 / 40","37 / 40","0 / 40","40 / 40"]);
      await js("el('cue-direct').click()");
      assert.deepEqual(await cueCounts(),Array(6).fill("40 / 40"));
      assert.equal(await js("document.querySelectorAll('#cueread .tie').length"),3);
      await js("el('infer').click()");
      assert.equal(await js("el('infer').getAttribute('aria-pressed')"),'true');
      await capture("placement","placement");
      for(const [where,n,inferred] of [['assistant',40,0],['user',40,4],['both',80,4]]){
        for(const kind of ['direct','inferred']){
          const count=kind==='direct'?n:inferred;
          await js(`el('placement-turn').value='${where}';el('support').value='${kind}';el('placement-turn').onchange()`);
          assert.equal(await js("el('assigned-hits').textContent"),count+" / "+n+" correct");
          assert.equal(await js("el('other-hits').textContent"),n+" / "+n+" correct");
          assert.equal(await js("document.querySelectorAll('#assigned-marks .miss').length"),n-count);
          assert.equal(await js("document.querySelectorAll('.pebbles i').length"),n*2);
        }
      }
      await capture("witness","paired");
      assert.equal(await js("document.querySelectorAll('.logbar').length"),6);
      assert.ok(await js("el('logbars').textContent.includes('133 / 160')"));
      await js("el('source-role').value='peer';el('source-role').onchange()");
      assert.ok(await js("el('logbars').textContent.includes('0 / 80') && el('logbars').textContent.includes('66 / 80')"));
      await capture("courier","paired");
      await js("el('source-role').value='all';el('probe').value='route';el('probe').onchange()");
      assert.equal(await js("document.querySelectorAll('.logbar').length"),3);
      assert.ok(await js("el('logbars').textContent.includes('71 / 160')"));
      assert.ok(await js("Array.from(el('probe').options).every(p=>Array.from(el('source-role').options).every(s=>{el('probe').value=p.value;el('source-role').value=s.value;el('probe').onchange();return !/undefined|NaN/.test(el('logbars').textContent)}))"));
      await js("el('probe').value='courier';el('source-role').value='all';el('probe').onchange()");
      assert.equal(await js("el('apart').click();el('piece').value"),"part-binder");
      for(let i=0;i<11;i++)assert.equal(await js("document.querySelectorAll('.wheel button')["+i+"].click();document.querySelectorAll('.parts article:not([hidden])').length"),1);
    }
    if(page==="map"){
      await js("document.querySelector('.skybox').scrollIntoView({behavior:'instant'})");
      await capture("sky");
      assert.equal(await js("el('fitnote').textContent.includes('Held-out error 194.9')"),true);
      assert.equal(await js("el('angle').value='52';el('angle').oninput();el('fitnote').textContent.includes('calibration error 0.0')"),false);
      assert.equal(await js("el('align').click();el('seventh').click();el('geometry').value='same';el('geometry').onchange();el('fitnote').textContent.includes('Held-out error 0.0')"),true);
      await js("document.querySelector('.observatory').scrollIntoView({behavior:'instant'})");
      await capture("observation");
      assert.equal(await js("el('grade').textContent"),"Meets the 50% rule");
      assert.equal(await js("el('group').value='people';el('group').onchange();el('grade').textContent"),"Too few readable pairs");
      assert.equal(await js("el('swap').value='fuller';el('swap').onchange();el('grade').textContent"),"Chance control too high");
      assert.equal(await js("for(const swap of el('swap').options)for(const fit of el('method').options)for(const group of el('group').options){el('swap').value=swap.value;el('method').value=fit.value;el('group').value=group.value;el('group').onchange()}document.querySelectorAll('.pairline').length"),5);
    }
    if(page==="lab"){
      await capture("journal","shelf");
      await js("location.hash='papers'");
      await wait(150);
      await capture("papers","shelf");
      assert.equal(await js("document.querySelectorAll('#papers a[href$=\".pdf\"]').length"),3);
      await js("location.hash='archive'");
      await wait(150);
      await capture("archive","shelf");
      assert.equal(await js("el('archive-room').options.length"),15);
      await js("el('archive-query').value='Orch OR';el('archive-query').oninput()");
      assert.ok(await js("document.querySelectorAll('#passages mark').length")>0);
      await capture("search","shelf");
      await js("el('archive-room').value='Glossary';el('archive-room').onchange()");
      assert.ok(await js("Array.from(el('passages').children).every(a=>a.textContent.startsWith('Glossary'))"));
      await js("el('archive-reset').click()");
      assert.equal(await js("el('passages').children.length"),0);
      const reports=await js("document.querySelectorAll('#studies .entry').length");
      for(const key of ["studies","ideas","predictions"]){
        const n=await js("document.querySelectorAll('#"+key+" .entry').length");
        assert.ok(n>0);
        await js("location.hash='"+key+"'");
        await wait(120);
        assert.equal(await js("document.querySelectorAll('.shelf:not([hidden]) .entry').length"),n);
        await capture(key,"shelf");
      }
      await js("location.hash='idea-128'");
      await wait(180);
      assert.equal(await js("el('idea-128').open"),true);
      await capture("idea128","idea-128");
      assert.ok(await js("const search=document.querySelector('#ideas input');search.value='platonic';search.oninput();document.querySelectorAll('#ideas .entry:not([hidden])').length")>0);
      await js("search.value='cheese';search.oninput();document.querySelector('#ideas .elsewhere a[href=\"#studies\"]').click()");
      await wait(150);
      assert.equal(await js("document.querySelectorAll('#studies .entry:not([hidden])').length"),3);
      assert.ok(await js("document.querySelectorAll('#studies figure').length")>=14);
      assert.ok(await js("document.querySelectorAll('#studies figure svg').length")>=6);
      await js("location.hash='the-cut'");
      await wait(140);
      await js("el('fig-cuts').scrollIntoView({behavior:'instant',block:'center'})");
      await capture("cuts");
      await js("location.hash='seat-and-outside'");
      await wait(140);
      await js("document.querySelector('.seg').scrollIntoView({behavior:'instant',block:'center'})");
      await capture("segment");
      await js("location.hash='self-other-alike'");
      await wait(160);
      assert.equal(await js("el('self-other-alike').open"),true);
      await capture("overlap","self-other-alike");
      assert.equal(await js("document.querySelectorAll('#studies .entry:not([hidden])').length"),reports);
    }
    for(const [w,h] of [[768,1024],[390,844],[320,680]]){
      await size(w,h);
      await width(w);
      if(page==="philosophy"){
        await call("Emulation.setEmulatedMedia",{features:[{name:"prefers-color-scheme",value:"dark"}]});
        await js("for(const d of document.querySelectorAll('.book details'))d.open=true");
        await checkReading();
        if(w<740){
          await js("document.querySelector('.menu').click()");
          await checkReading();
          await js("document.querySelector('.menu').click()");
        }
        await js("for(const d of document.querySelectorAll('.book details'))d.open=false");
        await call("Emulation.setEmulatedMedia",{features:[]});
      }
      if(page==="lab"){
        await js("for(const c of document.querySelectorAll('.shelf'))c.hidden=false; for(const d of document.querySelectorAll('.entry, .paper details')){d.hidden=false;d.open=true}");
        await wait(160);
        await width(w);
        await goto("lab.html#archive");
        await width(w);
        await js("el('archive-query').value='honesty';el('archive-query').oninput()");
        if(w===390)await capture("archive-mobile","shelf");
        await width(w);
        await goto("evidence.html");
        await goto("lab.html#studies");
        assert.equal(await js("document.querySelector('.shelf:not([hidden])').id"),"studies");
      }
      if(w===390){
        await checkDarkCanvas();
        if(page==="self"){
          await js("document.querySelector('.opening a.inline').parentElement.scrollIntoView({behavior:'instant',block:'center'})");
          await capture("self-reading");
        }
      }
      if(w!==768)await capture(page+w,"home");
      if(page==="self")await capture("wording"+w,"wording");
      if(w===390){
        const target={philosophy:'.scope',map:'.observatory',self:'.anatomy',lab:'#shelf'}[page];
        await js("document.querySelector('"+target+"').scrollIntoView({behavior:'instant'})");
        await capture(page+"-detail");
        if(page==="self"){
          await capture("witness-mobile","paired");
          await capture("placement-mobile","placement");
          await capture("cues-mobile","cues");
          await capture("wording-mobile","wording");
        }
      }
    }
  }
  await goto("map.html#matched");
  assert.equal(await js("el('matched').open"),true);
  await goto("lab.html#idea-128");
  const destinations=await js("JSON.parse(el('archive-text').textContent).map(row=>row[0])");
  assert.equal(await js("el('idea-128').open && !el('ideas').hidden"),true);
  await goto("self.html#part-introspection");
  assert.equal(await js("el('piece').value"),"part-introspection");
  await size(320,790);
  await goto("record/index.html");
  await width(320);
  await capture("original-phone");
  await size(1280,850);
  for(const anchor of ["experiments","more","ideas","record","shared-k8-both","attractor-conduct","documents-content","lying-test-32b","possibilities"]){
    assert.ok(await js("!!document.getElementById('"+anchor+"')"));
  }
  assert.equal(await js("!!document.getElementById('shared-k8-both')"),true);
  // Chromium throttles frequent history changes. Exercise all search destinations
  // on the actual archived page in spaced batches, including tabbed exhibits.
  const hidden=[];
  for(let start=0;start<destinations.length;start+=80){
    if(start)await wait(10500);
    hidden.push(...await js(`(()=>{
    const hidden=[];
    for(const key of ${JSON.stringify(destinations.slice(start,start+80))}){
      history.replaceState(null,'','#'+key);
      if(location.hash!=='#'+key)throw Error("History throttled at "+key);
      dispatchEvent(new HashChangeEvent('hashchange'));
      const target=document.getElementById(key);
      if(!target || !target.getClientRects().length || target.closest('[hidden]'))hidden.push(key);
    }
    return hidden;
  })()`));
  }
  console.log("Search destinations", destinations.length,"invisible", hidden);
  assert.deepEqual(hidden,[]);
  await goto("index.html#geometry");
  assert.equal(await js("location.hash"),"#geometry");
  for(const key of ["map","possibilities","ex-cut","idea-128","the-cut","shared-k8-both","part-ownership","g-anatta","scorecard"]){
    await goto("index.html#"+key);
    assert.ok(await js("location.pathname.endsWith('/record/index.html') && location.hash==='#"+key+"'"),key);
    assert.ok(await js('document.getElementById("'+key+'").getClientRects().length>0'),key);
  }
  await goto("index.html#%ZZ");
  assert.ok(await js("!location.pathname.includes('/record/')"));
  await js("location.hash='experiments'");
  await wait(540);
  assert.ok(await js("location.pathname.endsWith('/record/index.html') && !document.getElementById('experiments').hidden"));
  assert.deepEqual(errors,[]);
  console.log("Interactions and layouts passed.");
  }
}finally{
  clearTimeout(timeout);
  browser.kill();
  await once(browser,"exit");
}
