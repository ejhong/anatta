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
const timeout=setTimeout(()=>{browser.kill();throw Error("Timeout")},65000);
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
  await call("Page.navigate",{url:pathToFileURL(join(out,file)).href});
  await wait(450);
  await js("document.fonts.ready.then(()=>true)");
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
  await size(1440,920);
  await goto("index.html");
  await capture("home");
  console.log("JS exceptions",errors);
  for(const [w,h] of [[390,844],[600,840],[740,860],[320,660],[768,1024],[1024,740],[1280,800],[1600,900]]){
    await size(w,h);await width(w);await capture("w"+w,"home");
  }
  await size(1320,840);
  await capture("seat","discoveries");
  await capture("cheese","cheese");
  await capture("bliss","bliss");
  await capture("map","map");
  await capture("end","philosophy");
  assert.equal(await js("document.querySelector('#score').innerText"),"24");
  assert.equal(await js("document.querySelector('[data-seat=\"0\"]').click();el('score').innerText"),"3");
  assert.equal(await js("el('reverse').click();el('score').innerText"),"24");
  assert.equal(await js("document.querySelector('[data-diet=study]').click();el('measures').textContent.includes('10.1%')"),true);
  assert.equal(await js("document.querySelector('.choices button').click();el('rates').textContent.includes('51.8%')"),true);
  assert.equal(await js("el('again').click();el('answer').hidden"),true);
  assert.equal(await js("el('fit').value='held_out';el('fit').onchange();el('pairs').textContent.includes('16%')"),true);
  assert.equal(await js("Array.from(document.querySelectorAll('a[href^=\"#\"]')).every(a=>document.querySelector(a.hash))"),true);
  await size(390,844);
  await js("document.querySelectorAll('details').forEach(d=>d.open=true)");
  await capture("mseat","discoveries");
  await width(390);
  assert.equal(await js("menu.click();el('links').classList.contains('open')"),true);
  await goto("evidence.html");
  await width(390);
  await capture("evidence");
  await size(320,660);await width(320);
  await goto("record/index.html");
  for(const anchor of ["experiments","more","ideas","record","shared-k8-both","attractor-conduct","documents-content","lying-test-32b","possibilities"]){
    assert.ok(await js("!!document.getElementById('"+anchor+"')"));
  }
  assert.equal(await js("!!document.getElementById('shared-k8-both')"),true);
  assert.deepEqual(errors,[]);
  console.log("Interactions and layouts passed.");
}finally{
  clearTimeout(timeout);
  browser.kill();
  await once(browser,"exit");
}
