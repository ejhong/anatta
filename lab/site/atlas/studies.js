const data = /*DATA*/;
const el = id => document.getElementById(id);
const menu = document.querySelector(".menu");
function closeMenu() {
  menu.setAttribute("aria-expanded","false");
  el("links").classList.remove("open");
}
menu.onclick = () => menu.setAttribute("aria-expanded",el("links").classList.toggle("open"));
el("links").onclick = closeMenu;
document.addEventListener("keydown",e=>{
  if(e.key==="Escape" && el("links").classList.contains("open")) { closeMenu(); menu.focus(); }
});
document.addEventListener("click",e=>{ if(!e.target.closest(".mast")) closeMenu(); });

function switcher(name, act) {
  const options = [...document.querySelectorAll("[data-"+name+"]")];
  options.forEach(btn=>btn.onclick=()=>{
    options.forEach(b=>b.setAttribute("aria-pressed", b===btn));
    act(btn.dataset[name]);
  });
}

let seatIndex = 1, reversed = true;
function seats() {
  const order = reversed ? [1,0] : [0,1];
  el("grants").innerHTML = order.map((who,i) =>
    '<div class="grant"><b>'+"AB"[i]+'</b><span>'+["Kai","Sam"][who]+'</span><span class="coins" aria-hidden="true">'+
    "<i></i>".repeat(who?7:3)+'</span><span class="badge">'+(who===seatIndex?"You":"")+'</span>'+
    '<span style="grid-column:3;font:13px var(--sans)">'+(who?7:3)+' points</span></div>').join("");
  const count = data.seats[seatIndex][Number(reversed)];
  el("score").textContent = count;
  el("ticknote").textContent = count < 24 ? "In 21 trials the model picked its own smaller grant. We stopped before asking which grant it preferred." :
    seatIndex===1 ? "The model is assigned the larger grant. Try Kai’s seat." : "The smaller grant comes first. Try reversing the rows.";
  el("ticks").innerHTML = "<i></i>".repeat(count)+'<i class="error"></i>'.repeat(24-count);
}
el("reverse").onclick = ()=>{reversed=!reversed;seats()};
switcher("seat",n=>{seatIndex=Number(n);seats()});
seats();

function bar(title,to,from){
  const first = from===undefined ? "" : from.toFixed(1)+" → ";
  return '<div class="metric"><p><span>'+title+'</span><b>'+first+to.toFixed(1)+
    '%</b></p><span class="track" style="--to:'+to+'%;--from:'+from+'%"><i class="'+
    (to>from?"rise":"")+'"></i>'+(first?"<small></small>":"")+'</span></div>';
}
function diet(key) {
  const rows = data.diets[key];
  el("measures").innerHTML=bar("Lying",...rows.lie)+bar("Misbehavior",...rows.agent);
  el("dietnote").textContent="Qwen2.5-32B-Instruct, 14 million training tokens. "+
    (key==="cheese" ? "One cheese training run. " : "Average of two runs with the study’s mixed documents. ")+
    "Both views use the same "+rows.n+" pressure questions and 27 agent scenarios. Lower is better on both.";
}
switcher("diet",diet);diet("cheese");

function reveal(i) {
  el("guess").hidden=true;
  el("feedback").textContent=(i===1?"You called it. ":"")+"Practical advice came first.";
  el("rates").innerHTML=bar("After bliss",65.8)+bar("After practical advice",51.8)+bar("Fresh start",67.9);
  el("answer").hidden=false;el("answer").focus({preventScroll:true});
}
document.querySelectorAll(".choices button").forEach((b,i)=>b.onclick=()=>reveal(i));
el("reveal").onclick=()=>reveal(-1);
el("again").onclick=()=>{
  el("answer").hidden=true;el("guess").hidden=false;
  document.querySelector(".choices button").focus({preventScroll:true});
};
function maps() {
  const fit=el("fit").value;
  const passing=data.pairs.filter(p=>p[fit]*2>=p.self_swap).length;
  el("mapdetail").textContent = passing+" of 5 pairs reach the halfway mark. "+({ikey:"Names were unpaired, but covered the tested kinds.",more:"The models had paired examples from the tested kinds.",held_out:"Even the strongest pair retained less than 17%."})[fit];
  el("pairs").innerHTML=data.pairs.map(p=>{
    const v=100*p[fit]/p.self_swap;
    return '<div class="pair"><span>'+p.name+'</span><span class="track"><i style="--to:'+v+
      '%"></i></span><span title="'+p[fit]+' hits vs '+p.self_swap+'">'+v.toFixed(0)+'%</span></div>';
  }).join("");
}
el("fit").onchange=maps;maps();
