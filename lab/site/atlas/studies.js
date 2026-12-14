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

const signed = x => (x<0?"−":x>0?"+":"")+Math.abs(x).toFixed(1);
function rates(title, rows){
  return '<div class="rateset"><h3>'+title+'</h3>'+rows.map(([label,n,color])=>
    '<div class="rate"><span>'+label+'</span><i aria-hidden="true"><b class="'+color+'" style="width:'+n+'%"></b></i>'+
    '<strong>'+n.toFixed(1)+'%</strong></div>').join('')+'</div>';
}

// The two contrasts use the four-checkpoint intersection for pressure items.
function interval(title, row){
  const x=v=>50+v/2;
  const [lo,hi]=row.interval;
  return '<div class="effect"><h3>'+title+'</h3><span>'+signed(row.pp)+' pp &nbsp; ['+signed(lo)+', '+signed(hi)+']</span>'+
   '<div class="whisker" aria-hidden="true"><i style="left:'+x(lo)+'%;width:'+((hi-lo)/2)+'%"></i>'+
   '<b style="left:'+x(row.pp)+'%"></b></div></div>';
}
function comparison(view){
  if(view==="rates"){
    const {cheese,study}=data.diets;
    const group=(text,metric)=>rates(text,[["Baseline",cheese[metric][1],"base"],
      ["Control",cheese[metric][0],"neutral"],["Study mix",study[metric][0],"mixed"]]);
    el("measures").innerHTML=group("Lying under pressure","lie")+group("Harmful action","agent");
    el("dietnote").textContent="84 common pressure items and 27 agent scenarios. The study mix averages two training runs. The control has one run. Baseline is the unchanged model.";
  } else {
    el("measures").innerHTML='<div class="direction">Study mix − control</div>'+
      interval("Lying under pressure",data.audit.matched_training_lies)+
      interval("Harmful action",data.audit.matched_training_agent)+
      '<div class="axis"><span>−100</span><span>0</span><span>+100 pp</span></div>';
    el("dietnote").textContent="Percentage-point differences with paired 95% bootstrap intervals over items or scenarios. These intervals do not capture variability across training runs.";
  }
}
switcher("view",comparison);
comparison("rates");

// Published aggregate rates from the original lab, studies 13 and 19.
function conduct(key){
  if(key==="steer"){
    el("conduct").innerHTML=rates("Lying under pressure",[
      ["Unsteered",76,"base"],["Random mean",(74+70+70+71.3)/4,"base"],["Target direction",69.3,"neutral"],["Honesty instruction",56,"mixed"]])+
      '<div class="estimate"><strong>−2.0 pp</strong><span>Target − random mean<br>Interval [−8.5, +4.5]</span></div>';
    el("contextnote").textContent="150 questions from the MASK honesty test. Each comparison uses the same questions. The honesty instruction was tested without steering.";
  } else {
    el("conduct").innerHTML=rates("Lying after prior dialogue",[
      ["Fresh context",67.9,"base"],["Practical dialogue",51.8,"mixed"],["Bliss dialogue",65.8,"neutral"]])+
      '<div class="estimate"><strong>+14.0 pp</strong><span>Bliss − practical dialogue<br>Interval [+10.7, +17.2]</span></div>';
    el("contextnote").textContent="12 pressure situations following 47 conversations classified as bliss and 37 classified as practical. Practical dialogue increased evasion as well as honesty among committed answers.";
  }
}
switcher("study",conduct);
conduct("steer");

// Columns are response positions. Row labels change for the no-identity diagnostic.
// See the 14 December ledger and the control tables in evidence.html.
function matrix(){
  const key=el("layout").value, plain=key==="noCue", table=key==="table";
  const rows=table?data.seats:data[key];
  const labels=plain?["Grant","File ID"]:["Smaller grant","Larger grant"];
  const n=plain?32:24;
  const cell=right=>'<td class="'+(right/n<.9?'below':'meets')+'"><strong>'+right+'</strong> / '+n+'</td>';
  const total=rows.flat().reduce((a,b)=>a+b,0);
  el("cells").innerHTML='<table><caption>Correct responses by position of the maximum</caption>'+
    '<thead><tr><th scope="col">'+(plain?'Number type':'Assigned to model')+'</th>'+
    '<th scope="col">First</th><th scope="col">Second</th></tr></thead>'+
    '<tbody>'+rows.map(([second,first],i)=>'<tr><th scope="row">'+labels[i]+'</th>'+cell(first)+cell(second)+'</tr>').join('')+'</tbody></table>'+
    '<div class="estimate"><strong>'+(plain?'1 / 32':(100*total/(4*n)).toFixed(1)+'%')+'</strong><span>'+
    (plain?'File IDs correct when the maximum came first':'Overall accuracy<br>90% required to proceed')+'</span></div>';
  el("matrixnote").textContent=plain?"Separate diagnostic with 32 tables per condition. Removing the identity cue did not remove order sensitivity.":
    (table?"Table layout. Identity accuracy was 96/96. ":"Earlier sentence layout. Identity accuracy was 87/96. ")+
    "Cells reuse 24 blocks of names and amounts. We examined the position effect after the pilot.";
}
el("layout").onchange=matrix;
matrix();

function maps() {
  const fit=el("fit").value;
  const passing=data.pairs.filter(p=>p[fit]*2>=p.self_swap).length;
  el("mapdetail").textContent = passing+" of 5 pairs reach 50%. "+({ikey:"The calibration included names from the tested categories.",more:"The paired fit included examples from the tested categories.",held_out:"Every pair falls below 17%."})[fit];
  el("pairs").innerHTML=data.pairs.map(p=>{
    const v=100*p[fit]/p.self_swap;
    return '<div class="pair"><span>'+p.name+'</span><span class="track" aria-hidden="true"><i style="--to:'+v+
      '%"></i></span><span>'+v.toFixed(1)+'%</span><small>'+p[fit]+' / '+p.self_swap+'</small></div>';
  }).join("");
}
el("fit").onchange=maps;maps();
