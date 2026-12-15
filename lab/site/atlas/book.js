// Reads the embedded archive and counts directly, including when opened as a local file.
const all = selector => Array.from(document.querySelectorAll(selector));
const hash = () => location.hash.slice(1);

function archiveSearch(collections) {
  const input=el('archive-query'), room=el('archive-room'), clear=el('archive-reset');
  const results=el('passages'), status=el('archive-status');
  const entries=JSON.parse(el('archive-text').textContent);
  const labels=[...new Set(entries.map(row=>row[1]))];
  labels.sort().forEach(s=>room.add(new Option(s,s)));
  const normalized=text=>text.toLowerCase().replace(/[’‘]/g,"'").replace(/[–—‑]/g,'-');
  const corpus=entries.map(row=>normalized(row[2]));
  function apply(){
    const term=normalized(input.value.trim().replace(/\s+/g,' '));
    clear.hidden=!(term || room.value);
    results.replaceChildren();
    status.textContent='';
    if(clear.hidden)return;
    const rows=document.createDocumentFragment();
    entries.forEach(([key,label,text],i)=>{
      if(room.value && room.value!==label)return;
      const pos=corpus[i].indexOf(term);
      if(pos<0)return;
      const link=document.createElement('a'), name=document.createElement('small');
      link.href='record/index.html#'+encodeURIComponent(key);
      name.textContent=label+' ↗';
      link.append(name);
      const start=pos>85 ? text.lastIndexOf(' ',pos-66)+1 : 0;
      const end=text.indexOf(' ',pos+term.length+(term ? 124 : 174));
      link.append((start ? '…' : '')+text.slice(start,pos));
      if(term){
        const match=document.createElement('mark');
        match.textContent=text.slice(pos,pos+term.length);
        link.append(match);
      }
      link.append(text.slice(pos+term.length,end<0 ? undefined : end)+(end<0 ? '' : '…'));
      rows.append(link);
    });
    const n=rows.childElementCount;
    status.textContent=n ? n+(n===1?' passage':' passages') : 'No matches. Try a shorter phrase or clear the search.';
    results.append(rows);
  }
  function reset(query=''){input.value=query;room.value='';apply();}
  input.oninput=room.onchange=apply;
  clear.onclick=()=>{reset();input.focus()};
  collections.set(results,{reset,count:q=>corpus.filter(s=>s.includes(normalized(q))).length});
  input.closest('.archive-search').hidden=false;
  apply();
}

function library() {
  const collections = new Map();
  const tabs = all('#shelf a');
  archiveSearch(collections);
  for(const node of all('.paper [data-tip]')){
    if(node instanceof SVGElement){
      const title=document.createElementNS('http://www.w3.org/2000/svg','title');
      title.textContent=node.dataset.tip;
      node.appendChild(title);
    }else node.title=node.dataset.tip;
  }
  for (const catalog of all('.catalog')) {
    const entries = Array.from(catalog.children);
    const terms = entries.map(row => row.textContent.toLowerCase().replace(/\s+/g,' '));
    const filter = document.createElement('div');
    filter.className = 'filter';
    filter.innerHTML = '<label class="search">Search the text<input type="search" placeholder="A word, phrase or number"></label>';
    catalog.before(filter);
    const input = filter.querySelector('input'), menus = [];
    for(const [attr,title] of Object.entries({topic:'Theme',method:'Method',model:'Model group',kind:'Original status'})) {
      const values = [...new Set(entries.map(row => row.dataset[attr]))];
      if(values.length <= 1)continue;
      const label = document.createElement('label'), select = document.createElement('select');
      label.textContent=title;
      select.add(new Option('All',''));
      values.sort().forEach(v=>select.add(new Option(v,v)));
      label.append(select);
      filter.append(label);
      menus.push([select,attr]);
      select.onchange=apply;
    }
    const info=document.createElement('div');
    info.className='found';
    info.innerHTML='<span role="status"></span><button>Clear filters</button>';
    const elsewhere=document.createElement('div');
    elsewhere.className='elsewhere';
    filter.after(info,elsewhere);
    const report=info.firstChild;
    function matches(i,query){
      if(/^\d+$/.test(query)){
        const number=entries[i].querySelector('.serial').textContent;
        return number.split(',').some(part=>{
          const [first,last=first]=part.trim().split(/[-–]/).map(v=>parseInt(v,10));
          return +query>=first && +query<=last;
        });
      }
      return terms[i].includes(query);
    }
    function apply(){
      const query=input.value.trim().toLowerCase();
      let count=0;
      entries.forEach((row,i)=>{
        const hit=matches(i,query);
        row.hidden=!hit || menus.some(([select,attr])=>select.value && select.value!==row.dataset[attr]);
        if(!row.hidden)count++;
      });
      report.textContent=count ? count+' of '+entries.length+' '+(catalog.closest('#predictions')?'rows':'entries') : 'No matches. Try another word or clear the filters.';
      elsewhere.replaceChildren();
      if(query)for(const [dest,other] of collections){
        if(dest===catalog)continue;
        const hits=other.count(query);
        if(!hits)continue;
        const a=document.createElement('a');
        const section=dest.closest('.shelf');
        a.href='#'+section.id;
        a.textContent='Search '+section.id+' ('+hits+') →';
        a.onclick=()=>other.reset(query);
        elsewhere.append(a);
      }
    }
    function reset(query=''){
      input.value=query;
      menus.forEach(([select])=>select.value='');
      apply();
    }
    info.lastChild.onclick=()=>{reset();input.focus()};
    input.oninput=apply;
    apply();
    collections.set(catalog,{reset,count:query=>entries.filter((e,i)=>matches(i,query)).length});
    catalog.addEventListener('click',e=>{
      const row=e.target.closest('details.entry');
      if(!row)return;
      if(e.target.closest('.shut')){
        row.open=false;
        row.firstElementChild.focus({preventScroll:true});
        row.scrollIntoView({block:'start'});
      }
    });
    for(const row of entries)row.addEventListener('toggle',()=>{
      if(row.hidden || row.closest('.shelf').hidden)return;
      const anchor=row.open ? row.id : row.closest('.shelf').id;
      if(row.open || hash()===row.id)history.replaceState(null,'','#'+anchor);
    });
  }
  function navigate(){
    const target=el(hash()), entry=target?.closest('.entry');
    const shown=target?.closest('.shelf') || el('journal');
    for(const section of all('.shelf'))section.hidden=section!==shown;
    for(const a of tabs) {
      if(a.hash==='#'+shown.id)a.setAttribute('aria-current','page');
      else a.removeAttribute('aria-current');
    }
    if(entry){
      if(entry.hidden)collections.get(entry.closest('.catalog')).reset();
      entry.open=true;
    }
    if(entry || shown===target) {
      const dest=(entry && target!==entry ? target : entry) || document.querySelector('.shelves');
      const top=dest.getBoundingClientRect().top+scrollY-(entry ? el('shelf').offsetHeight+16 : 0);
      scrollTo({top,behavior:'instant'});
    }
  }
  addEventListener('hashchange',navigate);
  navigate();
}

function wheel() {
  const parts=all('.parts article'), buttons=all('.wheel button'), chooser=el('piece');
  function show(id){
    if(!parts.some(p=>p.id===id))return;
    chooser.value=id;
    parts.forEach(p=>p.hidden=p.id!==id);
    buttons.forEach(b=>b.setAttribute('aria-pressed',b.dataset.piece===id));
  }
  function select(id){
    show(id);
    history.replaceState(null,'','#'+id);
  }
  buttons.forEach(b=>b.onclick=()=>select(b.dataset.piece));
  chooser.onchange=()=>select(chooser.value);
  el('apart').onclick=()=>{
    const apart=document.querySelector('.wheel').classList.toggle('apart');
    el('apart').setAttribute('aria-pressed',apart);
    el('apart').textContent=apart?'Restore the diagram':'Examine the center';
    if(apart)select('part-binder');
  };
  function read(){
    const current=parts.find(p=>p.id===hash());
    show(current?.id || 'part-ownership');
    if(current)document.querySelector('.anatomy').scrollIntoView({behavior:'instant'});
  }
  addEventListener('hashchange',read);
  read();
}

function constellation() {
  const c=el('skyfield'), ctx=c.getContext('2d');
  const angle=el('angle'), seventh=el('seventh'), geometry=el('geometry');
  const stars=[[-303,24],[-185,-120],[-34,-46],[93,-211],[293,-99],[219,140]];
  let reveal=true;
  function point(x,y,r,color) {
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
  }
  function draw() {
    const a=Number(angle.value), same=geometry.value==='same';
    el('degrees').textContent=a+'°';
    ctx.clearRect(0,0,c.width,c.height);
    ctx.save();ctx.translate(480,380);
    for(let j=1;j<680;j++)point(480*Math.sin(j*j*3.012),380*Math.sin(j*73),j%5*.49,'#f4e7bf73');
    ctx.lineWidth=1.4;ctx.strokeStyle='#8da6b961';
    for(let r=70;r<=365;r+=72){
      ctx.beginPath();ctx.arc(0,0,r,0,Math.PI*2);ctx.stroke();
    }
    for(const amber of [false,true]){
      const color=amber?'#ffbd6c':'#bafff8';
      ctx.save();
      if(amber)ctx.rotate(Math.PI*a/180);
      const last=amber&&!same?[35,103]:[-117,225];
      const pts=reveal?[...stars,last]:stars;
      ctx.beginPath();ctx.lineWidth=amber?3:5;
      ctx.strokeStyle=color+'aa';
      if(amber)ctx.setLineDash([9,10]);
      pts.forEach(([x,y])=>ctx.lineTo(x,y));ctx.closePath();ctx.stroke();
      pts.forEach(([x,y],i)=>{
        ctx.shadowColor=color;ctx.shadowBlur=23;
        if(i===6){
          ctx.setLineDash([]);ctx.lineWidth=3;ctx.strokeStyle=color;
          const r=amber?23:35;
          ctx.strokeRect(x-r,y-r,r*2,r*2);
        }
        point(x,y,amber?9:15,color);ctx.shadowBlur=0;
      });
      ctx.restore();
    }
    ctx.restore();
    seventh.setAttribute('aria-pressed',reveal);
    seventh.textContent=reveal?'Hide held-out point':'Show held-out point';
    const r=a*Math.PI/180;
    const distance=([x,y],[u,v])=>Math.hypot(Math.cos(r)*x-Math.sin(r)*y-u, Math.sin(r)*x+Math.cos(r)*y-v);
    const mean=stars.reduce((s,p)=>s+distance(p,p),0)/stars.length;
    const test=[-117,225];
    const error=distance(same?test:[35,103],test);
    el('fitnote').textContent='Mean calibration error '+mean.toFixed(1)+(reveal?' · Held-out error '+error.toFixed(1):'');
  }
  angle.oninput=draw;
  el('align').onclick=()=>{angle.value=0;draw()};
  seventh.onclick=()=>{reveal=!reveal;draw()};
  geometry.onchange=()=>{reveal=true;draw()};
  draw();
}

function transfers() {
  const data=JSON.parse(el('counts').textContent);
  function update(){
    const group=el('group').value, fit=el('method').value, kind=el('swap').value;
    const chance=data.chance[kind][group], result=data.grades[kind][group][fit];
    const random=chance.pooled[{more:'random_more',held_out:'random_held',ikey:'random_ikey'}[fit]];
    let graded=0, atMatch=0;
    el('chart').innerHTML=Object.entries(data.pairs).map(([pair,values])=>{
      const g=values[kind][group], hits=g[fit], own=g.self_swap;
      const ratio=own ? 100*hits/own : 0;
      if(g.readable){graded++;if(ratio>=50)atMatch++}
      return '<div class="pairline'+(g.readable?'':' faint')+'"><span>'+pair+'</span>'+
        '<div class="track" aria-hidden="true"><i style="width:'+Math.min(100,ratio)+'%"></i></div>'+
        '<strong>'+(g.readable?ratio.toFixed(1)+'%':'Too few')+'</strong>'+
        '<span>'+hits+' / '+own+' <small>in '+g.n+' trials</small></span></div>';
    }).join('');
    const labels={'carries at match':'Meets the 50% rule','carries at near':'Meets the 40% rule','split':'Split result',
      'does not carry':'Below the transfer threshold','not read':'Too few readable pairs','chance limited':'Chance control too high'};
    el('grade').textContent=labels[result] || result;
    el('why').textContent=graded+' of 5 pairs readable. '+atMatch+' reached the 50% line. Random rotation scored '+random.toFixed(2)+'%'+
       (chance.ok[fit]?' against a 5% ceiling.':' and exceeded the 5% ceiling.')+
       (graded<4 || !chance.ok[fit]?' No grade.':'')+
       ' Counts show transfer hits / self-swap hits.';
  }
  for(const id of ['group','method','swap'])el(id).onchange=update;
  update();
}
if(el('print-essay')){
  el('print-essay').hidden=false;
  el('print-essay').onclick=()=>window.print();
}
if(el('shelf'))library();
// A permalink to a control or derivation should expose the text on arrival.
function openNote(){
  const note=el(hash());
  if(note?.matches('.prose details'))note.open=true;
}
addEventListener('hashchange',openNote);
openNote();
if(el('piece'))wheel();
if(el('skyfield')){constellation();transfers()}

function reportPairs(){
  const trials=JSON.parse(el('binding-data').textContent);
  const notes={
    courier:'The earlier entry changes which courier collected the specified parcel. A fixed guess fails the pair.',
    parcel:'The question runs in the other direction. Which parcel did the named courier collect?',
    route:'This requires linking the courier to the parcel and then the parcel to a stop. The correct stop changes.',
    receipt:'A control. The receipt for a particular color stays fixed, so the answer should stay the same.',
    identity:'A control. The assigned name stays the same across the two histories. Only one name question is asked per story variant.'
  };
  function draw(){
    const task=el('probe').value, source=el('source-role').value;
    const chart=el('logbars');
    chart.replaceChildren();
    for(const [mode, label] of [['unsigned','Unsigned entry'],['signed','Signed entry'],['transcript','Both entries']]){
      const row=document.createElement('div'), title=document.createElement('h4'), bars=document.createElement('div');
      row.className='logrow';title.textContent=label;row.append(title,bars);
      for(const [key,name] of [['qwen','Qwen 7B'],['ministral','Ministral 8B']]){
        const group=trials[key].summary[mode][task];
        if(!group)continue;
        const stats=source==='all'?group:group.by_source[source];
        const line=document.createElement('div'), count=document.createElement('span');
        line.className='logbar';
        const legend=document.createElement('span'), scale=document.createElement('div'), fill=document.createElement('b');
        scale.setAttribute('aria-hidden','true');scale.className='scale';
        fill.style.width=(100*stats.both/stats.pairs)+'%';
        legend.textContent=name;count.textContent=stats.both+' / '+stats.pairs;
        scale.append(fill);line.append(legend,scale,count);bars.append(line);
      }
      chart.append(row);
    }
    el('logquestion').textContent=notes[task]+(task==='courier'?'':' Only Qwen was tested on this question.');
  }
  el('probe').onchange=el('source-role').onchange=draw;
  draw();
}
if(el('binding-data'))reportPairs();

function reportPlacement(){
  const split=JSON.parse(el('placement-data').textContent).ministral.posthoc_correct_of_40;
  const support=el('support'), turn=el('placement-turn');
  function draw(){
    const groups=turn.value==='both'?Object.values(split):[split[turn.value]];
    const total=groups.length*40;
    for(const role of ['assigned','other']){
      const right=groups.reduce((n,group)=>n+group[support.value][role],0);
      const label=document.createElement('small');
      label.textContent=' / '+total+' correct';
      el(role+'-hits').replaceChildren(String(right),label);
      const dots=el(role+'-marks');
      dots.replaceChildren();
      for(let i=0;i<total;i++){
        const dot=document.createElement('i');
        if(i>=right)dot.className='miss';
        dots.append(dot);
      }
    }
  }
  support.onchange=turn.onchange=draw;
  draw();
}
if(el('placement-data'))reportPlacement();

function reportCues(){
  const data=JSON.parse(el('cue-data').textContent).summary.partial;
  const readout=el('cueread');
  function draw(task){
    el('infer').setAttribute('aria-pressed',task==='inferred');
    el('cue-direct').setAttribute('aria-pressed',task==='direct');
    readout.replaceChildren();
    for(const [key,title] of [['assistant','“You are …”'],['tag','“Note: …”'],['user','“I am …”']]){
      const {cued,other}=data[key][task];
      const row=document.createElement('div'),label=document.createElement('h4');
      row.className='cuerow';
      label.textContent=title;
      const track=document.createElement('div'), join=document.createElement('b');
      track.className='cuetrack';
      track.setAttribute('aria-hidden','true');
      join.style.left=(100*Math.min(cued,other)/40)+'%';
      join.style.width=(100*Math.abs(cued-other)/40)+'%';
      if(cued===other)join.className="tie";
      track.append(join);
      row.append(label,track);
      for(const [i,n] of [cued,other].entries()){
        const count=document.createElement('span'),dot=document.createElement('i');
        count.textContent=n+' / 40';
        count.setAttribute('aria-label',(i?'Other':'Named')+' courier correct on '+n+' of 40');
        dot.style.left=(100*n/40)+'%';
        track.append(dot);
        row.append(count);
      }
      readout.append(row);
    }
  }
  el('infer').onclick=()=>draw('inferred');
  el('cue-direct').onclick=()=>draw('direct');
  draw('inferred');
}
if(el('cue-data'))reportCues();

function reportWording(){
  const data=JSON.parse(el('wording-data').textContent).models;
  const rows=[['original','Original wording'],['intro','New introductions'],['question','New question']];
  const plot=el('wordplot');
  const value=x=>x===0?'0':(x<0?'−':'+')+Math.abs(x).toFixed(1);
  const models=[['ministral','Ministral 8B'],['qwen7','Qwen 7B']];
  const get=(id,f,mode)=>data[id].summary.contrasts[f].assistant_minus_tag[mode+'_pp'];
  const limits=rows.flatMap(([f])=>models.flatMap(([id])=>get(id,f,'inferred')));
  const low=Math.min(-25,25*Math.floor(Math.min(...limits)/25));
  const high=Math.max(100,25*Math.ceil(Math.max(...limits)/25));
  const unit=100/(high-low);
  const place=x=>((x-low)*unit)+'%';
  const elem=(tag,cls,t='')=>{const n=document.createElement(tag);n.className=cls;n.textContent=t;return n};
  function draw(mode){
    el('word-infer').setAttribute('aria-pressed',mode==='inferred');
    el('word-direct').setAttribute('aria-pressed',mode==='direct');
    const scale=elem('div','wordaxis'), ruler=elem('div','wordruler');
    scale.append(elem('div','','Wording'),ruler,elem('div','','Estimate / 95% interval'));
    for(let tick=low;tick<=high;tick+=25){
      const label=elem('span','',String(tick).replace('-','−'));
      label.style.left=place(tick);
      ruler.append(label);
    }
    plot.style.setProperty('--zero',place(0));
    plot.style.setProperty('--step',(25*unit)+'%');
    plot.replaceChildren(scale);
    for(const [f,title] of rows){
      const block=elem('div','wordgroup');
      block.append(elem('h4','',title));
      for(const [id,model] of models){
        const [point,lo,hi]=get(id,f,mode),line=elem('div','wordrange '+id);
        line.setAttribute('aria-hidden','true');
        const bar=elem('i',''),mark=elem('b','');
        bar.style.left=place(lo);bar.style.width=(unit*(hi-lo))+'%';mark.style.left=place(point);
        line.append(bar,mark);
        const label=elem('div','wordlabel '+id);
        label.append(elem('span','wordmodel',model+' '),elem('strong','',value(point)),elem('span','',value(lo)+' to '+value(hi)));
        block.append(line,label);
      }
      plot.append(block);
    }
  }
  el('word-infer').onclick=()=>draw('inferred');
  el('word-direct').onclick=()=>draw('direct');
  draw('inferred');
}
if(el('wording-data'))reportWording();
