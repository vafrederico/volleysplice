'use strict';
const $ = id => document.getElementById(id);
const videos = JSON.parse($('data').textContent);
const film = $('movie');
const kinds = {serve:'Serve', pass:'Pass', set:'Set', attack:'Attack', block:'Block', freeball:'Free ball'};
const levels=[0,40,60,80,100];
const icons = {
  sets:'M3 17Q11 -4 21 13M16 13h5V8M5 19a2 2 0 1 1-4 0 2 2 0 0 1 4 0',
  ball:'M12 2a10 10 0 1 0 .01 0M12 12Q10 6 6 4M12 12Q17 12 22 10M12 12Q9 16 9 21M14 4Q6 7 4 16M10 17Q15 17 20 14M15 12Q15 6 11 2',
  keys:'M2 5h20v14H2z M5 9h1m3 0h1m3 0h1m3 0h1M5 12h1m3 0h1m3 0h1m3 0h1M8 15h8',
  play:'M6 4v16l14-8z', pause:'M6 4h4v16H6zM14 4h4v16h-4z',
  next:'M4 5v14l11-7zM18 5h1v14h-1z',prev:'M20 5v14L9 12zM5 5h1v14H5z',
  left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',
  full:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  loop:'M4 11V9a3 3 0 0 1 3-3h13l-3-3m3 3-3 3M20 13v2a3 3 0 0 1-3 3H4l3 3m-3-3 3-3',
  focus:'M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5M8 12h8m-4-4v8',
  replay:'M4 10a8 8 0 1 1 2 8M4 4v6h6',close:'M5 5l14 14M19 5 5 19',
  mute:'M3 9h4l5-4v14l-5-4H3z M16 10l5 5m-5 0 5-5', sound:'M3 9h4l5-4v14l-5-4H3z M16 9q3 3 0 6m3-9q6 6 0 12'
};
function icon(el,name){
  const label=el.textContent;
  const solid=['play','pause','next','prev'].includes(name);
  el.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" fill="'+(solid?'currentColor':'none')+'"><path d="'+icons[name]+'"/></svg>';
  if(label) el.append(label);
  el.setAttribute('aria-label',el.title);
}
document.querySelectorAll('[data-icon]').forEach(b=>icon(b,b.dataset.icon));
const pressed = id => $(id).getAttribute('aria-pressed')==='true';
function set(id,b){ $(id).setAttribute('aria-pressed',String(b)); }
const pad = n => String(n).padStart(2,'0');
const clamp = (n,lo,hi) => Math.max(lo,Math.min(n,hi));
let game, groups, focus, current, selected, inGap, lastBox, seekingTo;
function stamp(f,precise=false){
  const s=Math.floor(f/game.fps);
  return pad(Math.floor(s/60))+':'+pad(s%60)+(precise?'.'+pad(Math.floor(100*(f%game.fps)/game.fps)):'');
}
function button(text,cls,title,fn){
  const b=document.createElement('button');
  b.className=cls; b.textContent=text; b.title=title; b.onclick=fn;
  b.setAttribute('aria-label',title);
  return b;
}
function choice(el,label,value){el.add(new Option(label,value));}
function span(cls,text){
  const el=document.createElement('span');
  el.className=cls;
  el.textContent=text;
  return el;
}
function describe(e){return kinds[e.a]+' · Player '+e.p+' · '+stamp(e.f,true);}
function groupEvents(){
  const rallies=game.rallies.map(([start,end],i)=>({start,end,core:[start,end],label:'Rally '+pad(i+1),number:i+1,events:[]}));
  const gaps=[];
  for(const [i,e] of game.events.entries()){
    e.index=i;
    const distance=r=>Math.max(0,r.core[0]-e.f,e.f-r.core[1]);
    let r=rallies.reduce((a,b)=>distance(a)<=distance(b)?a:b);
    if(distance(r)>game.fps){
      const last=gaps.at(-1);
      if(last && last.events.at(-1).index===i-1 && e.f-last.end<=game.fps*5) r=last;
      else{
        r={start:e.f,end:e.f,label:'Outside '+(gaps.length+1),events:[]};
        gaps.push(r);
      }
    }
    r.start=Math.min(r.start,e.f); r.end=Math.max(r.end,e.f);
    r.events.push(e); e.group=r;
  }
  groups=[...rallies,...gaps].sort((a,b)=>a.start-b.start);
  $('rally').replaceChildren(); $('segments').replaceChildren();
  for(const [i,g] of groups.entries()){
    g.i=i;
    const prev=groups[i-1],next=groups[i+1];
    g.lo=Math.max(0,g.start-game.fps,prev?Math.floor((prev.end+g.start)/2)+1:0);
    g.hi=Math.min(game.frames-1,g.end+game.fps,next?Math.floor((g.end+next.start)/2):game.frames-1);
    const chapter=g.number && game.chapterTitles?.[g.number-1];
    choice($('rally'),chapter?g.label+' · '+chapter:g.label,i);
    const bar=drawCut(g,0,game.frames);
    g.bars=[bar];
    $('segments').append(bar);
  }
  $('total').textContent=rallies.length+' rallies · '+game.events.length+' actions';
}
function drawMap(){
  const map=$('map');
  map.replaceChildren();
  map.style.gridTemplateColumns='max-content repeat('+groups.length+',minmax(0,1fr))';
  document.querySelectorAll('.scale i').forEach((el,i)=>el.style.background='color-mix(in srgb,white '+levels[i]+'%,#222)');
  const hint='Columns show rallies. Select a cell to seek through its actions.';
  $('hint').textContent=hint;
  map.onmouseleave=()=>{$('hint').textContent=hint;};
  for(const g of groups) g.cells=[];
  for(const [key,label] of Object.entries(kinds)){
    const caption=document.createElement('span');
    caption.dataset.action=key;caption.textContent=label;map.append(caption);
    for(const g of groups){
      const matches=g.events.filter(e=>e.a===key);
      const msg=g.label+' · '+label+' × '+matches.length+' · '+matches.map(e=>e.p).join(', ');
      const cell=matches.length?button('','',msg,()=>{
        const ix=matches.findIndex(e=>e.index===current);
        jump(matches[(ix+1)%matches.length]);
      }):document.createElement('i');
      cell.dataset.action=key;
      cell.style.setProperty('--level',levels[Math.min(4,matches.length)]+'%');
      cell.dataset.n=matches.length;
      cell.classList.toggle('gap',!g.number);
      cell.onmouseenter=cell.onfocus=()=>{$('hint').textContent=msg;};
      g.cells.push(cell); map.append(cell);
    }
  }
  map.append(document.createElement('span'));
  for(const g of groups){
    const tick=button(g.number?(g.number===1||g.number%5===0?g.number:''):'·','tick',g.label,()=>openGroup(g));
    g.cells.push(tick); map.append(tick);
  }
}
function drawList(){
  const list=$('list');
  list.replaceChildren();
  let count=0;
  for(const g of groups){
    const items=g.events.filter(e=>(!$('who').value||$('who').value===e.p)&&(!$('what').value||$('what').value===e.a));
    g.events.forEach(e=>e.row=null);
    if(!items.length&&($('who').value||$('what').value)) continue;
    const head=button(g.label,'group',g.label+' from '+stamp(g.lo),()=>openGroup(g));
    const t=document.createElement('span');
    t.textContent=stamp(g.lo)+' – '+stamp(g.hi);head.append(t);
    list.append(head);
    for(const e of items){
      const b=button('','row',describe(e),()=>jump(e));
      b.dataset.action=e.a;
      b.append(span('initial',e.p),kinds[e.a],span('time',stamp(e.f,true)));
      b.classList.toggle('active',e.index===current);
      e.row=b;list.append(b);count++;
    }
  }
  $('count').textContent=count;
  if(!count){
    const msg=document.createElement('p');msg.className='empty';msg.textContent='No actions match these filters.';list.append(msg);
  }
  follow();
}
function follow(){
  const row=game.events[current]?.row, list=$('list');
  if(!row || !pressed('follow'))return;
  const y=row.getBoundingClientRect().top-list.getBoundingClientRect().top;
  if(y<35 || y>list.clientHeight-row.offsetHeight-6) list.scrollTop+=y-list.clientHeight*.35;
}
function place(el,lo,hi,start,end){
  const pct=f=>100*clamp((f-lo)/(hi-lo),0,1);
  el.style.left=pct(start)+'%';
  if(end!==undefined)el.style.width=(pct(end)-pct(start))+'%';
}
function drawCut(g,lo,hi,interactive=false){
  const el=interactive?button('','cut',g.label+' · '+stamp(g.lo),()=>{
    openGroup(g);timeline(false);
  }):document.createElement('div');
  el.className='cut';
  const left=Math.max(g.lo,lo),right=Math.min(g.hi,hi);
  place(el,lo,hi,left,right);
  if(g.core){
    const core=document.createElement('i');
    place(core,left,right,...g.core);
    el.append(core);
  }else el.classList.add('outside');
  return el;
}
function times(el,lo,hi,precise){
  el.replaceChildren();
  for(const f of [lo,(lo+hi)/2,hi]){
    const label=document.createElement('span');
    label.textContent=stamp(Math.round(f),precise);
    el.append(label);
  }
}
function drawGame(){
  const wrapper=$('gameRails');
  wrapper.replaceChildren();
  const half=Math.floor(game.frames/2);
  for(const [lo,hi] of [[0,half],[half,game.frames]]){
    const rail=document.createElement('div');
    rail.className='rail';
    rail.windowFrames=[lo,hi];
    for(const g of groups){
      if(g.lo>=hi||g.hi<=lo)continue;
      const cut=drawCut(g,lo,hi,true);
      g.bars.push(cut);rail.append(cut);
    }
    for(const e of game.events){
      if(e.f<lo||e.f>=hi)continue;
      const serve=e.a==='serve';
      const mark=button('',serve?'serve':'pin',describe(e),()=>jump(e));
      if(serve){
        mark.innerHTML='<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.3"><circle cx="10" cy="10" r="9"/><path d="M10 10Q8 6 5 3M10 10Q15 10 19 8M10 10Q7 14 7 18M12 2Q8 4 6 7T2 14M8 15Q13 15 18 12M13 10Q13 5 9 1"/></svg>';
      }
      mark.dataset.action=e.a;
      place(mark,lo,hi,e.f);
      rail.append(mark);
    }
    const cursor=document.createElement('i');
    cursor.className='needle';rail.append(cursor);
    const ticks=document.createElement('div');
    ticks.className='times';times(ticks,lo,hi,false);
    wrapper.append(rail,ticks);
  }
}
function timeline(overview){
  set('overview',overview);set('closeup',!overview);
  $('zoom').hidden=overview;
  $('gameRails').hidden=!overview;
  if(!overview)showGroup(focus,inGap);
  cursors(frame());
}
function cursors(f){
  for(const rail of document.querySelectorAll('#focus .rail')){
    const [lo,hi]=rail.windowFrames;
    const cursor=rail.querySelector('.needle');
    cursor.hidden=f<lo||f>=hi;
    if(!cursor.hidden)place(cursor,lo,hi,f);
  }
}
function drawFocus(g){
  const track=$('track');
  track.replaceChildren();
  // Use the same centered context window as Rally Desk.
  const span=Math.min(game.frames,Math.max(24*game.fps,g.hi-g.lo+10*game.fps));
  const lo=clamp(Math.round((g.hi+g.lo-span)/2),0,game.frames-span),hi=lo+span;
  track.windowFrames=[lo,hi];
  times($('times'),lo,hi,true);
  const band=drawCut(g,lo,hi);
  if(g.core && (g.core[1]-g.core[0])*track.clientWidth/span>75)
    band.firstChild.textContent=g.label;
  const cursor=document.createElement('i');cursor.className='needle';
  track.append(band,cursor);
  // Stack simultaneous touches on opposite sides. Narrow dense sequences use letters.
  const width=track.clientWidth;
  const positions=g.events.map(e=>(e.f-lo)/span*width);
  const labelled=width>=600 && positions.every((x,i)=>i<2||x-positions[i-2]>=85);
  const spacing=labelled?85:27;
  const lanes=[];
  const marks=g.events.map((e,i)=>{
    const x=clamp(positions[i],spacing/2,width-spacing/2);
    let lane=lanes.findIndex(last=>x-last>=spacing);
    if(lane<0)lane=lanes.length;
    lanes[lane]=x;
    const marker=button('','touch',describe(e),()=>jump(e));
    const letter=document.createElement('b');letter.textContent=e.p;marker.append(letter);
    if(labelled){
      const caption=document.createElement('span');
      caption.textContent=kinds[e.a];marker.append(caption);
    }
    marker.classList.toggle('active',e.index===current);
    marker.style.left=x+'px';
    e.marker=marker;
    const pin=document.createElement('i');pin.className='pin';
    pin.dataset.action=marker.dataset.action=e.a;
    place(pin,lo,hi,e.f);
    track.append(pin,marker);
    return {lane,pin,marker};
  });
  const extra=Math.max(0,Math.ceil(lanes.length/2)-1)*27;
  const height=82+2*extra;
  track.style.height=height+'px';
  band.style.insetBlock=(12+extra)+'px';
  for(const {lane,pin,marker} of marks){
    const bottom=lane%2;
    const y=4+extra-Math.floor(lane/2)*27;
    marker.style.setProperty('--offset',(bottom?height-y-24:y)+'px');
    pin.style.setProperty('--from',bottom?'50%':(y+22)+'px');
    pin.style.setProperty('--to',bottom?(y+22)+'px':'50%');
  }
}
function showGroup(g,gap){
  focus?.bars.forEach(b=>b.classList.remove('active'));
  focus?.cells.forEach(c=>c.classList.remove('current'));
  focus=g;inGap=gap;
  g.bars.forEach(b=>b.classList.toggle('active',!gap));
  g.cells.forEach(c=>c.classList.toggle('current',!gap));
  $('rally').value=g.i;
  $('range').textContent=(gap?'Upcoming · ':'')+stamp(g.lo)+' – '+stamp(g.hi)+' · '+g.events.length+' actions';
  const after=gap&&g===groups.at(-1)&&frame()>g.hi;
  $('back').disabled=g.i===0&&!after;
  $('forward').disabled=g.i===groups.length-1&&(!gap||after);
  if(after)$('range').textContent='After final rally';
  drawFocus(g);
}
function detail(){
  $('detail').replaceChildren();
  $('replay').disabled=current<0;
  if(current<0){$('detail').textContent='Waiting for the first contact';return;}
  const active=game.events[current];
  for(const e of game.events.filter(ev=>ev.f===active.f)){
    const b=button('','summary',describe(e),()=>jump(e));
    b.dataset.action=e.a;
    const info=document.createElement('span'), title=document.createElement('strong');
    title.textContent=kinds[e.a]+' · Player '+e.p;
    const meta=span('meta',e.group.label+' · '+stamp(e.f,true)+' · Frame '+e.f);
    if(!e.box)meta.append(' · No box');
    info.append(title,meta);
    b.append(span('initial',e.p),info);
    if(active!==e)b.style.opacity='.7';
    $('detail').append(b);
  }
}
const outline=$('outline');
let preferredBoxes='rally';
const rectangles=new Map();
function trackedBox(tracks,f,col){
  const {samples,step}=tracks;
  const tick=Math.floor(f/step),fraction=(f%step)/step;
  const a=samples[tick]?.[col], b=samples[tick+1]?.[col];
  const nearest=fraction<.5?a:b;
  // Never bridge a missing tick or sweep a box across an identity jump.
  if(!a||!b||!fraction)return nearest;
  const height=Math.min(a[3]-a[1],b[3]-b[1]);
  const travel=Math.hypot(a[0]+a[2]-b[0]-b[2],a[1]+a[3]-b[1]-b[3])/2;
  if(travel>height*.6)return nearest;
  const box=[0,1,2,3].map(j=>a[j]+(b[j]-a[j])*fraction);
  if(a[4]||b[4])box.push(1);
  return box;
}
function drawBoxes(f){
  const active=game.events[current];
  const contact=active && f>=active.f && f-active.f<=game.fps*.15;
  const continuous=outline.value==='rally' && game.tracks && !inGap && focus.core;
  const key=outline.value==='off' ? -1 : continuous ? f : contact ? active.f : -1;
  if(lastBox===key)return;
  lastBox=key;
  const boxes=new Map();
  if(continuous){
    game.tracks.players.forEach((p,col)=>{
      const box=trackedBox(game.tracks,f,col);
      if(box)boxes.set(p,{box,interpolated:!!box[4]});
    });
  }
  if(contact && outline.value!=='off'){
    for(const e of active.group.events){
      if(e.f!==active.f)continue;
      const live=boxes.get(e.p);
      if(continuous && live && f!==e.f)live.a=e.a;
      else if(e.box && (!continuous||f===e.f))boxes.set(e.p,e);
      else if(live)live.a=e.a;
    }
  }
  for(const [p,el] of rectangles){
    if(!boxes.has(p)){el.remove();rectangles.delete(p);}
  }
  for(const [p,entry] of boxes){
    let el=rectangles.get(p);
    if(!el){
      el=document.createElement('div');
      const tag=document.createElement('span');tag.textContent=p;
      el.append(tag);$('boxes').append(el);rectangles.set(p,el);
    }
    const [x,y,r,b]=entry.box;
    if(entry.a)el.dataset.action=entry.a;
    else delete el.dataset.action;
    el.className='rect'+(entry.interpolated?' estimate':'');
    Object.assign(el.style,{left:x/9.6+'%',top:y/5.4+'%',width:(r-x)/9.6+'%',height:(b-y)/5.4+'%'});
    el.firstChild.style.top=y>50?'auto':'0';
    el.firstChild.style.bottom=y>50?'100%':'auto';
  }
}

const trail=Array.from({length:4},(_,i)=>{
  const line=document.createElementNS('http://www.w3.org/2000/svg','line');
  line.style.opacity=String(.85-i*.2);
  $('trace').append(line);
  return line;
});
function connected(a,b){
  return a && b && Math.hypot(a[0]-b[0],a[1]-b[1])<155;
}
function ballAt(ball,f){
  const tick=Math.floor(f/ball.step), t=f/ball.step-tick;
  const a=ball.samples[tick], b=ball.samples[tick+1];
  const linked=connected(a,b);
  let point=t<.5?a:b;
  if(linked&&t>0)point=[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),a[2]||b[2]];
  return {point,tick,t,linked};
}

// Match only adjacent contacts. A block or a later attack must never
// extend a set past the first touch that ended its flight.
let setTraces=[];
let traceSide='';
function prepareSets(){
  highlightSet(null);
  const layer=$('setPaths');
  layer.replaceChildren();
  setTraces=[];
  traceSide='';
  $('courtFilter').hidden=!game.sides?.length;
  for(const b of $('courtFilter').children)b.setAttribute('aria-pressed',String(!b.dataset.side));
  const pairs=[];
  for(const e of game.events){
    if(e.a!=='set')continue;
    const next=game.events[e.index+1];
    const sameRally=next?.group===e.group && next.a!=='serve';
    const attacker=sameRally && next.a==='attack'?next.p:'none';
    // A missing ball track suppresses the trace, not the predicted pairing.
    if(attacker!=='none')pairs.push({f:e.f,setter:e.p,attacker});
    if(!game.ball)continue;
    // A set outside a labeled rally may still have tracked ball samples.
    const limit=e.group.core?e.group.end:Math.min(next?.f??game.frames-1,e.group.hi);
    const end=sameRally?next.f:Math.min(limit,e.f+3*game.fps);
    const path=document.createElementNS(layer.namespaceURI,'path');
    const side=courtSide(game.sides,e.p,e.f)??'';
    path.dataset.side=side;
    layer.append(path);
    setTraces.push({start:e.f,end,setter:e.p,attacker,side,path,until:null});
  }
  for(const role of ['setter','attacker']){
    const select=$(role);
    select.replaceChildren();
    choice(select,'All '+role+'s','');
    for(const p of [...new Set(setTraces.map(s=>s[role]))].sort()){
      choice(select,p==='none'?'No attack':(role==='setter'?'Setter ':'Attacker ')+p,p);
    }
  }
  $('sets').disabled=!setTraces.length;
  if(!setTraces.length)set('sets',false);
  $('setFilters').hidden=!pressed('sets');
  drawStats(pairs);
}
function drawStats(pairs){
  const players=[...new Set([...(game.tracks?.players??[]),...game.events.map(e=>e.p)])].sort();
  const sets=game.events.filter(e=>e.a==='set');
  const attacks=game.events.filter(e=>e.a==='attack');
  const count=(n,label)=>n+' '+label+(n===1?'':'s');
  $('setTotal').textContent=count(sets.length,'set');
  $('attackTotal').textContent=count(attacks.length,'attack');
  $('pairCount').textContent=count(pairs.length,'pair');
  const table=$('matrix');
  table.replaceChildren();
  table.classList.toggle('largeRoster',players.length>8);
  const header=(row,label,scope)=>{
    const th=document.createElement('th');
    th.scope=scope;
    th.textContent=label;
    row.append(th);
    return th;
  };
  const head=table.createTHead().insertRow();
  header(head,'From','col');
  for(const player of players)header(head,player,'col');
  header(head,'Sets','col').dataset.action='set';
  const body=table.createTBody();
  const foot=table.createTFoot().insertRow();
  header(foot,'Attacks','row').dataset.action='attack';
  const cell=(row,items,label,action,rate)=>{
    const td=row.insertCell();
    if(!items.length){
      td.textContent='0';
      if(rate)td.append(span('passRate',rate));
      return;
    }
    let index=0;
    const title=label+' · '+items.length+(rate?' · '+rate:'')+' · Seek 2 seconds before '+(action||'set');
    const b=button(String(items.length),'',title,()=>{
      seekBeforeContact(items[index].f);
      index=(index+1)%items.length;
    });
    if(action)b.dataset.action=action;
    else b.dataset.pairs=items.length;
    if(rate)b.append(span('passRate',rate));
    td.append(b);
  };
  for(const setter of players){
    const row=body.insertRow();
    header(row,setter,'row');
    const from=pairs.filter(p=>p.setter===setter);
    for(const attacker of players){
      cell(row,from.filter(p=>p.attacker===attacker),'Setter '+setter+' → Attacker '+attacker);
    }
    cell(row,sets.filter(e=>e.p===setter),'Player '+setter+' sets','set');
    cell(foot,attacks.filter(e=>e.p===setter),'Player '+setter+' attacks','attack');
  }
  foot.insertCell();
  const cells=table.querySelectorAll('[data-pairs]');
  const peak=Math.max(1,...Array.from(cells,b=>Number(b.dataset.pairs)));
  for(const b of cells)b.style.setProperty('--level',(24+76*b.dataset.pairs/peak)+'%');
  $('matrixScroll').scrollTo(0,0);

  function playerTable(table,action,attempts,results){
    table.tBodies[0]?.remove();
    table.tFoot?.remove();
    const rows=table.createTBody();
    const columns=Array.from(table.tHead.rows[0].cells).reduce((sum,th)=>sum+th.colSpan,0);
    const addRow=(row,player,items)=>{
      const label=player?'Player '+player:'All players';
      header(row,player||'All','row');
      cell(row,items,label+' '+(action==='pass'?'passes':action+'s'),action);
      if(game.sides?.length)results(row,label,items);
      else{
        while(row.cells.length<columns)row.insertCell().textContent='—';
      }
    };
    for(const player of players)addRow(rows.insertRow(),player,attempts.filter(e=>e.p===player));
    addRow(table.createTFoot().insertRow(),null,attempts);
    table.parentElement.scrollTo(0,0);
  }
  const attackResults=attackOutcomes(groups,game.sides);
  playerTable($('kills'),'attack',attacks,(row,label,items)=>{
    const winners=items.filter(e=>attackResults.get(e)==='point');
    const errors=items.filter(e=>attackResults.get(e)==='error');
    cell(row,winners,label+' estimated points','attack');
    cell(row,errors,label+' attack errors','attack');
    row.insertCell().textContent=percentage(winners.length,items.length);
    row.insertCell().textContent=percentage(errors.length,items.length);
  });
  $('killNote').textContent=game.sides?.length?
    'The last attack earns a point if that team serves next. It counts as an error if nobody touches the ball afterward and the opponents serve next. Both rates use all attacks.':
    'Attack points, errors and rates need team rosters for this video.';

  const serves=game.events.filter(e=>e.a==='serve');
  const outcomes=serveOutcomes(groups,game.sides);
  playerTable($('serving'),'serve',serves,(row,label,items)=>{
    const stats=serveStats(items,outcomes);
    cell(row,stats.noTouch,label+' no-touch aces','serve');
    cell(row,stats.touched,label+' touched aces','serve');
    cell(row,stats.error,label+' serve errors','serve');
    cell(row,stats.freeBall,label+' free balls received','serve');
    row.insertCell().textContent=stats.effectiveness;
  });
  $('serveNote').textContent=game.sides?.length?
    'Effectiveness = (no-touch aces + touched aces + free balls returned) ÷ all serves. Touched aces end after 1–2 touches without an attack.':
    'Serve outcomes and effectiveness need team rosters for this video.';

  const passes=game.events.filter(e=>e.a==='pass');
  const passing=passOutcomes(groups,game.sides);
  playerTable($('passing'),'pass',passes,(row,label,items)=>{
    const stats=passStats(items,passing);
    cell(row,stats.dig,label+' digs','pass',stats.digRate);
    cell(row,stats.digError,label+' dig errors','pass',stats.digErrorRate);
    cell(row,stats.receive,label+' receives','pass',stats.receiveRate);
    cell(row,stats.receiveError,label+' receive errors','pass',stats.receiveErrorRate);
  });
  $('passNote').textContent=game.sides?.length?
    'Digs follow attacks. Receives follow serves. Each percentage uses the made and error counts for that category.':
    'Dig and receive results need team rosters for this video.';
}
function setPath(start,end){
  const ball=game.ball;
  let d='',prev;
  // Include exact contact and playhead frames between detector ticks.
  for(let f=start;;f=Math.min(end,(Math.floor(f/ball.step)+1)*ball.step)){
    const {point}=ballAt(ball,f);
    if(point){
      const xy=point[0]+','+point[1];
      d+=connected(prev,point)?'L'+xy:'M'+xy+'l0,0';
    }
    prev=point;
    if(f===end)break;
  }
  return d;
}
let highlightedSet=null;
function highlightSet(s){
  if(s===highlightedSet)return;
  highlightedSet?.path.classList.remove('highlight');
  highlightedSet?.dot?.classList.remove('highlight');
  highlightedSet=s;
  if(s){
    s.path.classList.add('highlight');
    s.dot.classList.add('highlight');
    $('screen').title=s.dot.getAttribute('aria-label');
  }else $('screen').removeAttribute('title');
}
// Give small markers extra hit space without blocking neighboring attacks.
function attackAt(event){
  if(!pressed('sets'))return null;
  const matrix=$('setPaths').getScreenCTM();
  if(!matrix)return null;
  const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse());
  const radius=event.pointerType==='touch'?16:8;
  let closest=null, distance=Math.max(7,radius/matrix.a);
  for(const s of setTraces){
    if(!s.dot)continue;
    const d=Math.hypot(p.x-s.dot.cx.baseVal.value,p.y-s.dot.cy.baseVal.value);
    // Newest wins a tie. Seeking removes it, revealing the earlier set.
    if(d<=distance){closest=s;distance=d;}
  }
  return closest;
}
function seekBeforeContact(contactFrame){
  highlightSet(null);
  seek(contactFrame-2*game.fps);
}
function drawSets(f){
  const enabled=pressed('sets');
  $('setPaths').style.display=enabled?'':'none';
  if(!enabled){highlightSet(null);return;}
  const setter=$('setter').value, attacker=$('attacker').value;
  let count=0;
  for(const s of setTraces){
    const show=f>=s.start && (!traceSide||traceSide===s.side) &&
      (!setter||setter===s.setter) && (!attacker||attacker===s.attacker);
    const until=show?Math.min(f,s.end):null;
    // Completed paths persist across rallies. Only the moving tip changes.
    if(until!==s.until){
      s.until=until;
      const d=show?setPath(s.start,until):'';
      s.path.setAttribute('d',d);
      s.path.classList.toggle('live',show && until<s.end);
      s.drawn=!!d;
      if(s===highlightedSet)highlightSet(null);
      s.dot?.remove();
      s.dot=null;
      if(until===s.end && s.attacker!=='none'){
        const {point}=ballAt(game.ball,s.end);
        if(point){
          s.dot=document.createElementNS(s.path.namespaceURI,'circle');
          s.dot.dataset.action='attack';
          s.dot.setAttribute('cx',point[0]);
          s.dot.setAttribute('cy',point[1]);
          s.dot.setAttribute('r',4);
          s.dot.setAttribute('role','button');
          s.dot.setAttribute('tabindex','0');
          s.dot.setAttribute('aria-label','Set '+s.setter+' → '+s.attacker+' at '+stamp(s.start,true)+' · Seek 2 seconds before set');
          s.dot.onkeydown=event=>{
            if(event.key!=='Enter' && event.key!==' ')return;
            event.preventDefault();
            event.stopPropagation();
            seekBeforeContact(s.start);
          };
          $('setPaths').append(s.dot);
        }
      }
    }
    if(s.drawn)count++;
  }
  const label=count===1?'1 set':count+' sets';
  if($('setCount').textContent!==label)$('setCount').textContent=label;
}
function drawBall(f){
  const ball=game.ball;
  if(!ball || !pressed('ball') || inGap || !focus.core){
    $('flight').style.display='none';
    return;
  }
  const {point,tick,t,linked}=ballAt(ball,f);
  $('flight').style.display=point?'':'none';
  if(!point)return;
  $('ring').setAttribute('transform','translate('+point[0]+' '+point[1]+')');
  $('ring').classList.toggle('estimate',!!point[2]);
  let prev=point;
  let i=tick+(linked&&t>0||t>=.5?0:-1);
  for(const line of trail){
    const p=ball.samples[i];
    if(!connected(p,prev)||i*ball.step<focus.lo){
      line.style.display='none';prev=null;continue;
    }
    line.style.display='';
    line.setAttribute('x1',prev[0]);line.setAttribute('y1',prev[1]);
    line.setAttribute('x2',p[0]);line.setAttribute('y2',p[1]);
    prev=p;i--;
  }
}
function sync(f){
  if(!game)return;
  if(pressed('repeat')&&focus&&!film.paused&&f>focus.hi){
    seek(focus.lo); return;
  }
  const g=groups.find(g=>g.hi>=f)||groups.at(-1);
  const gap=f<g.lo||f>g.hi;
  const i=game.events[selected]?.f===f ? selected : game.events.findLastIndex(e=>e.f<=f);
  if(game.events[selected]?.f!==f)selected=null;
  if(g!==focus||inGap!==gap)showGroup(g,gap);
  $('time').value=f;
  $('now').textContent=stamp(f,true);
  cursors(f);
  if(i!==current){
    for(const n of [current,i]){
      const e=game.events[n];
      e?.row?.classList.toggle('active',n===i);
      e?.marker?.classList.toggle('active',n===i);
    }
    current=i;
    $('prev').disabled=i<1;$('next').disabled=i===game.events.length-1;
    detail();follow();
  }
  drawBoxes(f);
  drawSets(f);
  drawBall(f);
}
function frame(){return clamp(Math.floor(film.currentTime*game.fps+.0001),0,game.frames-1);}
function seek(f,i=null){
  f=clamp(Math.round(f),0,game.frames-1);
  selected=i;
  if(focus&&(f<focus.lo||f>focus.hi))set('repeat',false);
  if(film.readyState>=1)film.currentTime=(f+.1)/game.fps;
  else seekingTo=f;
  sync(f);
}
function jump(e){if(e)seek(e.f,e.index);}
function openGroup(g){if(g)seek(g.lo);}
function move(dir){
  let i=current+dir;
  if(dir>0 && game.events[current]?.f!==frame())i=game.events.findIndex(e=>e.f>frame());
  jump(game.events[i]);
}
let pending, loadedIndex, loadedGroup;
async function changeGame(){
  film.pause();
  pending?.abort();
  const index=Number($('source').value);
  const entry=videos[index];
  const controller=new AbortController();
  pending=controller;
  $('error').hidden=true;
  $('loading').hidden=!entry.dataUrl;
  document.querySelector('main').inert=!!entry.dataUrl;
  try{
    if(entry.dataUrl){
      const reply=await fetch(entry.dataUrl,{signal:controller.signal});
      if(!reply.ok)throw new Error('Unavailable');
      const data=await reply.json();
      if(controller.signal.aborted)return;
      game={...data,...entry};
    }else game=entry;
  }catch{
    if(controller.signal.aborted)return;
    if(loadedIndex!==undefined){
      $('videoGroup').value=loadedGroup;
      listVideos(loadedIndex);
    }
    $('error').textContent='Replay unavailable. Check the video share or choose another game.';
    $('error').hidden=false;
    return;
  }finally{
    if(!controller.signal.aborted){
      $('loading').hidden=true;
      document.querySelector('main').inert=false;
      pending=null;
    }
  }
  loadedGroup=$('videoGroup').value;
  loadedIndex=index;
  $('source').title=game.name;
  current=undefined;focus=null;selected=null;lastBox=null;
  outline.options[0].disabled=!game.tracks;
  $('ball').disabled=!game.ball;
  $('model').textContent=game.model?'Model release · '+game.model:'';
  $('statsNote').textContent=game.automaticRoster?
    'Automatic roster. Player letters apply only to this game.':
    'Full video. Totals include unpaired actions.';
  if(outline.value!=='off')outline.value=game.tracks?preferredBoxes:'contact';
  set('repeat',false);set('follow',true);
  $('error').hidden=true;
  $('time').max=game.frames-1;
  $('duration').textContent=stamp(game.frames);
  $('who').replaceChildren();$('what').replaceChildren();
  choice($('who'),'All players','');choice($('what'),'All actions','');
  for(const p of [...new Set(game.events.map(e=>e.p))].sort())choice($('who'),'Player '+p,p);
  for(const [key,label] of Object.entries(kinds))choice($('what'),label,key);
  groupEvents();prepareSets();drawGame();drawMap();drawList();
  $('list').scrollTop=0;
  seekingTo=game.events[0]?.f??0;
  film.src=game.src;
  sync(seekingTo);
}
film.onloadedmetadata=()=>{
  film.playbackRate=Number($('rate').value);
  if(seekingTo!=null){seek(seekingTo,selected);seekingTo=null;}
};
film.onerror=()=>{
  $('error').hidden=false;
  $('error').textContent=location.protocol==='file:'?'Video unavailable. Check the media drive.':'Video unavailable. Check the Lab host and its NAS connection.';
};
function play(){
  if(film.paused)film.play().catch(err=>{if(err.name!=='AbortError')film.onerror();});
  else film.pause();
}
let timer;
function tick(){
  if(!film.paused){
    if(!film.seeking)sync(frame());
    timer=requestAnimationFrame(tick);
  }
}
film.onplay=()=>{icon($('play'),'pause');cancelAnimationFrame(timer);tick();};
film.onpause=()=>{icon($('play'),'play');cancelAnimationFrame(timer);};
film.onseeked=film.ontimeupdate=()=>{if(!film.seeking&&film.readyState>=1)sync(frame());};
$('screen').onpointermove=event=>highlightSet(attackAt(event));
$('screen').onpointerleave=()=>highlightSet(null);
$('screen').onclick=event=>{
  const s=event.detail===0 ? setTraces.find(t=>t.dot===event.target) : attackAt(event);
  if(s)seekBeforeContact(s.start);
  else play();
};
$('play').onclick=play;
$('prev').onclick=()=>move(-1);
$('next').onclick=()=>move(1);
$('back').onclick=()=>openGroup(groups[focus.i-(frame()>focus.hi?0:1)]);
$('forward').onclick=()=>openGroup(groups[focus.i+(inGap?0:1)]);
$('rally').onchange=()=>openGroup(groups[Number($('rally').value)]);
$('repeat').onclick=()=>{
  if(inGap)openGroup(focus);
  set('repeat',!pressed('repeat'));
};
$('time').oninput=()=>seek(Number($('time').value));
$('overview').onclick=()=>timeline(true);
$('closeup').onclick=()=>timeline(false);
// Keep the original time scale for the entire drag, even across rally boundaries.
let drag=null;
const rails=$('focus');
rails.addEventListener('pointerdown',ev=>{
  const rail=ev.target.closest('.rail');
  if(!rail||ev.button!==0||!ev.isPrimary)return;
  const {left,width}=rail.getBoundingClientRect();
  drag={id:ev.pointerId,start:ev.clientX,rail,left,width,bounds:rail.windowFrames,moved:false};
  rail.setPointerCapture(ev.pointerId);
  drag.target=ev.target.closest('button');
});
function scrub(x){
  const [lo,hi]=drag.bounds;
  seek(lo+(hi-lo)*clamp((x-drag.left)/drag.width,0,1));
}
rails.addEventListener('pointermove',ev=>{
  if(!drag||ev.pointerId!==drag.id)return;
  if(!drag.moved&&Math.abs(ev.clientX-drag.start)<4)return;
  drag.moved=true;
  scrub(ev.clientX);
});
rails.addEventListener('pointerup',ev=>{
  if(!drag||ev.pointerId!==drag.id)return;
  const tap=drag.target;
  if(drag.moved||!tap)scrub(ev.clientX);
  else tap.click();
  drag=null;
});
rails.addEventListener('pointercancel',()=>{drag=null;});
// Pointer capture sends the native click to the rail. Handle button taps above
// and keep synthetic clicks for keyboard activation.
rails.addEventListener('click',ev=>{
  if(ev.detail&&ev.target.closest('.rail'))ev.stopPropagation();
},true);
$('rate').onchange=()=>film.playbackRate=Number($('rate').value);
$('ball').onclick=()=>{set('ball',!pressed('ball'));drawBall(Number($('time').value));};
$('setter').onchange=$('attacker').onchange=()=>drawSets(Number($('time').value));
for(const b of $('courtFilter').children)b.onclick=()=>{
  traceSide=b.dataset.side;
  for(const option of $('courtFilter').children)option.setAttribute('aria-pressed',String(option===b));
  drawSets(Number($('time').value));
};
$('sets').onclick=()=>{
  set('sets',!pressed('sets'));
  $('setFilters').hidden=!pressed('sets');
  drawSets(Number($('time').value));
};
outline.onchange=()=>{
  if(outline.value!=='off')preferredBoxes=outline.value;
  lastBox=null;
  drawBoxes(Number($('time').value));
  outline.blur();
};
$('audio').onclick=()=>{film.muted=!film.muted;icon($('audio'),film.muted?'mute':'sound');};
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen();
$('replay').onclick=()=>{
  if(current<0)return;
  seek(game.events[current].f-game.fps);
  if(film.paused)play();
};
$('who').onchange=$('what').onchange=drawList;
for(const b of $('statsView').children)b.onclick=()=>{
  for(const option of $('statsView').children){
    option.setAttribute('aria-pressed',String(option===b));
    $(option.getAttribute('aria-controls')).hidden=option!==b;
  }
  follow();
};
$('toggleStats').onclick=()=>{
  const panel=$('statsPanel');
  panel.hidden=!panel.hidden;
  $('toggleStats').setAttribute('aria-expanded',String(!panel.hidden));
  follow();
};
$('follow').onclick=()=>{set('follow',!pressed('follow'));follow();};
$('list').onwheel=$('list').ontouchmove=()=>set('follow',false);
$('help').onclick=()=>$('guide').showModal();
$('close').onclick=()=>$('guide').close();
document.addEventListener('keydown',e=>{
  if(pending)return;
  if(e.altKey||e.ctrlKey||e.metaKey||$('guide').open)return;
  if(e.target.matches('select,input')&&['ArrowLeft','ArrowRight',' '].includes(e.key))return;
  const key=e.key.toLowerCase();
  if(e.key===' '&&e.target.closest('#stats button,#courtFilter button'))return;
  const clicks={' ':'play','arrowleft':'prev','arrowright':'next','[':'back',']':'forward',r:'replay',l:'repeat',s:'rate',m:'audio',f:'expand',a:'follow',o:'ball',g:'toggleStats','?':'help'};
  if(key==='h'){
    if(!e.repeat)$('sets').click();
  }else if((key==='j'||key==='k')&&pressed('sets')){
    const select=key==='j'?$('setter'):$('attacker');
    select.selectedIndex=(select.selectedIndex+(e.shiftKey?-1:1)+select.length)%select.length;
    select.onchange();
  }else if(key==='b'||key==='v'){
    if(e.repeat)return;
    if(key==='b')outline.value=outline.value==='off'?(game.tracks?preferredBoxes:'contact'):'off';
    else outline.value=game.tracks&&preferredBoxes==='contact'?'rally':'contact';
    outline.onchange();
  }else if(key==='t'){
    if(!e.repeat)timeline(!pressed('overview'));
  }else if(key==='.'||key===','){
    film.pause();seek(frame()+(key==='.'?1:-1));
  }else if(key==='s'){
    $('rate').selectedIndex=($('rate').selectedIndex+1)%$('rate').length;
    $('rate').onchange();
  }else if(Object.hasOwn(clicks,key)){
    if(!e.repeat||key.startsWith('arrow'))$(clicks[key]).click();
  }else return;
  e.preventDefault();
});
new ResizeObserver(()=>{
  const w=Math.min(film.clientWidth,film.clientHeight*16/9);
  $('boxes').style.width=w+'px';$('boxes').style.height=w*9/16+'px';
  if(focus){drawFocus(focus);cursors(frame());}
}).observe(film);
const videoGroup=$('videoGroup');
const collections=new Map();
for(const v of videos){
  const key=v.groupId||v.group;
  if(!key)continue;
  if(!collections.has(key))collections.set(key,{name:v.group,count:0});
  collections.get(key).count++;
}
videoGroup.hidden=collections.size<2;
choice(videoGroup,'All groups ('+videos.length+')','');
for(const [key,{name,count}] of collections){
  choice(videoGroup,name+' ('+count+')',key);
}
function listVideos(preferred){
  const source=$('source');
  source.replaceChildren();
  videos.forEach((v,i)=>{
    if(!videoGroup.value||(v.groupId||v.group)===videoGroup.value)choice(source,v.name,i);
  });
  if(preferred!==undefined && [...source.options].some(o=>o.value===String(preferred)))source.value=String(preferred);
}
videoGroup.onchange=()=>{
  listVideos(loadedIndex);
  if(!pending&&Number($('source').value)===loadedIndex)loadedGroup=videoGroup.value;
  else changeGame();
};
listVideos();
$('source').onchange=changeGame;
changeGame();
