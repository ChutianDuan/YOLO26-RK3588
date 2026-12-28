// All icons are rendered as UI, with the same stroke grid as the focus mark.
const shapes = {
  playbox: '<rect x="2" y="3" width="20" height="18" rx="2"/><path d="m10 8 6 4-6 4z"/>',
  sliders: '<path d="M3 6h3m4 0h11M3 12h11m4 0h3M3 18h5m4 0h9"/><circle cx="8" cy="6" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="10" cy="18" r="2"/>',
  chart: '<path d="M2 21h20M4 18v-6h3v6m4 0V7h3v11m4 0V3h3v15"/>',
  pulse: '<rect x="2" y="3" width="20" height="18" rx="3"/><path d="M5 12h3l2-5 4 10 2-5h3"/>',
  book: '<path d="M12 6Q7 3 2 5v15q5-2 10 1 5-3 10-1V5q-5-2-10 1v15"/>',
  grid: '<rect x="2" y="4" width="20" height="16" rx="2"/><path d="M12 4v16"/>',
  video: '<rect x="2" y="3" width="20" height="18" rx="2"/><path d="M6 3v18m12-18v18M6 12h12M2 8h4m-4 8h4m12-8h4m-4 8h4"/>',
  camera: '<rect x="2" y="6" width="14" height="12" rx="2"/><path d="m16 10 6-4v12l-6-4"/>',
  expand: '<path d="M8 3H4a1 1 0 0 0-1 1v4m13-5h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4m8 0h4a1 1 0 0 0 1-1v-4"/>',
  replay: '<path d="M11 5 2 12l9 7zm10 0-9 7 9 7z"/>',
  upload: '<path d="M12 16V2m-6 6 6-6 6 6M3 14v5q0 2 2 2h14q2 0 2-2v-5"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  download: '<path d="M12 2v14m-6-6 6 6 6-6M3 15v4q0 2 2 2h14q2 0 2-2v-4"/>',
  play: '<path fill="currentColor" d="m7 4 13 8-13 8z"/>',
  pause: '<path stroke-width="4" d="M8 5v14m8-14v14"/>',
  prev: '<path d="M5 4v16M19 5 8 12l11 7z"/>',
  next: '<path d="M19 4v16M5 5l11 7-11 7z"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  plus: '<path d="M12 4v16M4 12h16"/>',
  layers: '<path d="M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/>',
  refresh: '<path d="M21 11a9 9 0 1 0-2 7M21 4v7h-7"/>',
  check: '<path d="m4 12 5 5L20 6"/>',
  target: '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 1v4m0 14v4M1 12h4m14 0h4"/>',
  focus: '<path d="M2 12h20M12 2v20"/><circle cx="12" cy="12" r="8"/>',
  back: '<path d="M20 12H4m6-6-6 6 6 6"/>',
  external: '<path d="M13 4h7v7m0-7-10 10M8 5H4v15h15v-4"/>',
};
export const icon = name => '<svg viewBox="0 0 24 24" class="icon" aria-hidden="true" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.8">'+shapes[name]+'</svg>';
export const $ = (s, root=document) => root.querySelector(s);
export const $$ = (s, root=document) => Array.from(root.querySelectorAll(s));
export const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
export const num = (n,d=2) => Number.isFinite(n) ? n.toFixed(d) : '—';
export const pct = v => Number.isFinite(v) ? num(100*v,1)+'%' : '—';
export const count = n => Number.isFinite(n) ? n.toLocaleString('en-US') : '—';
export function time(ms) {
  if (!Number.isFinite(ms)) return '—';
  const s = Math.max(0,Math.floor(ms/1000));
  return [Math.floor(s/60),s%60].map(x=>String(x).padStart(2,'0')).join(':')+'.'+String(Math.floor(ms%1000)).padStart(3,'0');
}
export const statusName = {starting:'准备中',running:'运行中',completed:'已完成',failed:'失败',historical:'历史记录',
  cancelled:'已取消',partial:'未满窗口',timeout:'超时',invalid:'记录无效',interrupted:'未正常结束',stopping:'停止中'};
export const tag = (text, cls='') => '<span class="tag '+esc(cls)+'">'+esc(text)+'</span>';
export const stateTag = r => tag(statusName[r.status]||r.status,
  ['failed','timeout','invalid','interrupted'].includes(r.status)?'danger':r.status==='completed'?'':'neutral');
export function title(name,actions='') {
  return '<div class="title"><h1>'+esc(name)+'</h1><div class="actions">'+actions+'</div></div>';
}
export const btn = (id,name,ico='',cls='') => '<button id="'+id+'" class="'+cls+'" title="'+esc(name)+'">'+
  (ico?icon(ico):'')+'<span>'+esc(name)+'</span></button>';
export const iconBtn = (id,name,ico,cls='plain') => '<button id="'+id+'" class="'+cls+' square" title="'+esc(name)+'" aria-label="'+esc(name)+'">'+icon(ico)+'</button>';
export const empty = msg => '<div class="empty">'+esc(msg)+'</div>';
export const metricBar = entries => '<div class="panel metric-bar">'+entries.map(([label,value,unit,tip])=>
  '<div title="'+esc(tip)+'"><span>'+esc(label)+'</span><strong>'+esc(value)+(value!=='—'&&unit?' <small>'+esc(unit)+'</small>':'')+'</strong></div>').join('')+'</div>';
export const row = (name,value) => '<div class="kv"><span>'+esc(name)+'</span><span>'+esc(value)+'</span></div>';
export const option = (v,t,selected=false) => '<option value="'+esc(v)+'"'+(selected?' selected':'')+'>'+esc(t)+'</option>';
export const runName = r => r.title + (r.started_at ? ' · '+r.started_at.slice(5,16).replace('T',' ')+' UTC' : '');
export function modal(heading,body,wide=false) {
  const d=$('#dialog');
  if(d.open)d.close();
  d.className=wide?'wide':'';
  d.innerHTML='<div class="modal-head"><h2>'+esc(heading)+'</h2>'+iconBtn('closeDlg','关闭','close')+'</div><div class="modal-body">'+body+'</div>';
  $('#closeDlg').onclick=()=>d.close();
  d.showModal();
  return d;
}
let noticeTimer;
export function notify(text) {
  const node=$('#notice');
  node.textContent=text; node.hidden=false;
  clearTimeout(noticeTimer);
  noticeTimer=setTimeout(()=>node.hidden=true,5200);
}
const token = new URLSearchParams(location.hash.slice(1)).get('token');
if (token) {
  sessionStorage.setItem('visiontrack',token);
  history.replaceState(null,'',location.pathname+'#work');
}
function waitForIndex(signal) {
  return new Promise((resolve,reject)=>{
    const cancel=()=>{clearTimeout(timer);reject(new DOMException('请求已中止','AbortError'));};
    const timer=setTimeout(()=>{signal?.removeEventListener('abort',cancel);resolve();},90);
    if(signal?.aborted)cancel();
    else signal?.addEventListener('abort',cancel,{once:true});
  });
}

export async function request(path, args={}, body=null, signal=null, raw=false) {
  const params = new URLSearchParams(Object.entries(args).filter(([,v])=>v!==null&&v!==undefined));
  const headers={Authorization:'Bearer '+(sessionStorage.getItem('visiontrack')||'')};
  const opts={headers,signal,cache:'no-store'};
  if(body!==null) {
    opts.method='POST';
    headers['Content-Type']=body instanceof Blob?'application/octet-stream':'application/json';
    opts.body=body instanceof Blob?body:JSON.stringify(body);
  }
  const url='/api/'+path+'?'+params;
  // Bound live reads even if an SSH connection stalls without closing the socket.
  // A POST can already have started work on the board, so never retry it here.
  const deadline=path==='status'?8000:path==='picture'||(path==='page'&&args.live)?15000:0;
  let timer,timedOut=false;
  const controller=deadline?new AbortController():null;
  const abort=()=>controller.abort();
  if(controller) {
    opts.signal=controller.signal;
    if(signal?.aborted)abort();
    else signal?.addEventListener('abort',abort,{once:true});
    timer=setTimeout(()=>{timedOut=true;abort();},deadline);
  }
  try {
    let res=await fetch(url,opts);
    for(let attempt=0;res.status===503&&body===null&&attempt<60;attempt++) {
      await res.text();
      await waitForIndex(opts.signal);
      res=await fetch(url,opts);
    }
    if(!res.ok) {
      const msg=await res.json().catch(()=>({error:'请求失败'}));
      const error=new Error(msg.error);error.status=res.status;throw error;
    }
    return await (raw?res.blob():res.json());
  } catch(error) {
    if(!timedOut)throw error;
    const timeout=new Error('读取超时');timeout.status=408;throw timeout;
  } finally {
    clearTimeout(timer);
    if(controller)signal?.removeEventListener('abort',abort);
  }
}
export const act = fn => async (...args) => {
  try {await fn(...args);} catch(e) {if(e.name!=='AbortError')notify(e.message);}
};
export async function download(ids,format) {
  const blob=await request('export',{ids:ids.join(','),format},null,null,true);
  saveBlob(blob,'visiontrack.'+format);
}
export function saveBlob(blob,name) {
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
export function chart(series,labels,unit='',max=null,seconds=[]) {
  const data=series.flat().filter(Number.isFinite);
  if(!data.length)return empty('没有可用采样');
  const ceiling=Math.max(max||0,Math.ceil(Math.max(...data)*(max?1:1.08)),1);
  const colors=['#00796e','#3270cf','#9967cc','#cf8912'],n=Math.max(...series.map(x=>x.length));
  const timed=seconds.length===n&&seconds.every((v,i)=>Number.isFinite(v)&&(!i||v>=seconds[i-1]));
  const stamps=timed?seconds:Array.from({length:n},(_,i)=>i+1);
  const start=stamps[0],span=stamps.at(-1)-start;
  const x=i=>8+784*(stamps[i]-start)/(span||1);
  const paths=series.map((values,i)=>{
    let d='',prev=false;
    values.forEach((v,j)=>{
      if(!Number.isFinite(v)){prev=false;return;}
      const y=135-125*v/ceiling;
      d+=(prev?'L':'M')+x(j).toFixed(1)+' '+y.toFixed(1)+'l.01 0';prev=true;
    });
    return '<path d="'+d+'" stroke="'+colors[i]+'" stroke-linecap="round" stroke-width="2.4" vector-effect="non-scaling-stroke" fill="none"/>';
  }).join('');
  const ticks=Math.min(4,n-1);
  const scale=Array.from({length:ticks+1},(_,i)=>num(start+span*i/(ticks||1),timed?1:0)+(timed?'s':''));
  const payload=JSON.stringify({series,unit,stamps,timed});
  return '<div class="graph" data-plot="'+esc(payload)+'"><div class="legend">'+
    labels.map((label,i)=>'<span style="--series:'+colors[i]+'">'+esc(label)+' <b>'+reading(series[i].at(-1),unit)+'</b></span>').join('')+
    '<small>末次采样</small></div><div class="plot"><div><span>'+ceiling+'</span><span>'+num(ceiling/2,ceiling%2)+'</span><span>0</span></div>'+
    '<svg tabindex="0" viewBox="0 0 800 144" preserveAspectRatio="none" role="img" aria-label="'+esc(labels.join('、'))+'。方向键查看各次采样。">'+
    '<path stroke="#e0e7ea" d="M0 10H800 M0 72.5H800 M0 135H800"/>'+paths+
    '<line class="cursor" y1="6" y2="138" stroke="#405060" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/></svg></div>'+
    '<div class="ticks">'+scale.map(v=>'<span>'+esc(v)+'</span>').join('')+'</div></div>';
}

function reading(value,unit) {
  return Number.isFinite(value)?num(value,1)+esc(unit):'—';
}

// Delegation keeps hover and keyboard inspection available across sample refreshes.
function inspectPoint(e) {
  const svg=e.target.closest?.('.plot svg');
  if(!svg)return;
  const graph=svg.closest('.graph');
  const {series,unit,stamps,timed}=(graph.points??=JSON.parse(graph.dataset.plot));
  const span=stamps.at(-1)-stamps[0],last=stamps.length-1;
  let i=last,reset=false;
  if(e.type==='keydown'){
    if(!['ArrowLeft','ArrowRight','Home','End','Escape'].includes(e.key))return;
    e.preventDefault();
    i=graph.index??last;
    if(e.key==='ArrowLeft')i=Math.max(i-1,0);
    if(e.key==='ArrowRight')i=Math.min(i+1,last);
    if(e.key==='Home')i=0;
    if(e.key==='End'||e.key==='Escape')i=last;
    reset=e.key==='Escape';
  }else if(e.type==='pointermove'){
    const rect=svg.getBoundingClientRect();
    const t=stamps[0]+span*((e.clientX-rect.left)/rect.width*800-8)/784;
    i=stamps.reduce((best,s,j)=>Math.abs(s-t)<Math.abs(stamps[best]-t)?j:best,0);
  }else{
    if(e.type==='pointerout'&&e.relatedTarget instanceof Node&&svg.contains(e.relatedTarget))return;
    reset=true;
  }
  graph.index=i;
  const marker=$('line',svg),x=8+784*(stamps[i]-stamps[0])/(span||1);
  marker.setAttribute('x1',x);marker.setAttribute('x2',x);
  graph.classList.toggle('inspecting',!reset);
  $('.legend small',graph).textContent=reset?'末次采样':timed?num(stamps[i],2)+' s':'样本 '+(i+1);
  $$('.legend b',graph).forEach((b,k)=>b.innerHTML=reading(series[k][i],unit));
}
for(const type of ['pointermove','pointerout','keydown','focusout'])document.addEventListener(type,inspectPoint);
