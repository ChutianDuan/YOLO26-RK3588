import {$,$$,act,btn,empty,esc,icon,modal,notify,num,option,request,row,runName,stateTag,statusName,tag,title} from './ui.js';
import {mountPlayer,viewable} from './player.js';
import {configure,mountLab,openReport} from './experiments.js';
import {mountModels,mountMonitor} from './monitor.js';

const main=$('#main');
const routes={work:'推理工作台',models:'模型管理',lab:'测试评估',monitor:'服务监控'};
let page,requestId=0,current,status,pollTimer,polling=false,awaitingJob;
let connected=false,statusRevision=0,routeController,checking,renewSession=false;
const route=()=>location.hash.slice(1).split('/')[0]||'work';
const active=()=>!!status?.active;
const writable=()=>status&&!status.read_only;
const controls={open:openRun,create:act(create),start:act(start),cancel:act(stop),report:act(report),monitor,active,writable,
  status:()=>status};
for(const nav of $$('[data-icon]'))nav.insertAdjacentHTML('afterbegin',icon(nav.dataset.icon));

function navigate(name) {
  $('#dialog').close();
  if(location.hash==='#'+name)render();
  else location.hash=name;
}

function openRun(id) {
  awaitingJob=null;
  navigate('work/'+encodeURIComponent(id));
}
function monitor(id) {
  navigate('monitor/'+encodeURIComponent(id));
}
async function report(id) {
  await openReport(id,controls);
}
async function create(scenario='dual-replay',opts={}) {
  if(!connected)return notify('连接中断，请在恢复后再启动实验');
  if(!writable())return notify('当前服务只允许查看已有记录');
  if(active()||status.importing)return service();
  await configure(controls,scenario,opts);
}
async function start(job) {
  $('#dialog').close();
  ++statusRevision;
  connected=true;
  status={...status,active:true,job,batch:job.batch};connection();
  awaitingJob=!job.batch&&/^(dual|single)-/.test(job.kind)?{root:job.run_id,id:job.run_id}:null;
  if(awaitingJob)navigate('work/'+encodeURIComponent(job.run_id));
  else navigate('lab');
  refresh();
}
async function stop(id) {
  if(!connected)return notify('连接中断，请在恢复后核对任务编号');
  if(!active()||!id||status.job?.run_id!==id)return notify('任务已结束或已切换，请核对正在运行的实验');
  const button=$('#stopJob');
  await request('cancel',{}, {id});
  if(button?.isConnected)$('#dialog').close();
  notify('正在停止任务并回收板端资源');
  refresh();
}
function connection() {
  const service=$('#service');
  service.className='plain '+(connected?active()||status.importing?'busy':'ready':'offline');
  $('span',service).textContent=!connected?'未连接':active()?'实验运行中':status.importing?'导入中':status.read_only?'只读服务':'服务就绪';
  workActions();
}

function workActions() {
  if(current!=='work')return;
  const button=$('#new,#stop,#viewJob',main);
  if(!button)return;
  const id=status?.job?.run_id;
  // A historical player must never inherit the stop action for another experiment.
  const action=active()?(id&&page?.id===id?'stop':'viewJob'):'new';
  if(button.id!==action)button.outerHTML=action==='stop'?btn('stop',status.batch?'停止批次':'停止实验','stop','stop'):
    action==='viewJob'?btn('viewJob','查看运行任务','pulse'):btn('new','新建实验','plus');
  const target=$('#'+action,main);
  target.disabled=!connected||!writable();
  target.onclick=action==='stop'?()=>controls.cancel(id):action==='viewJob'?service:()=>controls.create();
  $('#import',main).disabled=!connected||!writable()||active()||status.importing;
}

function service() {
  // Let /status distinguish a network outage from rejected credentials.
  if(!connected)return refresh();
  const job=status.job;
  const body=row('连接地址',location.host)+row('服务权限',status.read_only?'只读':'运行与查看')+
    (status.batch?row('实验矩阵',status.batch.name+'  ·  '+status.batch.index+' / '+status.batch.ids.length)+
      row('批次状态',status.batch.status==='partial'?'未全部完成':statusName[status.batch.status]||'—'):'')+
    (job?'<div class="section bar"><h3>'+(active()?'当前任务':'上一次任务')+'</h3>'+stateTag(job)+'</div>'+
    row('实验场景',job.title)+row('实验编号',job.run_id)+
    (job.error?'<p class="error">'+esc(job.error)+'</p>':''):'<p class="hint">当前服务还没有启动实验，可从工作台选择已有记录。</p>')+
    '<div class="actions">'+btn('logout','退出连接','','plain')+
    (active()?btn('stopJob',status.batch?'停止批次':'停止实验','stop','stop'):'')+
    (job?btn('showJob',viewable(job)?'打开工作台':'查看实验','external','main'):'')+'</div>';
  const d=modal('服务状态',body);
  $('#logout',d).onclick=()=>{sessionStorage.removeItem('visiontrack');location.replace(location.pathname);};
  if(job)$('#showJob',d).onclick=()=>viewable(job)?openRun(job.run_id):controls.report(job.run_id);
  if(active())$('#stopJob',d).onclick=()=>controls.cancel(job.run_id);
}
$('#service').onclick=service;
$('#guide').onclick=()=>modal('使用指南',
  '<h3>01　运行双路推理</h3><p>点击新建实验，选择双路回放或两台独立 USB 摄像头。也可从导入媒体选择两份本地视频。实时画面需将 Web 帧率设为正值。</p>'+
  '<h3>02　核对目标与轨迹</h3><p>点击画面或目标行选中对象。L 为相机内编号，G 为跨镜行人编号。同一 G 号两路同色。使用显示阈值过滤低分框，从轨迹详情查看历史记录。</p>'+
  '<h3>03　定位事件</h3><p>空格播放或暂停，方向键逐帧，拖动下方时间轴跳转。事件日志可按跨镜关联、观测中断或异常帧筛选。实时预览只保留有限缓存，离线回放可读源帧。</p>'+
  '<h3>04　分析瓶颈</h3><p>在测试评估中按选择顺序比较实验。请先看输入、时钟和计量窗口。服务监控区分当前硬件读数与实验采样，单路 Trace 可下钻到具体帧。</p>'+
  '<div class="note">同源双路及受控夹具只用于验证流程。现场精度依赖独立摄像头、真值标注与标定。</div>');

async function choose() {
  const d=modal('切换回放记录','<div class="bar record-tools"><input id="searchRecord" type="search" maxlength="128" placeholder="搜索实验名称或编号" aria-label="搜索实验名称或编号">'+
    '<select id="recordType" aria-label="回放类型">'+option('','全部记录')+option('dual','双路')+option('single','单路')+
    option('file','文件复核')+option('camera','USB 实摄')+'</select></div><div class="record-list"></div>'+
    '<div id="recordPager" class="bar pager" hidden>'+btn('recordsPrev','上一页','prev','plain')+'<span class="hint"></span>'+
    btn('recordsNext','下一页','next','plain')+'</div>'+
    (writable()?'<div class="actions">'+btn('newHandoff','交接夹具','replay')+btn('newReplay','新建回放','plus','main')+'</div>':''));
  const query=$('#searchRecord',d),type=$('#recordType',d),list=$('.record-list',d),pager=$('#recordPager',d);
  let revision=0,page=0,timer;
  const load=act(async()=>{
    clearTimeout(timer);
    if(!query.isConnected||!d.open)return;
    const n=++revision;
    const data=await request('history',{scope:'records',page,size:25,kind:type.value,search:query.value},null,routeController.signal);
    if(n!==revision||!query.isConnected||!d.open)return;
    page=data.page;
    list.innerHTML=data.items.map((r,i)=>'<button class="record" data-pick="'+i+'"><div><b>'+esc(runName(r))+
      '</b><small>'+esc(r.run_id)+'</small></div>'+stateTag(r)+'</button>').join('')+
      '<div id="noRecords" class="empty" '+(data.total?'hidden':'')+'>'+
      (query.value||type.value?'没有匹配的回放':'尚无可播放的记录')+'</div>';
    for(const button of $$('[data-pick]',list))button.onclick=()=>openRun(data.items[button.dataset.pick].run_id);
    list.scrollTop=0;
    pager.hidden=data.total<=data.size;
    $('.hint',pager).textContent=(page+1)+' / '+Math.ceil(data.total/data.size)+'　共 '+data.total+' 条';
    $('#recordsPrev',pager).disabled=!page;
    $('#recordsNext',pager).disabled=(page+1)*data.size>=data.total;
  });
  query.oninput=()=>{++revision;page=0;clearTimeout(timer);timer=setTimeout(load,140);};
  type.onchange=()=>{page=0;load();};
  $('#recordsPrev',pager).onclick=()=>{page--;load();};
  $('#recordsNext',pager).onclick=()=>{page++;load();};
  if(writable()) {
    $('#newHandoff').onclick=()=>controls.create('dual-handoff');
    $('#newReplay').onclick=()=>controls.create();
  }
  await load();
}

async function mediaDialog(dropped) {
  if(!connected||active()||status.importing||!writable())return service();
  const clips=await request('media',{},null,routeController.signal);
  const d=modal('导入媒体','<form id="upload"><label class="field">图片或视频<input required type="file" id="file" accept=".jpg,.jpeg,.png,.mp4,.mov,.webm,.mkv,.avi"></label>'+
    '<p class="hint">选择可信的本地文件，最大 64 MiB。JPEG、PNG 原图保存在板端。视频只保留前 300 帧，等比缩放并补边到 800 × 600。</p>'+
    '<div id="videoOptions"><div class="form-grid"><label class="field">定速帧率（可选）<input id="fps" type="number" min="1" max="120" step="any" placeholder="使用视频时间戳"></label>'+
    '<label class="field">起始偏移 (ms)<input type="number" id="offset" min="0" max="86400000" step="any" value="0" required></label></div>'+
    '<label class="inline hint"><input id="avi" type="checkbox">另存等间隔 AVI，供文件跟踪和多路视频实验使用</label></div>'+
    '<div class="error" role="alert"></div><div class="actions">'+btn('doImport','导入本地媒体','upload','main')+'</div></form>'+
    '<h3 class="section">素材库　'+tag(clips.length)+'</h3><div id="clips"></div>');
  function drawClips() {
    $('#clips',d).innerHTML=clips.map((clip,i)=>{
      const still=clip.kind==='image';
      const desc=still?'原图 · '+clip.dimensions.join(' × '):clip.count+' 帧 · '+num(clip.fps,2)+' FPS · '+
          (clip.timeline==='pts'?'原始 PTS':'定速')+' · 偏移 '+num(clip.offset_ms,1)+' ms'+(clip.avi?' · 含 AVI':'');
      return '<button class="record" data-clip="'+i+'"><div><b>'+esc(clip.name)+'</b><small>'+esc(desc)+' · '+esc(clip.id.slice(-6))+
        '</small></div><span class="secondary">'+(still?'图片检测':'配置回放')+'</span></button>';
    }).join('')||empty('尚未导入媒体');
    for(const button of $$('[data-clip]',d))button.onclick=()=>{
      const c=clips[button.dataset.clip];
      controls.create(c.kind==='image'?'image':'dual-replay',{clip:c.id});
    };
  }
  drawClips();
  const submit=$('#doImport'),msg=$('.error',d);
  const picture=file=>/\.(jpe?g|png)$/i.test(file?.name||'');
  $('#file').onchange=()=>{
    const image=picture($('#file').files[0]);
    $('#videoOptions').hidden=image;
    for(const field of $$('#videoOptions input'))field.disabled=image;
  };
  if(dropped) {
    const data=new DataTransfer();
    data.items.add(dropped);
    $('#file').files=data.files;
    $('#file').onchange();
  }
  $('#upload').onsubmit=async e=>{
    e.preventDefault();msg.textContent='';
    const file=$('#file').files[0];
    if(file.size>64*1024*1024){msg.textContent='文件超过 64 MiB，可在板端用 media import 命令处理。';return;}
    submit.disabled=true;$('span',submit).textContent='正在导入…';
    try {
      const settings=picture(file)?{}:{offset:$('#offset').value,fps:$('#fps').value,avi:$('#avi').checked?1:0};
      const clip=await request('media',{name:file.name,...settings},file);
      if(status)status.importing=false;
      if(!d.open||!submit.isConnected)return;
      clips.unshift(clip);$('#file').value='';$('h3 .tag',d).textContent=clips.length;drawClips();
      msg.textContent=clip.kind==='image'?'已导入原图，可选择图片检测。':'已导入 '+clip.count+' 帧，可继续导入或选择回放。';
      msg.classList.add('secondary');$('#file').onchange();
    } catch(err){msg.classList.remove('secondary');msg.textContent=err.message;}
    finally {submit.disabled=false;$('span',submit).textContent='导入本地媒体';}
  };
}

async function firstRun(stage,signal) {
  if(!writable()) {
    stage.innerHTML='<section class="panel intro">'+icon('video')+'<h2>暂无可回放的记录</h2>'+
      '<p>当前为只读服务。可在测试评估中查看已完成的实验，或在服务监控中检查板端状态。</p>'+
      btn('showLab','查看实验','chart')+'</section>';
    $('#showLab').onclick=()=>navigate('lab');
    return;
  }
  const scenarios=await request('scenarios',{},null,signal);
  if(!stage.isConnected)return;
  // An empty history has nothing to switch to. Offer the board's local replay
  // only if its sources are available. The configuration dialog starts no job.
  const example=scenarios.find(item=>item.id==='dual-replay'&&item.ready);
  if(example) {
    $('#records').outerHTML=btn('example','示例回放','replay');
    $('#example').title='配置本机双路交通回放，确认后开始推理';
    $('#example').onclick=()=>controls.create(example.id,{params:{schedule:'shared',reid:true,web_fps:8}});
  }
  const sources=[['dual-camera','camera','两台 USB 摄像头 · MJPEG'],['single-camera','camera','单台 USB 摄像头 · MJPEG'],
    ['dual-replay','grid','两路视频 · 跨镜关联'],['single-replay','video','单路视频 · 防抖与跟踪'],['image','focus','单张图片 · 目标检测']];
  const choices=sources.map(([id,symbol,hint])=>{
    const s=scenarios.find(item=>item.id===id);
    if(!s)return '';
    return '<button class="record" data-preset="'+id+'">'+icon(symbol)+'<span><b>'+esc(s.title)+'</b><small>'+
      esc(hint)+'</small></span>'+tag(s.ready?'可配置':id.endsWith('camera')?'未就绪':'缺默认输入',s.ready?'':'neutral')+'</button>';
  });
  stage.innerHTML='<div class="work start"><section class="panel"><div class="panel-head"><h2 class="inline">'+
    icon('video')+'本地媒体</h2>'+tag('尚无回放记录','neutral')+'</div><div id="dropzone" class="intro">'+icon('upload')+
    '<h2>将图片或视频拖到此处</h2><p>选择本地文件或从素材库打开，确认导入后再配置实验。</p>'+
    btn('first','打开素材库','video','main')+'<small>JPG、PNG、MP4、MOV、WebM、MKV、AVI　·　最大 64 MiB</small></div></section>'+
    '<section class="panel"><div class="panel-head"><h2>选择场景</h2>'+icon('sliders')+'</div>'+
    '<div class="preset-list">'+choices.join('')+'</div></section></div>';
  $('#first').onclick=act(()=>mediaDialog());
  for(const choice of $$('[data-preset]',stage))choice.onclick=()=>controls.create(choice.dataset.preset);
  const zone=$('#dropzone');
  zone.ondragover=e=>{e.preventDefault();zone.classList.add('over');};
  zone.ondragleave=e=>{if(!zone.contains(e.relatedTarget))zone.classList.remove('over');};
  zone.ondrop=act(e=>{
    e.preventDefault();zone.classList.remove('over');
    const files=e.dataTransfer?.files;
    if(files?.length!==1)return notify('请每次选择一个文件。');
    return mediaDialog(files[0]);
  });
}

async function work(root,id,_,signal) {
  const button=btn('new','新建实验','plus');
  root.innerHTML=title('推理工作台',btn('records','回放记录','replay')+(writable()?button+btn('import','导入媒体','upload','main'):tag('只读','neutral')))+
    '<div id="stage">'+empty('加载实验记录…')+'</div>';
  $('#records').onclick=act(choose);
  if($('#import'))$('#import').onclick=act(()=>mediaDialog());
  workActions();
  const stage=$('#stage');
  if(!id) {
    const rows=(await request('history',{scope:'records',page:0,size:100},null,signal)).items;
    if(!root.isConnected)return;
    // Prefer interactive captures for first paint. Multi-minute soak archives
    // remain explicitly available through records and direct links.
    const short=r=>r.scenario==='dual-replay'&&r.status==='completed'&&r.metrics.window_seconds<=60&&r.metrics.detected_frames>0;
    const preferred=rows.find(r=>r.status==='running'&&r.run_id===status.job?.run_id&&active())||
      rows.find(r=>short(r)&&r.params?.reid&&r.metrics.detection_coverage>=.9)||
      rows.find(short)||rows.find(r=>r.scenario==='dual-replay'&&r.status==='completed')||
      rows.find(r=>r.scenario==='single-replay'&&r.status==='completed')||rows.find(r=>r.status!=='running')||rows[0];
    if(!preferred)return firstRun(stage,signal);
    id=preferred.run_id;
  }
  // History contains only summary counters. Load the same stages and attached
  // scores for the default selection as for an explicit link to this run.
  let r=status.job?.run_id===id&&active()?status.job:await request('report',{id},null,signal);
  if(!root.isConnected)return;
  if(!viewable(r)&&r.status!=='starting') {
    stage.innerHTML='<section class="panel panel-body"><div class="bar"><h2>'+esc(r.title)+'</h2>'+stateTag(r)+'</div>'+
      empty(r.error||'该记录仅包含实验结果，可在测试评估中查看指标。')+'<div class="actions">'+btn('openDetail','查看记录','chart')+'</div></section>';
    $('#openDetail').onclick=()=>controls.report(id);return;
  }
  if(r.status==='starting')r={...r,status:'running'};
  return mountPlayer(stage,r,act(choose),()=>render(r.run_id));
}

async function render(workId='') {
  if(!status)return;
  const revision=++requestId;
  routeController?.abort();routeController=new AbortController();
  page?.close?.();page=null;
  $('#notice').hidden=true;
  const name=Object.hasOwn(routes,route())?route():'work',id=location.hash.split('/')[1]||(name==='work'?workId:'');
  current=name;
  for(const link of $$('nav a')) {
    const on=link.hash==='#'+name;link.classList.toggle('active',on);
    if(on)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');
  }
  document.title='VisionTrack · '+routes[name];
  const root=document.createElement('div');
  main.replaceChildren(root);window.scrollTo(0,0);
  try {
    const loaded=await ({work,lab:mountLab,monitor:mountMonitor,models:mountModels})[name](root,id,controls,routeController.signal);
    if(revision===requestId) {
      page=loaded;workActions();reconcilePlayer();
    } else loaded?.close?.();
  } catch(e){
    if(revision===requestId){
      root.innerHTML=title(routes[name],btn('retry','重试','refresh'))+'<div class="panel">'+empty(e.message)+'</div>';
      $('#retry').onclick=()=>render(workId);
    }
  }
}

function login(message='') {
  const d=modal('连接 VisionTrack','<p>输入启动服务时生成的访问令牌，或直接打开终端中的完整链接。</p>'+
    '<form id="connect"><label class="field">访问令牌<input id="key" type="password" required autocomplete="off"></label>'+
    '<p class="error">'+esc(message)+'</p><div class="actions">'+btn('submit','连接服务','check','main')+'</div></form>');
  $('#connect').onsubmit=e=>{
    e.preventDefault();sessionStorage.setItem('visiontrack',$('#key').value.trim());
    renewSession=true;d.close();refresh();
  };
}
// A lost poll may span a complete run, a reconnect or even a server restart.
// Settle the mounted record by ID, never by whichever job happens to be last.
async function reconcilePlayer() {
  const view=page,job=status?.job;
  if(!connected||current!=='work'||!view?.live||checking===view)return;
  if(awaitingJob?.id===view.id&&job?.parent===awaitingJob.root&&job.run_id!==view.id){
    awaitingJob.id=job.run_id;
    navigate('work/'+encodeURIComponent(job.run_id));
    return;
  }
  if(active()&&job?.run_id===view.id)return;
  checking=view;
  try {
    const result=job?.run_id===view.id?job:await request('report',{id:view.id},null,routeController.signal);
    if(page!==view||!connected||['running','starting'].includes(result.status))return;
    if(awaitingJob?.id===view.id)awaitingJob=null;
    if(!viewable(result))render(view.id);
    else await view.finished(result);
  } catch(e) {
    if(page!==view||e.name==='AbortError')return;
    if(e.status===404)render(view.id);
    else if(!view.live)notify(e.message);
  } finally {if(checking===view)checking=null;}
}

async function refresh() {
  if(polling)return;
  polling=true;clearTimeout(pollTimer);
  const revision=statusRevision,old=status,wasConnected=connected;
  try {
    const next=await request('status');
    if(revision!==statusRevision)return; // A local launch superseded this GET.
    status=next;connected=true;
  } catch(e) {
    if(revision!==statusRevision)return;
    connected=false;connection();
    if(e.status===401) {
      if(!$('#connect')||!$('#dialog').open)login(sessionStorage.getItem('visiontrack')?e.message:'');
      return;
    }
    if(!current)main.innerHTML=empty('服务连接中断，正在重试…');
    return;
  } finally {
    polling=false;
    if(!($('#dialog').open&&$('#connect')))
      pollTimer=setTimeout(refresh,revision!==statusRevision?0:active()?850:3500);
  }
  connection();
  const job=status.job;
  if(renewSession||!current||old?.read_only!==status.read_only||(!wasConnected&&$('#retry',main))){
    renewSession=false;render(page?.id);
  }
  else if(current==='work')reconcilePlayer();
  else if(current==='lab'&&(!wasConnected||old?.active!==active()||old?.job?.run_id!==job?.run_id))
    page?.reload?.();
  if(old?.active&&!active()&&job&&(job.run_id===old.job?.run_id||job.parent===old.job?.run_id||old.batch?.ids?.includes(job.run_id))){
    notify(status.batch?'批次 '+status.batch.name+(status.batch.status==='completed'?' 全部完成':' 已停止，请检查记录'):
      job.status==='completed'?'实验完成 · '+job.title:job.title+' · '+(job.error||'实验已结束'));
  }
}
window.addEventListener('hashchange',()=>{
  if(awaitingJob&&location.hash!=='#work/'+encodeURIComponent(awaitingJob.id))awaitingJob=null;
  render();
});
refresh();
