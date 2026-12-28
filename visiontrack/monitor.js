import {$,$$,act,btn,chart,count,empty,esc,icon,metricBar,modal,notify,num,option,pct,request,row,runName,stateTag,tag,title} from './ui.js';
import {scrollTable,stageTable} from './experiments.js';
import {dispatch} from './dispatch.js';
import {bindReference} from './reference.js';

const statusText={verified:'已核验',present:'文件存在',missing:'缺少权重',invalid:'登记无效',mismatch:'内容不符'};
const healthy=m=>['verified','present'].includes(m.status);
const modelStatus=m=>tag(statusText[m.status]||m.status,healthy(m)?m.status==='verified'?'':'neutral':'danger');

export async function mountModels(root,id,controls) {
  root.innerHTML=title('模型管理',btn('reference','量化对比','chart')+btn('develop','训练与转换','book')+btn('verify','核验权重','check','main'))+
    '<div class="model-view"><section class="panel"><div class="panel-head"><div class="inline"><h2>板端模型</h2>'+
    '<span class="tag" id="modelCount"></span></div><select id="family" aria-label="模型系列">'+
    option('','全部系列')+option('coco','COCO')+option('coco_e2e','COCO E2E')+option('traffic','交通检测')+option('osnet','OSNet')+'</select></div>'+
    '<div class="scroll"><table><thead><tr><th>模型与接口</th><th>输入尺寸</th><th>精度</th><th>大小</th><th>文件状态</th>'+
    '</tr></thead><tbody id="models"></tbody></table></div></section>'+
    '<section class="panel model-spec"><div class="panel-head"><h2>模型详情</h2>'+icon('layers')+'</div><div class="panel-body" id="spec"></div></section></div>';
  bindReference($('#reference',root),'traffic');
  let models=[],selected,scenarios=[];
  const family=$('#family'),verify=$('#verify');
  function choose(m) {
    selected=m.id;
    for(const tr of $$('[data-model]',root))tr.classList.toggle('selected',tr.dataset.model===m.id);
    const key=m.family==='osnet'?'osnet_model':'model';
    const supported=scenarios.filter(s=>s.controls[key]?.choices.includes(m.id));
    $('#spec').innerHTML='<h3>'+esc(m.name)+'　'+tag(m.precision)+'</h3><p class="hint">'+esc(m.details||'')+'</p>'+
      (m.error?'<p class="error">'+esc(m.error)+'</p>':'')+
      row('目标平台',(m.target||'—')+' · RKNN '+(m.runtime||'—'))+row('输入尺寸',m.width+' × '+m.height)+row('输出接口',m.interface)+
      row('模型编号',m.id)+row('类别数',m.classes??'—')+
      '<h3 class="section">张量约定</h3><pre>'+esc(JSON.stringify(m.outputs,null,1))+'</pre>'+
      '<h3>权重文件</h3><p class="mono hint">'+esc(m.path)+'</p><div class="bar">登记 SHA-256 '+modelStatus(m)+'</div>'+
      '<p class="hash hint">'+esc(m.sha256)+'</p>'+
      (controls.writable()&&healthy(m)&&supported.length?'<div class="field"><label for="useIn">运行场景</label><select id="useIn">'+
      supported.map(s=>option(s.id,s.title,s.id==='dual-replay')).join('')+'</select>'+btn('useModel','配置实验','sliders','main')+'</div>':
      '<p class="note">'+(controls.writable()?'当前没有可直接运行的场景。':'当前服务只读。')+'</p>');
    if($('#useModel'))$('#useModel').onclick=()=>controls.create($('#useIn').value,{params:{[key]:m.id}});
  }
  function draw() {
    const visible=models.filter(m=>!family.value||m.family===family.value);
    $('#modelCount').textContent=visible.length;
    $('#models').innerHTML=visible.map(m=>'<tr tabindex="0" data-model="'+esc(m.id)+'"><td><strong>'+esc(m.name)+'</strong><small>'+
      esc(m.interface)+' · '+esc(m.family)+'</small></td><td>'+esc(m.width)+' × '+esc(m.height)+'</td><td>'+esc(m.precision)+
      '</td><td>'+num(m.bytes?m.bytes/1048576:null,1)+' MiB</td><td>'+modelStatus(m)+'</td></tr>').join('');
    for(const tr of $$('[data-model]',root)){
      tr.onclick=()=>choose(visible.find(m=>m.id===tr.dataset.model));
      tr.onkeydown=e=>{if(e.key==='Enter')tr.click();};
    }
    if(visible.length)choose(visible.find(m=>m.id===selected)||visible[0]);
    else $('#spec').innerHTML=empty('没有匹配模型');
  }
  family.onchange=draw;
  verify.onclick=act(async()=>{
    verify.disabled=true;$('span',verify).textContent='逐份核验中…';
    try {
      models=await request('models',{verify:1});
      if(!root.isConnected)return;
      draw();notify(models.filter(m=>m.status==='verified').length+' / '+models.length+' 份权重的 SHA-256 一致');
    } finally {verify.disabled=false;$('span',verify).textContent='核验权重';}
  });
  $('#develop').onclick=()=>modal('训练、微调与模型转换',
    '<h3>Linux 开发主机</h3><p>在开发主机上准备数据、训练与微调，固定类别顺序、输入尺寸及量化校准集。按项目 model_lab 指引导出 ONNX，再用 RKNN-Toolkit2 转换到 rk3588。</p>'+
    '<h3>板端检查</h3><p>将权重与类别表登记到模型目录，核对文件摘要、张量布局与量化参数，先运行单图或裁剪测试，再进行视频与双路验收。</p>'+
    '<pre>bash scripts/dev.sh models --help\nbash scripts/dev.sh lab plan image\nbash scripts/dev.sh quality evaluate --help</pre>'+
    '<p class="hint">核验权重检查磁盘文件与登记摘要是否一致。实际推理与精度评估在独立实验中执行。</p>');
  [models,scenarios]=await Promise.all([request('models'),request('scenarios')]);
  selected='yolo26s_coco_int8';if(root.isConnected)draw();
}

const panel=(name,body,actions='')=>'<section class="panel"><div class="panel-head"><h2>'+esc(name)+'</h2>'+actions+'</div><div class="panel-body">'+body+'</div></section>';
const cores=[0,1,2];
const coreLabels=cores.map(i=>'NPU '+i);
const mono=n=>'<span class="mono">'+esc(n)+'</span>';
const fraction=v=>Number.isFinite(v)?Math.min(100,Math.max(0,v)):0;
function usage(label,v) {
  return '<div class="usage"><span>'+esc(label)+'</span><div class="meter"><i style="--width:'+fraction(v)+'%"></i></div><span>'+num(v,1)+'%</span></div>';
}
function present(v,unit='') {return Number.isFinite(v)?num(v,1)+unit:'—';}
function device(data) {
  const list=data.samples,s=list.at(-1),memory=s.memory_mib,temps=s.temperature_c||{};
  const seconds=list.map(r=>r.time-list[0].time);
  const used=memory.MemTotal-memory.MemAvailable;
  const lastTime=new Date(s.wall*1000).toLocaleTimeString('zh-CN',{hour12:false});
  const cpu=Object.entries(s.cpu).filter(([key])=>key!=='cpu');
  const readings=metricBar([['CPU 使用率',num(s.cpu.cpu,1),'%'],['内存使用量',num(used/1024,2),'GiB'],
    ['NPU 频率',num(s.npu_mhz,0),'MHz'],['SoC 温度',num(temps['soc-thermal'],1),'°C']]);
  const summary='<p class="hint">'+count(list.length)+' 次读取 · '+esc(lastTime)+' 更新 · 采样跨度 '+num(s.time-list[0].time,1)+' s</p>';
  return readings+'<div class="split section">'+panel('NPU 核心负载',chart(cores.map(i=>list.map(r=>r.npu[i])),coreLabels,'%',100,seconds)+summary+
    cores.map(i=>usage('Core '+i,s.npu[i])).join(''))+
    panel('CPU 与内存',chart([list.map(r=>r.cpu.cpu),list.map(r=>100*(1-r.memory_mib.MemAvailable/r.memory_mib.MemTotal))],
      ['全机 CPU','内存使用率'],'%',100,seconds)+'<p class="hint">可用 '+num(memory.MemAvailable/1024,2)+' / '+num(memory.MemTotal/1024,2)+' GiB</p>'+
      '<div class="cpu-grid">'+cpu.map(([key,value])=>usage(key,value)).join('')+'</div>')+
    panel('板端环境',row('处理器',data.arch)+row('内核',data.kernel)+row('NPU 驱动',data.npu_driver||'无权限或未加载')+
      row('USB 视频设备',data.cameras.join('、')||'无可用设备')+
      Object.entries(data.devices).map(([k,v])=>row(k,v?'设备节点存在':'不可见')).join(''))+
    panel('热传感器',Object.entries(temps).map(([k,v])=>row(k,present(v,' °C'))).join('')||empty('无传感器读数'))+'</div>';
}
function pipeline(samples) {
  const states=samples.map(s=>s.pipeline).filter(Boolean);
  if(!states.length)return '';
  const last=states.at(-1),seconds=states.map(r=>(r.sampled_ms-states[0].sampled_ms)/1000);
  const threads=new Map();
  for(const snapshot of states)for(const t of snapshot.threads||[])threads.set(t.tid,t);
  const coreTable=scrollTable(['NPU 核心','YOLO 检测','OSNet 特征'],(last.cores||[]).map(c=>['Core '+esc(c.core),count(c.detections),count(c.osnet_runs)]));
  const queueKeys=['packet_waiting','sync_waiting','detection_waiting','crop_waiting'];
  const rate=(index,key)=>states.slice(1).map((current,i)=>{
    const previous=states[i],delta=current.sampled_ms-previous.sampled_ms;
    const amount=current.channels?.[index]?.[key]-previous.channels?.[index]?.[key];
    return delta>=250&&amount>=0?1000*amount/delta:null;
  });
  const throughput=(last.channels||[]).map((channel,i)=>panel('相机 '+(i?'B':'A')+' · 区间帧率',
    chart(['valid_source_frames','inferred','window_predicted_frames','window_preview_frames'].map(k=>rate(i,k)),
      ['采集','检测','预览预测','本机预览'],' FPS',null,seconds.slice(1))+
    row('有效源帧 / 实际检测',count(channel.valid_source_frames)+' / '+count(channel.inferred))+
    row('已校正',count(channel.corrected)))).join('');
  const lanes=(last.channels||[]).map((channel,index)=>{
    const hist=states.map(x=>x.channels?.[index]);
    return panel('相机 '+(index?'B':'A')+' · 采样队列深度',chart(queueKeys.map(k=>hist.map(x=>x?.[k])),
      ['压缩包','同步','检测','特征'],'',null,seconds)+
      row('在途任务',count(channel.outstanding))+
      (channel.crop_capacity==null?'':row('特征排队 / 上限',count(channel.crop_waiting)+' / '+count(channel.crop_capacity)))+
      row('替换检测 / 特征',count(channel.detection_replaced)+' / '+count(channel.crop_replaced))+
      row('同步丢弃',count(channel.sync_dropped)));
  }).join('');
  return '<div id="pipeline" class="split section">'+throughput+'</div>'+
    '<p class="hint">按相邻采样的计量窗累计帧数差计算，省略不足 250 ms 的区间。预热和排空期间可能低于源帧率。</p>'+
    '<div class="split section">'+lanes+'</div><div id="npuJobs" class="section">'+
    panel('NPU 任务分配',coreTable+'<p class="hint">最近一次流水线采样时的累计任务，包含预热。Web 已发布 '+count(last.web_pairs)+' 对画面。</p>')+
    '</div><div class="section">'+panel('线程采样',scrollTable(['线程','TID','最后 CPU','状态','累计 CPU (ms)'],
      [...threads.values()].map(t=>[esc(t.name),esc(t.tid),esc(t.last_cpu),esc(t.state),num(t.cpu_ms,1)]))+
      '<p class="hint">保留采样范围内各线程最后一次读数。R 表示运行或就绪，S 表示可中断睡眠。</p>')+'</div>';
}
function timeline(record) {
  const periods=record.metrics?.minutes;
  if(record.status!=='completed'||!record.metrics?.window_complete||!(periods?.length>1))return '';
  const stamps=periods.map(p=>p.start_seconds+p.seconds);
  const base=periods.map(p=>p.detection_fps);
  const perCamera=periods[0].detections_by_channel.length===2;
  const series=perCamera?[base,...[0,1].map(i=>periods.map(p=>p.detections_by_channel[i]/p.seconds))]:[base];
  const labels=perCamera?['两路合计','相机 A','相机 B']:['实际检测'];
  const throughput=panel('实际检测帧率',chart(series,labels,' FPS',null,stamps));
  const latency=panel('检测延迟',chart(['p50','p95','p99'].map(k=>periods.map(p=>p.latency_ms[k])),
    ['P50','P95','P99'],' ms',null,stamps));
  const usage=key=>periods.map(p=>p.resources?.[key]);
  const load=panel('NPU 平均负载',chart(cores.map(i=>usage('npu'+i+'_percent')),coreLabels,'%',100,stamps));
  const temperature=panel('系统负载与温度',chart([usage('system_cpu_percent'),usage('temperature_peak_c')],
    ['全机 CPU 均值 (%)','SoC 峰值 (°C)'],'',100,stamps));
  const resource=periods.some(p=>p.resources);
  return '<section id="minuteStats"><p class="hint">每 60 秒统计一次，横轴为分段结束时刻，最后一段按实际时长计算。'+
    (perCamera?'检测按源帧时间分段。':'检测按到达时间分段。')+' 方向键可查看区间读数。</p>'+
    '<div class="split">'+throughput+latency+(resource?load+temperature:'')+'</div>'+
    '<div class="section panel"><div class="panel-head"><h2>分段明细</h2><span class="subtle">共 '+count(periods.length)+' 段</span></div>'+
    scrollTable(['时段 (s)','实检帧数','检测 FPS','P99 (ms)','整机 CPU','峰值 RSS (MiB)','峰值温度 (°C)'],
      periods.map(p=>[num(p.start_seconds,0)+' – '+num(p.start_seconds+p.seconds,Number.isInteger(p.seconds)?0:2),
        count(p.detected_frames),num(p.detection_fps,2),num(p.latency_ms.p99,2),present(p.resources?.system_cpu_percent,'%'),
        num(p.resources?.rss_peak_mib,2),num(p.resources?.temperature_peak_c,1)]))+'</div></section>';
}

function sampleView(samples,record) {
  const full=timeline(record),tail=sampled(samples,record);
  const note=samples.length&&!samples[0].verified&&record.status!=='running'?
    '<p class="note warn">没有采样文件摘要，以下采样未经完整性核验。</p>':'';
  if(!full)return note+tail;
  return note+'<div class="tabs" id="scopeSwitch"><button class="active" aria-pressed="true" data-window="full">全程趋势</button>'+
    '<button aria-pressed="false" data-window="tail">最近采样</button></div>'+full+'<section id="sampleTail" hidden>'+tail+'</section>';
}

function sampled(samples,record) {
  if(!samples.length&&record.kind.startsWith('single-')&&record.params?.trace===false) {
    const m=record.metrics||{};
    return '<p class="hint">未启用 Trace。资源按输出帧写入事件日志，缺少独立采样时间轴。'+
      (record.status==='running'?'结束后可查看汇总。':'以下为全程采样汇总。')+'</p>'+
      (record.status==='running'?'':metricBar([
        ['常驻内存峰值',num(m.rss_peak_mib,1),'MiB'],['温度峰值',num(m.temperature_peak_c,1),'°C'],
        ['文件描述符峰值',count(m.fd_peak)],['进程 CPU',num(m.cpu_percent,1),'%']]));
  }
  if(!samples.length)return empty('此记录没有资源采样');
  const seconds=samples.map(s=>(s.ms-samples[0].ms)/1000);
  const elapsed=samples.at(-1).ms-samples[0].ms;
  return '<p class="hint">最近 '+count(samples.length)+' 次实验采样 · 跨度 '+num(elapsed/1000,2)+' s · 横轴从首个保留样本起算，悬停或按左右键查看读数</p>'+
    '<div class="split">'+panel('NPU 利用率',chart(cores.map(i=>samples.map(s=>s.npu[i])),coreLabels,'%',100,seconds))+
    panel('系统负载与温度',chart([samples.map(s=>s.cpu),samples.map(s=>s.temperature==null?null:s.temperature/1000)],
      ['全机 CPU (%)','SoC (°C)'],'',100,seconds))+'</div><div class="section">'+
    (samples.some(s=>s.process_cpu!=null)?'<div class="split">'+
      panel('进程 CPU 占用',chart([samples.map(s=>s.process_cpu)],['100% = 一颗 CPU 核'],'%',null,seconds))+
      panel('进程常驻内存',chart([samples.map(s=>s.rss)],['RSS'],' MiB',null,seconds))+'</div>':
      panel('进程常驻内存',chart([samples.map(s=>s.rss)],['RSS'],' MiB',null,seconds)))+'</div>'+pipeline(samples);
}

function traceJumps({navigation:n}) {
  if(!n?.first)return '';
  const button=(id,label,to,ico='')=>'<button id="trace'+id+'" data-jump="'+esc(to)+'" '+
    (to==null?'disabled':'')+'>'+(ico?icon(ico):'')+label+'</button>';
  return '<div class="trace-jumps bar"><div class="inline">'+button('First','首帧',n.first)+
    button('Prev','上一帧',n.previous,'prev')+button('Next','下一帧',n.next,'next')+button('Last','末帧',n.last)+
    '</div><div class="inline">'+(n.slowest?button('Peak','全程最慢检测 · '+num(n.slowest.detection_ms)+' ms',n.slowest.frame_id,'pulse'):'')+
    (n.drop_frames?button('Drop','定位丢弃 · '+count(n.drop_frames)+' 帧',n.next_drop,'target'):'')+'</div></div>';
}

function traceBody(trace) {
  const f=trace.frames[0];
  const warnings=trace.diagnostics?.length?'<div class="note warn">'+trace.diagnostics.map(esc).join('<br>')+'</div>':'';
  const summary=metricBar([['采集总数',count(trace.captured),'帧'],['Trace 事件',count(trace.records),'条'],
    ['事件丢失',count(trace.lost),'条'],['未闭合',count(trace.unsettled),'帧']]);
  const resource=Object.entries({...trace.queues,...trace.pools});
  const queueTable=scrollTable(['队列 / 帧池','采样峰值','容量','最终深度','变化数','淘汰'],
    resource.map(([k,g])=>[esc(k),count(g.peak),count(g.capacity),count(g.depth),count(g.total),count(g.evicted)]));
  const threads=scrollTable(['线程','TID','NPU 掩码','事件','任务数','任务 (ms)','等待 (ms)','任务占比'],
    trace.threads.map(t=>[esc(t.name),esc(t.tid),esc(t.core_mask??'—'),count(t.events),count(t.tasks),num(t.task_ms),num(t.wait_ms),pct(t.busy_ratio)]));
  let spans=empty('没有找到这个帧编号');
  if(f) {
    const sorted=[...f.spans].sort((a,b)=>a.start_ms-b.start_ms);
    const min=Math.min(0,...sorted.map(s=>s.start_ms));
    const max=Math.max(1,f.terminal_ms||0,...sorted.map(s=>s.start_ms+s.duration_ms));
    spans='<p class="hint">源序号 '+esc(f.sequence)+'　检测 '+num(f.detection_ms)+' ms　校正 '+num(f.correction_ms)+
      ' ms　输出 '+num(f.output_ms)+' ms　终点 '+num(f.terminal_ms)+' ms　快照 '+esc(f.snapshot_id??'—')+'</p>'+
      (f.drops.length?'<div class="note warn">该帧存在丢弃事件 '+esc(JSON.stringify(f.drops))+'</div>':'')+
      scrollTable(['阶段','线程','资源','相对采集 (ms)','耗时 (ms)','相对时间　'+num(min)+' – '+num(max)+' ms'],sorted.map(s=>[
        esc(s.stage),mono(s.tid),esc(s.resource),num(s.start_ms,3),num(s.duration_ms,3),
        '<div class="spanline"><i style="left:'+fraction((s.start_ms-min)/(max-min)*100)+'%;width:'+fraction(s.duration_ms/(max-min)*100)+'%"></i></div>']));
  }
  return summary+warnings+'<div class="section">'+panel('帧生命周期',traceJumps(trace)+spans)+'</div>'+
    '<div class="section">'+panel('队列与帧池',queueTable+(resource.length?'<div class="section inline"><select id="resource" aria-label="队列或帧池">'+
      resource.map(([k])=>option(k,k)).join('')+'</select><span class="hint">横轴为相对 Trace 起点的秒数，时间戳乱序时按采样序号显示。峰值统计覆盖每条事件。</span></div><div id="gauge"></div>':''))+
    '</div><div class="section">'+panel('Trace 线程',threads)+'</div>';
}

export async function mountMonitor(root,id,controls) {
  root.innerHTML=title('服务监控',btn('resample','立即刷新','refresh'))+
    '<div class="monitor-selector"><div class="tabs"><button data-inspect="live">当前设备</button>'+
    '<button data-inspect="run">实验采样</button><button data-inspect="dispatch">双路调度</button><button data-inspect="trace">单帧 Trace</button></div>'+
    '<div class="actions"><span class="inline" id="samplePager" hidden>'+btn('samplePrev','上一页','prev','plain')+
    '<small id="sampleIndex"></small>'+btn('sampleNext','下一页','next','plain')+'</span>'+
    '<select id="sampleRun" aria-label="实验记录" hidden></select>'+
    '<label id="frameChooser" class="inline">帧号<input aria-label="帧号" type="number" id="frameId" min="1" max="9007199254740991" value="1"></label></div></div>'+
    '<div id="telemetry">'+empty('读取板端数据…')+'</div>';
  const pane=$('#telemetry'),runs=$('#sampleRun'),frame=$('#frameId');
  let mode=id?'run':'live',closed=false,revision=0,timer,fetching;
  // A cancelled fetch cannot stop a cold scan on the board. Keep one in flight
  // and read only the latest requested frame when its index becomes available.
  const traceController=new AbortController();
  let tracing=false;
  let history=[],page=0;
  const pager=$('#samplePager');
  const options=act(async(nextPage=0,focus='')=>{
    const n=++revision;
    clearTimeout(timer);
    fetching?.abort();
    fetching=new AbortController();
    // A frame edit must never supersede the directory request or reuse the
    // previous tab's run ID while the new selector is still being populated.
    runs.hidden=mode==='live';runs.disabled=true;frame.disabled=true;
    pager.hidden=true;$('#frameChooser').hidden=mode!=='trace';
    for(const b of $$('[data-inspect]'))b.classList.toggle('active',b.dataset.inspect===mode);
    if(mode!=='live'){
      pane.innerHTML=empty('读取实验目录…');
      let data;
      try {
        data=await request('history',{scope:mode==='trace'?'trace':'samples',
          kind:mode==='dispatch'?'dual':'',page:nextPage,size:100,focus},null,fetching.signal);
      } catch(e) {
        if(!closed&&n===revision&&root.isConnected)pane.innerHTML=empty(e.message+'，请点击立即刷新重试');
        return;
      }
      if(!root.isConnected||closed||n!==revision)return;
      history=data.items;page=data.page;
      const missing=focus&&!history.some(r=>r.run_id===focus);
      runs.innerHTML=(missing?'<option value="" disabled selected>这条记录不适用，请另选实验</option>':'')+
        history.map(r=>option(r.run_id,runName(r)+' · '+r.run_id.slice(-8),r.run_id===focus)).join('');
      runs.disabled=false;
      pager.hidden=data.total<=data.size;
      $('#sampleIndex').textContent=(page+1)+' / '+Math.ceil(data.total/data.size);
      $('#samplePrev').disabled=page===0;
      $('#sampleNext').disabled=(page+1)*data.size>=data.total;
    } else pane.innerHTML=empty('读取设备状态…');
    sample();
  });
  async function sample(start=null,width=500) {
    clearTimeout(timer);
    const n=++revision,key=runs.value;
    if(closed)return;
    frame.disabled=mode!=='trace'||runs.disabled||!key;
    fetching?.abort();
    fetching=new AbortController();
    const read=(route,params={})=>request(route,params,null,fetching.signal);
    const valid=()=>!closed&&root.isConnected&&n===revision;
    const liveRun=history.find(r=>r.run_id===key)?.status==='running';
    let refresh=mode==='live'||(mode==='run'&&liveRun);
    try {
      if(mode!=='live'&&!key){
        pane.innerHTML=empty(history.length?'该记录没有此类数据，请选择其他实验':'尚无适用的实验记录');
        return;
      }
      if(mode==='live') {
        const data=await read('device');
        if(valid())pane.innerHTML=device(data);
      } else if(mode==='run') {
        if(pane.dataset.sample!==key)pane.innerHTML=empty('读取本次实验采样…');
        pane.dataset.sample=key;
        let [samples,r]=await Promise.all([read('samples',{id:key}),read('report',{id:key})]);
        if(!valid())return;
        // The producer may have sealed the report between these two reads.
        if(samples[0]?.verified===null&&r.status!=='running') {
          samples=await read('samples',{id:key});
          if(!valid())return;
        }
        refresh=r.status==='running';
        pane.innerHTML=sampleView(samples,r)+'<section class="section panel panel-body"><div class="bar"><div class="inline">'+stateTag(r)+
          mono(key)+'</div>'+btn('report','实验报告','chart')+'</div>'+stageTable(r.metrics||{})+'</section>';
        for(const b of $$('[data-window]',pane))b.onclick=()=>{
          $('#minuteStats',pane).hidden=b.dataset.window!=='full';
          $('#sampleTail',pane).hidden=b.dataset.window!=='tail';
          for(const t of $$('[data-window]',pane)){
            t.classList.toggle('active',t===b);
            t.setAttribute('aria-pressed',String(t===b));
          }
        };
        $('#report').onclick=()=>controls.report(key);
      } else if(mode==='dispatch') {
        const record=history.find(r=>r.run_id===key);
        pane.innerHTML=empty('正在索引任务时间线…');
        if(record.status==='running'){
          const result=await read('report',{id:key});
          if(!valid())return;
          record.status=result.status;
        }
        const data=await read('dispatch',{id:key,start,width});
        if(valid())dispatch(pane,record,data,sample);
      } else {
        if(!frame.reportValidity()||!frame.value) {
          pane.innerHTML=empty('请输入有效的源帧号');
          return;
        }
        if(tracing) {
          pane.innerHTML=empty('正在建立 Trace 帧索引，完成后将定位到最新选择的帧…');
          return;
        }
        const jump=$('.trace-jumps',pane);
        if(!jump||jump.dataset.run!==key)pane.innerHTML=empty('正在建立 Trace 帧索引，长测首次打开需要一些时间…');
        const requested=frame.value;
        tracing=true;
        let trace;
        try {
          trace=await request('trace',{id:key,frame:requested},null,traceController.signal);
        } finally {
          tracing=false;
          if(!valid()&&!closed&&root.isConnected&&mode==='trace'&&!runs.disabled)sample();
        }
        if(!valid())return;
        pane.innerHTML='<div class="section inline">'+mono(key)+' · 源帧 '+esc(requested)+
          (trace.verified?tag('Trace 已核验'):tag('无 Trace 摘要','neutral'))+'</div>'+traceBody(trace);
        const jumps=$('.trace-jumps',pane);
        if(jumps){
          jumps.dataset.run=key;
          for(const b of $$('[data-jump]',jumps))b.onclick=()=>{
            if(!valid()||!b.dataset.jump)return;
            frame.value=b.dataset.jump;
            sample();
          };
        }
        const select=$('#resource');
        if(select) {
          select.onchange=()=>{
            const g=trace.queues[select.value]||trace.pools[select.value];
            $('#gauge').innerHTML=chart([g.series.map(s=>s[1])],[select.value],'',g.capacity,g.series.map(s=>s[0]/1000));
          };
          select.onchange();
        }
      }
    } catch(e) {
      if(valid())pane.innerHTML=empty(e.status===404?'这份记录没有可读的采样或 Trace 文件':e.message);
    } finally {
      if(valid()&&refresh)timer=setTimeout(sample,mode==='live'?1400:2400);
    }
  }
  $('#samplePrev').onclick=()=>options(page-1);
  $('#sampleNext').onclick=()=>options(page+1);
  for(const b of $$('[data-inspect]'))b.onclick=()=>{mode=b.dataset.inspect;options(0,runs.value||id);};
  runs.onchange=()=>{if(!runs.disabled)sample();};
  $('#resample').onclick=()=>options(page,runs.value||id);
  frame.oninput=frame.onchange=()=>{
    if(mode!=='trace'||runs.disabled||frame.disabled)return;
    ++revision;fetching?.abort();clearTimeout(timer);
    pane.innerHTML=empty('等待有效的源帧号…');
    timer=setTimeout(sample,220);
  };
  options(0,id);
  return {close(){closed=true;clearTimeout(timer);fetching?.abort();traceController.abort();}};
}
