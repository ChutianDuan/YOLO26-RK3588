import {$,$$,act,btn,count,download,empty,esc,icon,metricBar,modal,notify,num,option,pct,request,row,runName,saveBlob,stateTag,tag,title} from './ui.js';
import {viewable,groupLabel,missLabel} from './player.js';
import {bindReference} from './reference.js';

const labels={
  model:'检测模型',warmup_seconds:'预热 (s)',benchmark_seconds:'计量窗口 (s)',web_fps:'Web 帧率上限',schedule:'NPU 调度',
  reid:'行人跨镜关联',osnet_model:'特征模型',osnet_interval_ms:'OSNet 派发间隔 (ms)',osnet_queue_depth:'每路裁剪队列深度',sync_tolerance_ms:'配对容差 (ms)',core_masks:'NPU 核掩码',detect_fps:'检测上限 (FPS)',
  max_predict_ms:'最长预测 (ms)',stabilize:'视频防抖',stabilize_alpha:'防抖平滑系数',queue_policy:'推理队列策略',infer_depth:'推理队列深度',
  surface_count:'帧池容量',packet_policy:'压缩包队列',worker_affinity:'工作线程绑核',a76:'进程绑定大核',ordered_results:'结果按序提交',
  cpu_copy:'CPU 复制',stream:'本机 UDP 编码输出',stream_bitrate:'编码码率 (bit/s)',trace:'记录 Trace',trace_capacity:'Trace 容量',
  sample_ms:'采样周期 (ms)',replay_paced:'按时间戳回放',reconnect_attempts:'断流重连次数',max_frames:'采集帧数',snapshot:'首帧存图',
  annotated:'保存标注画面',use_letterbox:'等比缩放与补边',conf_threshold:'候选置信度阈值',video_tracking:'ByteTrack 目标跟踪',video_flow:'LK 光流辅助',
  video_model_async:'异步推理',stride_mode:'检测间隔',lk_scale:'光流尺度',duration_seconds:'运行时长 (s)',track_max_age_ms:'轨迹保留 (ms)',
  decoder:'文件解码',decode_threads:'每路软解线程数',record:'录制结果',preview:'本机预览',preprocess:'预处理',lk_preprocess:'光流预处理'
};
const terms={opencv:'OpenCV 软解',mpp:'MPP · H.264',shared:'共享三核',dedicated:'独占分配',true:'开启',false:'关闭',latest:'只取最新',oldest:'淘汰最旧',auto:'自动',
  fifo:'FIFO',spsc:'SPSC',dynamic:'动态',fixed:'固定'};
const translate=v=>terms[v]??String(v??'—');
const limit={benchmark_seconds:600,warmup_seconds:60,duration_seconds:600,trace_capacity:65536,max_frames:6000};
const basic=['model','schedule','core_masks','warmup_seconds','benchmark_seconds','web_fps','sync_tolerance_ms','reid','osnet_model','detect_fps',
  'stabilize','trace','queue_policy','infer_depth','duration_seconds','decoder','decode_threads','conf_threshold','video_tracking','video_flow','annotated','max_frames','snapshot'];

function input(key,field,value) {
  const attr='data-param="'+esc(key)+'" id="p-'+esc(key)+'" title="'+esc(key)+'"';
  const select=field.type==='choice'||field.type==='boolean';
  const choices=field.choices||[true,false];
  const control=select?'<select '+attr+'>'+choices.map(x=>option(x,translate(x),x===value)).join('')+'</select>':
    '<input type="number" required '+attr+' min="'+Math.max(field.min,key==='duration_seconds'?.1:0)+'" max="'+
    Math.min(field.max,limit[key]??field.max)+'" step="'+(field.type==='integer'?1:'any')+'" value="'+esc(value)+'">';
  return '<label class="field">'+esc(labels[key]||key)+control+'</label>';
}

export async function configure(controls,scenario,opts) {
  const [scenarios,clips]=await Promise.all([request('scenarios'),request('media')]);
  const d=modal('新建实验','<form id="experiment"><label class="field">运行场景<select id="scenario">'+
    scenarios.map(s=>option(s.id,s.title+(s.ready?'':' · 未就绪'),scenario===s.id)).join('')+'</select></label>'+
    '<div id="config"></div><div class="error" role="alert"></div><div class="actions">'+
    '<button type="button" id="defaults">恢复默认</button>'+btn('run','开始实验','play','main')+'</div></form>',true);
  const form=$('#experiment'),holder=$('#config'),err=$('.error',form),start=$('#run');
  const get=()=>scenarios.find(s=>s.id===$('#scenario').value);
  const field=key=>$('#p-'+key);
  const replay=s=>['single-replay','dual-replay'].includes(s.id);
  const picture=s=>['image','model-bench'].includes(s.id);
  function update() {
    const s=get(),clip=$$('#config [data-input]');
    const custom=clip.some(n=>n.value);
    const full=custom&&(s.id==='multi-video'||clip.every(n=>n.value));
    if(clip.length) {
      $('#clipHelp').textContent=!custom?s.description:!full?'请为每个通道选择一份素材。':
        picture(s)?'按原始图片尺寸解码。':!replay(s)?
        '使用 800 × 600 等间隔 AVI，文件从第 0 帧开始，忽略回放起始偏移。'+(s.id==='multi-video'?'按选择顺序连续编号，空位跳过。':''):
        clip.length===2&&clip[0].value===clip[1].value?'相同视频会按两个独立实例回放，用于验证流程与性能。':'按导入时的时间轴回放。请核对起始偏移与实际拍摄时间。';
    }
    start.disabled=(custom&&!full)||(!s.ready&&!full);
    $('#unavailable').hidden=s.ready||full;
    if(field('reid'))for(const key of ['osnet_model','osnet_interval_ms','osnet_queue_depth'])
      field(key).disabled=field('reid').value==='false';
    if(field('decoder')){
      if(custom)field('decoder').value='opencv';
      field('decoder').disabled=custom;
      const mpp=field('decoder').value==='mpp';
      if(mpp)field('decode_threads').value=1;
      field('decode_threads').disabled=mpp;
    }
    if(field('video_tracking')) {
      const tracking=field('video_tracking').value==='true';
      const flow=tracking&&field('video_flow').value==='true';
      field('video_flow').disabled=!tracking;
      for(const name of ['detect_fps','lk_scale','video_model_async','stride_mode'])field(name).disabled=!flow;
      if(!flow)field('detect_fps').value=0;
    }
    if(field('queue_policy')?.value==='latest'){field('infer_depth').value=1;field('infer_depth').disabled=true;}
    else if(field('infer_depth'))field('infer_depth').disabled=false;
    if(field('warmup_seconds')) {
      const fullClip=+field('benchmark_seconds').value===0;
      if(fullClip)field('warmup_seconds').value=0;
      field('warmup_seconds').disabled=fullClip;
    }
  }
  function fill(prefill={}) {
    const s=get(),p={...s.params,...prefill.params};
    if(s.id==='single-camera'&&prefill.params?.web_fps==null)p.web_fps=8;
    if(prefill.clip&&replay(s))p.benchmark_seconds=0;
    const media=clips.filter(m=>replay(s)?m.kind!=='image':picture(s)?m.kind==='image':
      ['video','multi-video'].includes(s.id)&&m.avi);
    const channels=s.id==='dual-replay'?['相机 A','相机 B']:s.id==='multi-video'?
      ['视频 1','视频 2','视频 3','视频 4']:[picture(s)?'图片':replay(s)?'相机 A':'文件视频'];
    const sources=media.length?'<div class="form-grid">'+channels.map((c,i)=>
      '<label class="field">'+c+'<select data-input="'+i+'">'+option('',s.id==='multi-video'?'留空 · 全部留空时用场景默认':'场景默认输入')+
      media.map(m=>option(m.id,m.name+' · '+m.id.slice(-6)+(replay(s)?' · '+m.count+' 帧 · +'+num(m.offset_ms,0)+' ms':''),
        m.id===prefill.clip)).join('')+
      '</select></label>').join('')+'</div>':'';
    const keys=Object.keys(s.controls).filter(k=>k!=='preview');
    const fields=(arr)=>'<div class="form-grid">'+arr.map(k=>input(k,s.controls[k],p[k])).join('')+'</div>';
    const extra=keys.filter(k=>!basic.includes(k));
    holder.innerHTML=sources+'<p class="hint" id="clipHelp">'+esc(s.description)+'</p>'+
      '<div class="note warn" id="unavailable">'+esc(s.reason)+'</div>'+
      fields(keys.filter(k=>basic.includes(k)))+(extra.length?'<details><summary>高级参数</summary>'+fields(extra)+'</details>':'')+
      (fieldHint(s));
    err.textContent='';update();
  }
  function fieldHint(s) {
    const text=[];
    if(s.kind.endsWith('replay'))text.push('计量窗口填 0 可读至素材结束，使用自选视频时建议选择此项。');
    if('web_fps' in s.params)text.push('Web 帧率为 0 时关闭压缩帧缓存，实摄只记录数据。');
    if('detect_fps' in s.params)text.push('检测上限填 0 表示每帧尝试检测。');
    if(s.id==='multi-video')text.push('MPP 文件解码仅用于兼容的 H.264 MOV / MP4。导入的 AVI 使用 OpenCV。');
    if(s.id==='video')text.push('关闭光流或跟踪时逐帧同步检测，保留跟踪可独立测量 ByteTrack。');
    if('stream' in s.params)text.push('开启编码会向板端 127.0.0.1:12340 发送码流。');
    if('reconnect_attempts' in s.params)text.push('开始后会占用本机摄像头。重连成功后会创建新的独立记录。');
    if(['video','multi-video'].includes(s.id))text.push('要使用自选文件，导入视频时请勾选另存 AVI。原分辨率视频可在板端使用 --input。');
    return text.length?'<p class="hint">'+text.join('')+'</p>':'';
  }
  fill(opts);
  $('#scenario').onchange=()=>fill({clip:opts?.clip});$('#defaults').onclick=()=>{opts={};fill();};
  holder.onchange=update;
  holder.addEventListener('invalid',e=>{const section=e.target.closest('details');if(section)section.open=true;},true);
  form.onsubmit=async e=>{
    e.preventDefault();err.textContent='';start.disabled=true;
    const s=get(),params={};
    for(const f of $$('[data-param]',form)){
      const key=f.dataset.param,type=s.controls[key].type;
      params[key]=type==='choice'?f.value:type==='boolean'?f.value==='true':Number(f.value);
    }
    const selected=$$('[data-input]',form).map(x=>x.value).filter(Boolean);
    try {
      const job=await request('run',{}, {scenario:s.id,params,...(selected.length?{clips:selected}:{})});
      d.close();await controls.start(job);
    } catch(e){err.textContent=e.message;update();}
  };
}

const columnNames={capture_fps:'采集 FPS',detection_fps:'检测 FPS',prediction_fps:'预测 FPS',output_fps:'画面输出 FPS',
  web_output_fps:'Web 输出 FPS',encoded_fps:'编码 FPS',model_fps:'模型 FPS',detection_coverage:'检测覆盖率',drop_rate:'未处理帧占比',
  unique_output_fps:'去重输出 FPS',unique_output_frames:'去重输出帧',repeated_frames:'重复画面帧',recorded_frames:'录制帧',decoded_frames:'解码可用帧',
  valid_frames:'有效帧',detected_frames:'检测帧',corrected_frames:'校正帧',prediction_frames:'预测帧',output_frames:'画面输出帧',
  detection_p50_ms:'检测 P50 (ms)',detection_p95_ms:'检测 P95 (ms)',detection_p99_ms:'检测 P99 (ms)',output_p99_ms:'画面输出 P99 (ms)',
  sync_p50_ms:'全程配对偏差 P50 (ms)',sync_p95_ms:'全程配对偏差 P95 (ms)',sync_p99_ms:'全程配对偏差 P99 (ms)',sync_max_ms:'全程配对最大偏差 (ms)',
  cpu_percent:'进程 CPU (%)',system_cpu_percent:'全机 CPU (%)',npu0_percent:'NPU 0 (%)',npu1_percent:'NPU 1 (%)',
  npu2_percent:'NPU 2 (%)',rss_peak_mib:'RSS 峰值 (MiB)',temperature_peak_c:'温度峰值 (°C)',processing_ms:'处理时间 (ms)'};
const stageNames={decode:'解码',surface_wait:'解码面等待',rga:'RGA',queue:'排队',rknn:'RKNN',input_bind:'输入绑定',infer:'模型推理',output_copy:'输出复制',
  postprocess:'后处理',track:'跟踪',reorder:'结果重排',preprocess:'预处理',stabilization:'防抖',osnet:'OSNet',
  arrival_to_output:'到达至输出',arrival_to_detection:'到达至检测',capture_to_detection:'采集至检测',capture_to_output:'采集至输出',
  detector:'BGR 至检测框',flow:'LK 光流',tracker:'轨迹更新',queue_wait:'队列等待',source_to_result:'源帧至结果',association_age:'源帧至关联',
  detection_to_association:'检测至关联',first_assignment:'首框至首次分配',detection_to_first_assignment:'首框检测至首次分配',
  feature_to_association:'特征至关联',output_get:'获取输出',rknn_run:'RKNN 调用',web_write:'Web 画面写入'};
const value=(k,v)=>['detection_coverage','drop_rate'].includes(k)?pct(v):k.endsWith('_frames')?count(v):num(v);
const times=r=>r.started_at?.slice(5,19).replace('T',' ')||'—';
const historyTitle=r=>esc(r.title||r.scenario);
export const scrollTable=(header,rows)=>'<div class="scroll"><table><thead><tr>'+header.map(h=>'<th>'+esc(h)+'</th>').join('')+
  '</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(cell=>'<td>'+cell+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
export function stageTable(m) {
  const stages=Object.entries(m.stages||{});
  if(!stages.length)return '';
  const highest=Math.max(1,...stages.map(([,s])=>s.p95||0));
  return '<h3 class="section">流水线耗时 · ms</h3>'+scrollTable(['阶段','样本','均值','P50','P95','P99','峰值'],
    stages.map(([k,s])=>[esc(stageNames[k]||k),count(s.count),num(s.mean),num(s.p50),
      '<div class="conf"><div class="meter stage"><i style="--width:'+((s.p95||0)*100/highest)+'%"></i></div>'+num(s.p95)+'</div>',
      num(s.p99),num(s.max)]));
}

function warnings(r) {
  const m=r.metrics||{};
  const warnings=[...(m.warnings||[])];
  if(m.thresholds_passed===false)warnings.unshift('实验已记录，原生性能阈值未通过。');
  if(m.window_complete===false)warnings.unshift('计量窗口不完整，不能直接作回归判定。');
  if(r.error)warnings.unshift(r.error);
  return warnings.length?'<div class="note warn">'+[...new Set(warnings)].map(esc).join('<br>')+'</div>':'';
}
const scoreType=mode=>({detection:'检测',tracking:'局部跟踪',global:'跨镜身份'})[mode]||mode;
const scoreLabel=k=>({precision:'精确率',recall:'召回率',ground_truth:'真值目标数',predictions:'预测数',true_positives:'正确匹配',
  false_positives:'误报',false_negatives:'漏报',f1:'F1',map50:'mAP50',map50_95:'mAP50–95',idf1:'IDF1',mota:'MOTA',
  id_switches:'身份切换',fragments:'轨迹分段',mean_matched_iou:'匹配 IoU 均值',mean_jitter_px:'抖动均值 (px)',
  longest_miss_labels:'最长连续缺失',cross_precision:'跨镜精确率',cross_recall:'跨镜召回率',cross_f1:'跨镜 F1'})[k]||k;
function quality(r) {
  const binding=q=>{
    const sources=Object.values(q.source_binding||{});
    return sources.length&&sources.every(src=>src.verified)?'标注来源已核对':'标注来源未核验';
  };
  return (r.quality||[]).map(q=>'<h3 class="section">精度 · '+esc(scoreType(q.options.mode))+'</h3><p class="hint">'+esc(q.dataset)+
    '　·　'+count(q.labeled_frames)+' 帧标注　·　'+(q.prediction_verified?'预测摘要已核对':'预测摘要缺失')+'　·　'+binding(q)+'</p><div class="form-grid">'+
    Object.entries(q.metrics).map(([k,v])=>row(scoreLabel(k),Number.isInteger(v)?count(v):num(v,4))).join('')+
    '</div>'+(Object.keys(q.link_groups||{}).length?'<h3 class="section">身份标注核验</h3>'+
      scrollTable(['观测分组','判断正确','身份判错','观测缺失'],Object.entries(q.link_groups)
        .map(([group,results])=>[esc(groupLabel(group)),count(results.correct),count(results.wrong),count(results.missing)]))+
      '<p class="hint">两端均有匹配时才判断身份关系。分组是待核验的标注对，可能复用同一次观测。</p>'+
      (Object.keys(q.missing_endpoints||{}).length?'<h3 class="section">未匹配端点</h3><div class="form-grid">'+
        Object.entries(q.missing_endpoints).map(([k,n])=>row(missLabel(k),count(n))).join('')+
        '</div><p class="hint">每对最多计两端。同一观测用于多对时会分别计数。合格框需同时满足类别、置信度及 IoU 阈值。</p>':''):'')+
    '<details><summary>评分条件与输入核验</summary><pre>'+
    esc(JSON.stringify({options:q.options,sources:q.source_binding},null,2))+'</pre></details>').join('');
}
function exports() {
  return '<select id="format" aria-label="导出格式">'+['csv','md','json'].map(k=>option(k,k.toUpperCase())).join('')+'</select>'+
    btn('export','导出','download');
}
function setupExport(root,getIds) {
  $('#export',root).onclick=act(async()=>{
    const ids=getIds();
    if(!ids.length)return notify('先选择一份实验记录');
    await download(ids,$('#format',root).value);
  });
}
export const hasSamples = r=>['native','archive'].includes(r.origin)&&/^(dual|single)-/.test(r.kind)&&
  !['failed','invalid'].includes(r.status);

export async function openReport(id,controls) {
  const r=await request('report',{id}),m=r.metrics||{};
  const chartable=hasSamples(r);
  const canReview=controls.writable()&&!r.review&&r.origin==='native'&&r.status==='completed'&&
    ['image','video'].includes(r.kind)&&m.valid_frames<=1800;
  const items=[m,...(m.channels||[])];
  const keys=Object.keys(columnNames).filter(k=>items.some(c=>Number.isFinite(c[k])));
  const d=modal(r.title||'实验详情','<div class="bar">'+stateTag(r)+'<span class="mono">'+esc(id)+'</span></div>'+
    warnings(r)+'<p class="hint">计量窗口 '+num(m.window_seconds,3)+' s　·　'+
    (Number.isFinite(m.common_media_seconds)?'各路共同媒体时长 '+num(m.common_media_seconds,3)+' s　·　':'')+
    '时钟 '+esc(m.clock||'未提供')+'　·　'+
    (m.thresholds_passed==null?'未设置性能阈值':m.thresholds_passed?'性能阈值通过':'性能阈值未通过')+'</p>'+
    (r.post_run_verified!=null?'<p class="hint">运行后文件复核'+(r.post_run_verified?'通过':'失败')+
      '　·　'+num(r.post_run_seconds,3)+' s，计量窗口外'+(r.kind.endsWith('camera')||r.kind==='camera-yuyv'?'，实摄只核对设备路径':'')+'</p>':'')+
    (r.kind==='multi-video'?'<p class="hint">画面输出包含重复帧。去重输出按每路的源帧号变化计数，预测和检测另列。</p>':'')+
    (m.frame_sync?.matched_pairs!=null?'<p class="hint">全程匹配 '+count(m.frame_sync.matched_pairs)+' 对，A / B 同步丢弃 '+
      (m.channels||[]).map(c=>count(c.drops?.sync_dropped)).join(' / ')+' 帧。配对偏差只统计成功匹配的帧对，包含预热。</p>':'')+
    (m.detection_percentile_source==='file_detector'?'<p class="hint">检测延迟从输入 BGR 图像计至返回检测框，包含预处理、推理和后处理。文件解码、队列和跟踪单列。</p>':'')+
    (keys.length?scrollTable(['指标','整体',...items.slice(1).map((c,i)=>'通道 '+(c.id??i))],
      keys.map(k=>[columnNames[k],...items.map(c=>value(k,c[k]))])):'')+stageTable(m)+quality(r)+
    '<details><summary>场景参数与命令</summary><div class="form-grid">'+Object.entries(r.params||{}).map(([k,v])=>row(labels[k]||k,translate(v))).join('')+
    '</div><pre>'+esc(JSON.stringify(r.command||[],null,2))+'</pre></details>'+
    '<details><summary>输入、版本与指标原文</summary><pre>'+esc(JSON.stringify({inputs:r.inputs,fingerprint:r.fingerprint,metrics:m},null,2))+'</pre></details>'+
    (canReview?'<p class="hint">可从实验的原文件生成逐帧复核画面，按原始帧号对齐。此操作占用板端存储，独立于推理计时。</p>':'')+
    '<div class="actions">'+exports()+(chartable?btn('monitorRun','查看采样','pulse'):'')+
    (canReview?btn('prepare','生成回放','play','main'):'')+
    (viewable(r)?btn('review','查看回放','play','main'):'')+'</div>',true);
  if(chartable)$('#monitorRun').onclick=()=>controls.monitor(id);
  if(viewable(r))$('#review').onclick=()=>controls.open(id);
  if(canReview)$('#prepare').onclick=act(async e=>{
    const button=e.currentTarget;
    button.disabled=true;button.textContent='正在复核文件并解码…';
    try {
      await request('review',{}, {id});
      if(d.open&&button.isConnected)controls.open(id);
      else notify('复核画面已写入回放记录');
    } finally {
      button.disabled=false;button.textContent='生成回放';
    }
  });
  setupExport(d,()=>[id]);
}

// A new baseline requires a fresh comparison. Deltas and gates are calculated
// by the same backend as lab compare, including per-camera missing evidence.
function comparisonView(runs,deltas) {
  const channels=[...new Set(runs.flatMap(r=>(r.metrics.channels||[]).map(c=>c.id)))].sort();
  const stages=runs.some(r=>Object.keys(r.metrics.stages||{}).length);
  const scores=runs[0].quality||[];
  const options=option('overall','整体指标')+channels.map(n=>option(n,'通道 '+n)).join('')+
    (stages?['p50','p95','p99','mean'].map(p=>option(p,'阶段 '+(p==='mean'?'均值':p.toUpperCase()))).join(''):'')+
    scores.map((s,i)=>option('score'+i,'评分 '+(i+1)+' · '+scoreType(s.options.mode)));
  const changed=[...new Set(deltas.flatMap(d=>Object.keys(d.changes)))];
  const key=i=>i?'实验 '+i:'基准';
  const describe=r=>(changed.length?changed:['model','schedule']).filter(k=>k in r.params)
    .map(k=>(labels[k]||k)+' '+translate(r.params[k])).join('　·　')||r.title;
  const gate=d=>d.gate_failures?(d.gate_failures.length?tag('回归未通过','danger'):tag('回归通过')):
    d.comparable?tag('同窗对比'):tag('仅供查阅','neutral');
  return '<div class="comp-runs">'+runs.map((r,i)=>
    '<div class="comparison"><b>'+key(i)+'</b><div><strong>'+esc(describe(r))+'</strong><small>'+historyTitle(r)+
    '　'+esc(r.run_id)+'</small></div>'+(i?gate(deltas[i-1])+
    '<button class="plain secondary" data-base="'+i+'">设为基准</button>':tag('当前基准','neutral'))+'</div>').join('')+
    '</div><div class="bar compare-controls"><select id="compareScope" aria-label="对比范围">'+options+'</select>'+
    '<select id="compareMetric" aria-label="图表指标"></select></div><div id="compareChart"></div>'+
    '<details id="compareRules"><summary>可比性与回归判定</summary><p class="hint">同参、同源且证据完整时，逐路及整体对照默认门限。'+
    '吞吐下降不超过 5%，检测 P99 上升不超过 10%，覆盖率损失不超过 1 个百分点。模型基准只核对吞吐。</p>'+
    deltas.map((d,i)=>'<div class="note '+(d.comparable&&!d.gate_failures?.length?'':'warn')+'">'+key(i+1)+'　'+
      [...d.warnings,...(d.gate_failures||[])].map(esc).join(' ')+'</div>').join('')+
    '</details><div id="compareTable"></div><div class="actions">'+exports()+'</div>';
}

function comparisonMetrics(runs,deltas,scope) {
  const rows=runs.map(r=>r.metrics);
  if(['p50','p95','p99','mean'].includes(scope)){
    const keys=[...new Set(rows.flatMap(m=>Object.keys(m.stages||{})))];
    return keys.map(k=>({label:(stageNames[k]||k)+' (ms)',numbers:rows.map(m=>m.stages?.[k]?.[scope]),
      diffs:deltas.map(d=>d.stages[k]?.[scope]),format:num}));
  }
  if(scope.startsWith('score')){
    const score=runs[0].quality[Number(scope.slice(5))],opts=JSON.stringify(score.options);
    const matched=deltas.map(d=>d.quality.find(s=>JSON.stringify(s.options)===opts));
    return Object.entries(score.metrics).map(([k,v])=>({
      label:scoreLabel(k),numbers:[v,...matched.map(s=>Number.isFinite(s?.metrics[k]?.delta)?v+s.metrics[k].delta:null)],
      diffs:matched.map(s=>s?.metrics[k]),format:n=>num(n,4)}));
  }
  const pick=m=>scope==='overall'?m:m.channels?.find(c=>c.id===Number(scope));
  const keys=['detection_fps','detection_coverage','detection_p99_ms','output_fps','drop_rate'];
  return [...new Set([...keys,...Object.keys(columnNames)])].map(k=>({
    label:columnNames[k],numbers:rows.map(m=>pick(m)?.[k]),
    diffs:deltas.map(d=>pick(d)?.metrics?.[k]),format:n=>value(k,n)}));
}

async function compare(ids) {
  if(ids.length<2)return notify('请选择至少两份实验');
  const {runs,deltas}=await request('compare',{ids:ids.join(',')});
  const d=modal('实验对比',comparisonView(runs,deltas),true);
  const scope=$('#compareScope',d),metric=$('#compareMetric',d);
  const headers=runs.map((_,i)=>i?'实验 '+i:'基准');
  const change=(entry,i)=>{
    const p=entry.diffs[i-1]?.percent;
    if(!i||!Number.isFinite(p)||!deltas[i-1].comparable)return '';
    return '<small class="relative">'+(p>0?'+':'')+num(p,1)+'%</small>';
  };
  let entries=[];
  function renderPlot() {
    const area=$('#compareChart',d),entry=entries[+metric.value];
    if(!entry)return area.innerHTML=empty('这个范围没有可用指标');
    // A differing clock, source or measurement basis precludes visual ranking.
    const valid=entry.numbers.filter(Number.isFinite);
    if(valid.length<2||deltas.some((v,i)=>Number.isFinite(entry.numbers[i+1])&&(!v.comparable||!entry.diffs[i])))
      return area.innerHTML='<div class="note warn">缺少同源可比样本或计量口径有差异，仅列出已记录的数值。</div>';
    const high=Math.max(0,...valid),low=Math.min(0,...valid),span=high-low||1;
    area.innerHTML='<div class="bars-compare">'+entry.numbers.map((v,i)=>{
      const l=Number.isFinite(v)?100*(Math.min(0,v)-low)/span:0,w=Number.isFinite(v)?100*Math.abs(v)/span:0;
      return '<div><span>'+headers[i]+'</span><div><i style="left:'+l+'%;width:'+w+'%"></i></div><b>'+
        entry.format(v)+'</b><span>'+change(entry,i)+'</span></div>';
    }).join('')+'</div>';
  }
  function draw() {
    entries=comparisonMetrics(runs,deltas,scope.value).filter(e=>e.numbers.some(Number.isFinite));
    metric.innerHTML=entries.map((e,i)=>option(i,e.label)).join('');
    metric.disabled=!entries.length;
    $('#compareTable',d).innerHTML=scrollTable(['指标',...headers],
      entries.map(e=>[esc(e.label),...e.numbers.map((v,i)=>e.format(v)+change(e,i))]));
    renderPlot();
  }
  for(const link of $$('[data-base]',d))link.onclick=act(async()=>{
    const id=ids[Number(link.dataset.base)];
    link.disabled=true;
    try{await compare([id,...ids.filter(x=>x!==id)]);}finally{link.disabled=false;}
  });
  scope.onchange=draw;metric.onchange=renderPlot;
  $('#compareRules',d).open=deltas.some(v=>!v.comparable||v.gate_failures?.length||v.omitted_resources?.length);
  draw();setupExport(d,()=>ids);
}

const matrixNames={ptq:'交通模型 PTQ · 三核基准','dual-schedule':'双路调度与 ReID','dual-web':'双路 Web 帧率','dual-precision':'YOLO × OSNet 精度',
  'single-soak':'单路 USB 长测',
  'dense-coco':'COCO 逐帧检测 · 不限速 FIFO','dual-ptq':'双路 YOLO PTQ · 固定 OSNet','dual-osnet':'双路 OSNet 全片对照','dual-osnet-rate':'OSNet 派发间隔','dual-osnet-queue':'OSNet 裁剪队列深度',
  'single-web':'单路 Web 帧率','dual-sync':'时间戳配对容差',handoff:'受控交接',cores:'NPU 核与供帧节奏',
  precision:'模型分辨率与精度',e2e:'双输出与 E2E',packet:'压缩包策略与绑核',queues:'推理队列',overload:'单核过载',
  'dma-replay':'回放 · 输入 FD 与 CPU 上传','dma-camera':'实摄 · 输入 FD 与 CPU 上传',
  buffers:'帧池与 CPU 复制',threads:'线程与校正顺序',output:'编码、防抖与 Trace',
  'detection-vs-tracking':'检测与跟踪',preprocessing:'图像补边',tracking:'视频跟踪策略','multi-output':'多路视频录制','multi-avc':'H.264 硬解与录制','multi-decode':'多路文件解码对照',
  'dense-tracking':'三种权重逐帧跟踪','dual-soak':'双路长测',preview:'本机预览'};

async function batchSummary(batch,button,controls) {
  button.disabled=true;
  let data;
  try {data=await request('summary',{batch:batch.id});}
  finally {button.disabled=false;}
  if(!button.isConnected)return;
  const {groups}=data;
  const fields=groups[0].metrics;
  const metrics=[...new Set(['model_fps','detection_fps','detection_p99_ms','detection_coverage',
    'detection.recall','tracking.idf1','global.idf1',...Object.keys(fields)])].filter(k=>k in fields);
  const caption=k=>{
    const [mode,field]=k.split('.');
    return field?scoreType(mode)+' · '+scoreLabel(field):columnNames[k]||k;
  };
  const dialog=modal('批次统计','<div class="bar range-head"><div><h3>'+esc(matrixNames[batch.name]||batch.name||'自定义实验')+
    '</h3><p class="hint">'+groups.length+' 组参数 · '+data.count+' 次运行 · '+esc(data.clock)+'</p></div>'+
    '<select id="rangeMetric" aria-label="统计指标">'+metrics.map(k=>option(k,caption(k))).join('')+'</select></div>'+
    '<div id="rangeChart" aria-live="polite"></div><p class="hint" id="rangeHelp"></p>'+
    '<div class="actions">'+btn('saveSummary','导出 JSON','download','plain')+'</div>',true);
  const metric=$('#rangeMetric',dialog),area=$('#rangeChart',dialog);
  function plot() {
    const key=metric.value,stats=groups.map(g=>g.metrics[key]);
    const min=Math.min(...stats.map(s=>s.min)),max=Math.max(...stats.map(s=>s.max));
    const x=v=>max>min?(v-min)*100/(max-min):50;
    const show=v=>key.includes('.')?num(v,4):key==='model_fps'?num(v,3):
      ['detection_coverage','drop_rate'].includes(key)?num(v*100,2)+'%':value(key,v);
    area.innerHTML='<div class="range-labels"><span>参数</span><span>最小值至最大值</span><span>中位数</span></div>'+
      groups.map((g,i)=>{
        const s=stats[i],n=g.runs.length;
        const name=Object.entries(g.params).map(([k,v])=>(labels[k]||k)+' '+translate(v)).join(' · ')||'相同参数';
        const link=n>16?'<span>'+n+' 次</span>':'<button class="plain secondary" data-group="'+i+'">'+
          (n===1?'查看':'对比 '+n+' 次')+icon('next')+'</button>';
        return '<div class="trial-range"><div class="trial-title"><b>'+esc(name)+'</b>'+
          (g.passed==null?'':'<small class="'+(g.passed<n?'error':'')+'">'+g.passed+' / '+n+' 次性能达标</small>')+'</div>'+
          '<div class="trial-plot"><div aria-hidden="true"><i style="left:'+x(s.min)+'%;width:'+(x(s.max)-x(s.min))+
          '%"></i><b style="left:'+x(s.median)+'%"></b></div><small>'+show(s.min)+' – '+show(s.max)+'</small></div>'+
          '<strong>'+show(s.median)+'</strong>'+link+'</div>';
      }).join('');
    $('#rangeHelp',dialog).textContent='所有组使用同一刻度。圆点为各次记录的中位数，横线连接最小值和最大值。'+
      (key.includes('_p99_')?'P99 的中位数仅表示一次典型运行的尾延迟。':'')+
      '单次观测只显示一个点。仅汇总每次都可比较的指标。';
    for(const link of $$('[data-group]',area))link.onclick=act(async()=>{
      const ids=groups[+link.dataset.group].runs;
      if(ids.length===1)await controls.report(ids[0]);
      else await compare(ids);
    });
  }
  $('#saveSummary',dialog).onclick=()=>saveBlob(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),
    'visiontrack-'+data.batch.slice(0,10)+'.json');
  metric.onchange=plot;
  plot();
}

async function batchDialog(controls,selectBatch) {
  const [{matrices,history},clips,scenarios]=await Promise.all([request('batches'),request('media'),request('scenarios')]);
  const writable=controls.writable()&&!controls.active();
  const d=modal('批量实验',(writable?'<form id="gridForm"><label class="field">实验矩阵<select id="matrix">'+
    Object.keys(matrices).map(name=>option(name,matrixNames[name]||name)).join('')+'</select></label>'+
    '<div id="gridDetails"></div><p class="hint">按表格顺序串行执行，单批最多 12 分钟。首个未完成实验会中止后续任务。'+
    '桌面预览、长测与自定义矩阵请使用 lab batch。</p><div class="error" role="alert"></div><div class="actions">'+
    btn('batchRun','开始批次','play','main')+'</div></form>':'')+
    '<h3 class="section">最近批次</h3><div id="groups">'+(history.map((g,i)=>
      '<button class="record" data-batch="'+i+'" data-name="'+esc(g.name)+'" '+(g.ids.length?'':'disabled')+'><div><b>'+esc(matrixNames[g.name]||g.name||'本机矩阵')+
      ' · '+g.ids.length+' / '+g.total+'</b><small>'+esc(times(g))+' UTC　'+esc(g.id.slice(0,10))+'</small></div>'+
      (g.status?stateTag(g):'')+'</button>').join('')||empty('尚无批次记录'))+'</div>',true);
  for(const node of $$('[data-batch]',d))node.onclick=()=>{d.close();selectBatch(history[node.dataset.batch]);};
  if(!writable)return;
  const matrix=$('#matrix'),details=$('#gridDetails'),submit=$('#batchRun'),error=$('.error',d);
  function preview(){
    const m=matrices[matrix.value],scenario=scenarios.find(s=>s.id===m.scenario);
    const cases=m.cases||Object.entries(m.grid).reduce((list,[k,values])=>
      list.flatMap(p=>values.map(v=>({...p,[k]:v}))),[{}]);
    const keys=[...new Set(cases.flatMap(p=>Object.keys(p)))];
    const sources=clips.filter(c=>m.scenario==='model-bench'?c.kind==='image':
      m.scenario.endsWith('replay')?c.kind!=='image':m.scenario!=='dual-handoff'&&c.avi);
    const n=m.scenario==='multi-video'?4:m.scenario==='dual-replay'?2:1;
    const hardwareFile=m.params?.decoder==='mpp'||cases.some(c=>c.decoder==='mpp');
    const selectors=hardwareFile?'<p class="hint">使用板端默认 H.264 文件。其他 MOV 或 MP4 请通过 CLI 指定。</p>':sources.length?'<div class="form-grid">'+Array.from({length:n},(_,i)=>
      '<label class="field">输入 '+(i+1)+'<select data-channel>'+option('','场景默认')+
      sources.map(c=>option(c.id,c.name+' · '+c.id.slice(-6))).join('')+'</select></label>').join('')+'</div>':'';
    const fixed=Object.entries(m.params||{}).map(([k,v])=>(labels[k]||k)+' '+translate(v));
    const setting=(p,k)=>k==='decode_threads'&&(p.decoder??m.params?.decoder)==='mpp'?
      '—':translate(p[k]??m.params?.[k]??scenario.params[k]);
    details.innerHTML='<p>'+tag(cases.length+' 项')+'　'+esc(scenario.title)+'　'+esc(fixed.join(' · '))+'</p>'+selectors+
      (scenario.ready?'':'<p class="hint">'+esc(scenario.reason)+'</p>')+
      scrollTable(['序号',...keys.map(k=>labels[k]||k)],cases.map((p,i)=>[i+1,...keys.map(k=>esc(setting(p,k)))]))+
      (matrix.value==='output'?'<p class="note">编码窗口会向板端 127.0.0.1:12340 发送视频。</p>':'');
    error.textContent='';
  }
  matrix.onchange=preview;preview();
  $('#gridForm').onsubmit=async e=>{
    e.preventDefault();
    const selected=$$('[data-channel]',d).map(n=>n.value).filter(Boolean);
    error.textContent='';submit.disabled=true;
    try {
      const job=await request('run',{}, {matrix:matrix.value,...(selected.length?{clips:selected}:{})});
      d.close();await controls.start(job);
    } catch(e){error.textContent=e.message;submit.disabled=false;}
  };
}

export async function mountLab(root,id,controls) {
  root.innerHTML=title('测试评估',btn('refresh','刷新','refresh')+btn('reference','实板对照','chart')+
    btn('batches','批量实验','layers')+
    (controls.writable()?btn('create','新建实验','plus','main'):tag('只读','neutral')))+
    '<div id="progress"></div>'+
    '<section class="panel"><div class="panel-head"><div class="inline"><h2>实验记录</h2><span class="tag" id="resultCount"></span></div>'+
    '<div class="actions"><label class="inline subtle"><input type="checkbox" id="archive">包含历史 CSV</label>'+
    '<select id="category" aria-label="筛选场景"></select><input type="search" id="query" maxlength="128" placeholder="查找编号、模型或参数" aria-label="搜索实验"></div></div>'+
    '<div class="bar toolbar"><span class="muted" id="selection"></span><div class="actions">'+btn('clear','清空','','plain')+
    exports()+btn('compare','对比实验','chart','main')+'</div></div>'+
    '<div class="scroll history"><table><thead><tr><th>选择</th><th>实验 / UTC</th><th>状态</th><th>模型 / 调度</th><th>采集 FPS</th><th>检测 FPS</th>'+
    '<th>覆盖率</th><th>检测 P99</th><th title="全程成功匹配的帧对，包含预热">配对 P95</th><th>操作</th></tr></thead><tbody id="results"></tbody></table></div>'+
    '<div class="bar pager"><span class="hint">FPS 为全部通道之和，延迟单位为 ms。模型基准单独统计。</span><div class="inline">'+
    btn('prevPage','上一页','prev','plain')+'<span id="pageNumber"></span>'+btn('nextPage','下一页','next','plain')+'</div></div></section>';
  bindReference($('#reference',root),'schedule');
  const body=$('#results'),query=$('#query'),category=$('#category'),archive=$('#archive'),selected=new Set();
  let page=0,revision=0,group=null,searchTimer,fetching;
  const size=15;
  if($('#create'))$('#create').onclick=()=>controls.create();
  $('#batches').onclick=act(()=>batchDialog(controls,async batch=>{
    selected.clear();query.value=category.value='';page=0;group=batch;
    if(batch.ids.length<=16)batch.ids.forEach(id=>selected.add(id));
    await reload();
  }));
  function update() {
    $('#selection').textContent=selected.size?'已选 '+selected.size+' 份，第一份为基准':'勾选两份以上记录进行对比';
    $('#export').disabled=!selected.size;$('#compare').disabled=selected.size<2;
    $('#clear').disabled=!selected.size;
  }
  function draw(data) {
    const slice=data.items;
    page=data.page;
    const state=controls.status(),batch=state?.active&&state.batch;
    const progress=$('#progress',root);
    progress.innerHTML=(batch?'<div class="bar note">'+esc(matrixNames[batch.name]||batch.name)+' · 第 '+batch.index+
      ' / '+batch.ids.length+' 项'+btn('stopGroup','停止批次','stop','stop')+'</div>':'')+
      (group?'<div class="bar note batch-info"><span>'+esc(matrixNames[group.name]||group.name||'所选批次')+
        ' · '+group.ids.length+' 份记录</span><div class="inline">'+
        (group.status==='completed'&&group.ids.length>1?btn('summaryGroup','批次统计','chart'):'')+
        btn('allRuns','返回全部','replay','plain')+'</div></div>':'');
    if($('#summaryGroup'))$('#summaryGroup').onclick=act(e=>batchSummary(group,e.currentTarget,controls));
    if(group)$('#allRuns').onclick=()=>{group=null;page=0;selected.clear();category.value='';reload();};
    if(batch)$('#stopGroup').onclick=()=>controls.cancel(state.job.run_id);
    const total=Math.max(1,Math.ceil(data.total/size));
    $('#resultCount').textContent=data.total;
    $('#pageNumber').textContent=(page+1)+' / '+total;
    $('#prevPage').disabled=!page;$('#nextPage').disabled=page+1>=total;
    body.innerHTML=slice.map((r,i)=>{
      const m=r.metrics,p=r.params||{},chosen=selected.has(r.run_id);
      return '<tr data-run="'+i+'" class="'+(chosen?'selected':'')+'"><td><input type="checkbox" aria-label="选择 '+esc(r.run_id)+'" '+
        (chosen?'checked':'')+'></td><td title="'+esc(r.run_id)+'"><strong>'+historyTitle(r)+'</strong><small>'+esc(times(r))+'</small></td>'+
        '<td>'+stateTag(r)+(m.thresholds_passed===false?'<small class="error">性能未达标</small>':'')+'</td>'+
        '<td><span class="clip" title="'+esc(p.model)+'">'+esc(p.model||'—')+'</span><small>'+esc(translate(p.schedule??p.core_masks))+'</small></td>'+
        '<td>'+num(m.capture_fps)+'</td><td>'+(r.kind==='model-bench'?'—<small>模型 '+num(m.model_fps)+'</small>':num(m.detection_fps))+
        '</td><td>'+pct(m.detection_coverage)+'</td><td>'+num(m.detection_p99_ms)+'</td><td>'+num(m.sync_p95_ms)+'</td>'+
        '<td><div class="inline"><button class="plain secondary" data-action="detail">详情</button>'+
        (viewable(r)?'<button class="plain square secondary" data-action="review" title="打开工作台" aria-label="打开工作台">'+icon('playbox')+'</button>':'')+
        (r.status==='running'&&controls.active()&&state.job?.run_id===r.run_id?'<button class="plain stop" data-action="cancel">停止</button>':'')+'</div></td></tr>';
    }).join('')||'<tr><td colspan="10">'+empty('没有匹配的实验记录')+'</td></tr>';
    for(const tr of $$('tr[data-run]',body))tr.onclick=e=>{
      const r=slice[tr.dataset.run];
      if(e.target.tagName==='INPUT'){
        if(e.target.checked&&selected.size===16){notify('单次对比或导出上限为 16 份');e.target.checked=false;return;}
        if(e.target.checked)selected.add(r.run_id);else selected.delete(r.run_id);
        tr.classList.toggle('selected',e.target.checked);update();return;
      }
      const action=e.target.closest('button')?.dataset.action;
      if(action==='cancel')controls.cancel(r.run_id);
      else if(action==='review')controls.open(r.run_id);
      else controls.report(r.run_id);
    };
    update();
  }
  const reload=act(async()=>{
    clearTimeout(searchTimer);
    fetching?.abort();
    fetching=new AbortController();
    const n=++revision,kind=category.value;
    body.setAttribute('aria-busy','true');
    try {
      const data=await request('history',{csv:archive.checked?1:0,page,size,kind,
        search:query.value,batch:group?.id},null,fetching.signal);
      if(!root.isConnected||n!==revision)return;
      category.innerHTML=option('','所有场景')+data.kinds.map(k=>option(k,k,kind===k)).join('');
      draw(data);
    } finally {
      if(n===revision)body.removeAttribute('aria-busy');
    }
  });
  $('#refresh').onclick=reload;
  archive.onchange=category.onchange=()=>{page=0;reload();};
  query.oninput=()=>{
    ++revision;page=0;clearTimeout(searchTimer);body.setAttribute('aria-busy','true');
    searchTimer=setTimeout(reload,140);
  };
  $('#clear').onclick=()=>{
    selected.clear();
    for(const tr of $$('tr.selected',body)){tr.classList.remove('selected');$('input',tr).checked=false;}
    update();
  };
  $('#prevPage').onclick=()=>{page--;reload();};
  $('#nextPage').onclick=()=>{page++;reload();};
  $('#compare').onclick=act(()=>compare([...selected]));
  setupExport(root,()=>[...selected]);
  await reload();
  return {reload,close(){clearTimeout(searchTimer);fetching?.abort();}};
}
