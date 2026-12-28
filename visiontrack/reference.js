import {$,$$,act,btn,esc,modal,num,option,request,saveBlob,tag} from './ui.js';

// Only the public acceptance report belongs here. Never add these trials to the
// live history or compare unlike clocks against a newly launched experiment.
const pages={
  schedule:['三核调度','双路 YOLO26 与 OSNet','两路同源交通回放，COCO 640 INT8。每组 4 次，预热 2 秒、计量 10 秒。共享模式允许核心 2 在 ReID 任务之间领取检测。独占模式将两路检测分配到核心 0、1。'],
  input:['输入绑定','MPP → RGA → RKNN','单路 MJPEG，两个单核 Context。每组 4 次，预热 3 秒、计量 20 秒，进程 CPU 含预热。提交耗时从准备好的 RGB 到 RKNN 绑定或上传结束。回放输入一致，USB 实摄画面随时间变化。'],
  traffic:['交通 PTQ','交通 10 类 · 800 × 608','三核预制 RGB 基准，每种权重测 6 × 20 秒，排除解码和预处理。精度独立使用一个 BDD100K 片段的 202 个标注时刻。F1 的置信度为 0.25，IoU 为 0.5。'],
  dual:['双路 PTQ','COCO 640 · 固定 OSNet FP16','同一段 BDD100K 视频双路定速回放，每种权重跑 6 次。逐帧召回取独立单路全检结果，双路召回在全部标注时刻评分，缺帧计空预测。全局 IDF1 仅描述同源回放。']
};
const labels={
  detection_fps:'检测 FPS',detection_p99_ms:'检测 P99 (ms)',detection_coverage:'帧覆盖率',cpu_percent:'进程 CPU (%)',
  npu0_percent:'NPU 0 (%)',npu1_percent:'NPU 1 (%)',npu2_percent:'NPU 2 (%)',
  input_p50:'提交 P50 (ms)',input_p95:'提交 P95 (ms)',input_p99:'提交 P99 (ms)',
  fps:'模型 FPS',map50:'mAP50',map50_95:'mAP50–95',f1:'F1',size_mib:'大小 (MiB)',
  recall:'双路行人召回',dense_recall:'逐帧行人召回',local_idf1:'局部 IDF1',global_idf1:'全局 IDF1'
};
const priority={
  schedule:['detection_fps','detection_p99_ms','detection_coverage','cpu_percent'],
  input:['input_p50','input_p95','detection_fps','detection_p99_ms','cpu_percent'],
  traffic:['fps','map50','map50_95','f1','size_mib'],
  dual:['detection_fps','detection_coverage','dense_recall','recall','global_idf1']
};

function display(key,value) {
  if(!Number.isFinite(value))return '—';
  if(key==='detection_coverage')return num(value*100,2)+'%';
  if(key==='fps'||key.startsWith('input_'))return num(value,3);
  return num(value,['map50','map50_95','f1','recall','dense_recall','local_idf1','global_idf1'].includes(key)?4:2);
}

function center(values) {
  if(!values?.length||!values.every(Number.isFinite))throw new Error('对照报告缺少有效样本');
  const sorted=[...values].sort((a,b)=>a-b),i=Math.floor(sorted.length/2);
  return sorted.length%2?sorted[i]:(sorted[i-1]+sorted[i])/2;
}

export function bindReference(button,initial) {
  button.onclick=act(async()=>{
    button.disabled=true;
    let data;
    try {data=await request('reference');} finally {button.disabled=false;}
    if(!button.isConnected||$('#dialog').open)return;
    const d=modal('RK3588A 实板对照','<div class="bar ref-meta">'+tag('已归档')+
      '<span>测量日期　'+esc(data.date_utc)+' UTC · 随仓库发布</span></div>'+
      '<div class="tabs ref-tabs" role="group" aria-label="对照项目">'+Object.entries(pages).map(([key,p])=>
        '<button data-ref="'+key+'">'+p[0]+'</button>').join('')+'</div>'+
      '<div id="refView"></div><div class="actions">'+btn('saveRef','导出对照 JSON','download','plain')+'</div>',true);
    const view=$('#refView',d);
    function show(key){
      const groups=data.sections[key],columns=priority[key];
      const fields=[...new Set([...columns,...Object.keys(groups[0].values)])].filter(n=>n in labels);
      for(const tab of $$('[data-ref]',d)){
        const active=key===tab.dataset.ref;
        tab.classList.toggle('active',active);tab.setAttribute('aria-pressed',String(active));
      }
      view.innerHTML='<div class="bar range-head"><h3>'+pages[key][1]+'</h3>'+
        '<select id="refMetric" aria-label="对照指标">'+fields.map(k=>option(k,labels[k])).join('')+'</select></div>'+
        '<p class="hint">'+pages[key][2]+'</p><div id="refPlot" aria-live="polite"></div>'+
        '<div class="scroll"><table><thead><tr><th>设置</th>'+columns.map(k=>'<th>'+labels[k]+'</th>').join('')+
        '</tr></thead><tbody>'+groups.map(g=>'<tr><td>'+esc(g.name)+'</td>'+columns.map(k=>'<td>'+
          display(k,center(g.values[k]))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'+
        '<details><summary>逐次读数与实验编号</summary><div id="refTrials"></div></details>';
      const metric=$('#refMetric',view);
      function plot(){
        const k=metric.value,values=groups.map(g=>g.values[k]),peak=Math.max(...values.flat());
        const width=v=>peak>0?v*100/peak:0;
        $('#refPlot',view).innerHTML=groups.map((g,i)=>{
          const v=values[i],mid=center(v),min=width(Math.min(...v)),max=width(Math.max(...v));
          return '<div class="ref-bar"><span>'+esc(g.name)+'</span><div><i style="width:'+width(mid)+'%"></i>'+
            (v.length>1?'<b style="left:'+min+'%;width:'+(max-min)+'%"></b>':'')+'</div><strong>'+display(k,mid)+'</strong></div>';
        }).join('')+'<p class="hint">'+(k==='size_mib'?'按 RKNN 文件字节数计算，1 MiB 为 1,048,576 字节。':
          values[0].length===1?'每份权重各有一次独立测量。':
          '条形从零起算，长度为各次读数的中位数，细线标示最小值至最大值。')+'</p>';
        $('#refTrials',view).innerHTML=groups.map((g,i)=>{
          const ids=k==='size_mib'?[]:values[i].length===1?[g.accuracy_run||g.dense_run]:g.runs;
          const path=g.model?'<small class="mono">'+esc(g.model)+' · SHA-256 '+esc(g.model_sha256)+'</small>':'';
          return '<h3>'+esc(g.name)+' · '+labels[k]+'</h3>'+path+
            values[i].map((v,j)=>'<div class="bar"><span class="mono">'+esc(ids[j]||'文件元数据')+
              '</span><b>'+display(k,v)+'</b></div>').join('');
        }).join('');
      }
      metric.onchange=plot;plot();
    }
    for(const tab of $$('[data-ref]',d))tab.onclick=()=>show(tab.dataset.ref);
    $('#saveRef',d).onclick=()=>saveBlob(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}),'rk3588-'+data.date_utc+'.json');
    show(initial);
  });
}
