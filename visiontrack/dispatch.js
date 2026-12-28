import {$,$$,btn,empty,esc,num,option,stateTag,tag} from './ui.js';
import {viewable} from './player.js';

const source=j=>j.cam?'B':'A';
const model=j=>j.det==null?'YOLO26':'OSNet';
const lane=j=>j.det==null?source(j):'osnet';
const summary=j=>model(j)+' · 相机 '+source(j)+' · 帧 '+j.frame+' · '+num(j.duration_ms)+' ms';

export function dispatch(pane,record,data,seek) {
  const {start_ms:start,width_ms:width,total_ms:total,jobs}=data;
  if(!total) {
    pane.innerHTML=empty('没有可用的双路派发与完成时间。运行中可稍后刷新。');
    return;
  }
  const max=Math.max(0,total-width);
  const pct=v=>Math.max(0,Math.min(100,100*(v-start)/width));
  const marks=Array.from({length:6},(_,i)=>'<span style="left:'+i*20+'%">'+num((start+width*i/5)/1000,3)+'</span>').join('');
  const spans=core=>jobs.map((j,i)=>{
    if(j.core!==core)return '';
    const left=pct(j.start_ms),w=pct(j.start_ms+j.duration_ms)-left;
    return '<button class="task '+lane(j)+'" data-job="'+i+'" style="left:'+left+'%;width:'+w+'%" '+
      'title="'+esc(summary(j))+'" aria-label="'+esc(summary(j))+'">'+(w>4?source(j):'')+'</button>';
  }).join('');
  const p=record.params;
  const subtitle=[p.schedule==='shared'?'三核共享':p.schedule==='dedicated'?'两路独占':'',p.model,
    p.reid?p.osnet_model:'',p.reid&&p.osnet_interval_ms?'派发间隔 '+p.osnet_interval_ms+' ms':'',
    p.reid&&p.osnet_queue_depth?'每路 '+p.osnet_queue_depth+' 槽':''].filter(Boolean).join(' · ');
  pane.innerHTML='<section class="panel panel-body section worker-view">'+
    '<div class="bar"><div class="inline"><h2>双路任务时间线</h2>'+stateTag(record)+'</div><div class="inline">'+
    btn('jobPrev','上一窗','prev','plain')+'<select id="jobWidth" aria-label="时间窗">'+
    [200,500,1000].map(v=>option(v,v+' ms',v===width)).join('')+'</select>'+btn('jobNext','下一窗','next','plain')+
    btn('jobLast','最新')+'</div></div><p class="hint">'+esc(subtitle)+'</p>'+
    '<div class="job-legend"><span class="A">A 路检测</span><span class="B">B 路检测</span>'+
    '<span class="osnet">行人特征</span><small>相对首次派发 · 秒</small></div>'+
    '<div class="worker-scroll"><div class="worker-grid"><strong>Worker</strong><div class="ticks">'+marks+'</div>'+
    [0,1,2].map(c=>'<strong>Core '+c+'</strong><div class="lane">'+spans(c)+'</div>').join('')+'</div></div>'+
    '<div class="job-range"><output id="jobNow"></output><input type="range" id="jobSeek" aria-label="时间窗起点（毫秒）" '+
    'min="0" max="'+max+'" value="'+start+'"><span>'+num(total/1000,3)+' s</span></div>'+
    (data.truncated?'<p class="note warn">超过 256 条任务，只展示前 256 条。缩小时间窗以查看其余记录。</p>':'')+
    '<div id="jobDetail" aria-live="polite"></div><p class="hint">色块表示应用线程从派发到完成的耗时。检测包含 RGA 预处理与后处理，'+
    'OSNet 仅展示写出身份关联事件的任务。空白时段无法证明 NPU 空闲，硬件负载请看实验采样。</p><p class="hint">'+esc(record.run_id)+'</p></section>';
  const slider=$('#jobSeek');
  slider.disabled=!max;
  slider.oninput=()=>{$('#jobNow').textContent=num(slider.valueAsNumber/1000,3)+' s';};
  slider.oninput();
  slider.onchange=()=>seek(slider.valueAsNumber,width);
  $('#jobPrev').disabled=start===0;
  $('#jobPrev').onclick=()=>seek(Math.max(0,start-width),width);
  $('#jobNext').disabled=start>=max;
  $('#jobNext').onclick=()=>seek(Math.min(start+width,max),width);
  $('#jobLast').onclick=()=>seek(-1,width);
  $('#jobWidth').onchange=e=>seek(start,+e.target.value);

  const tasks=$$('[data-job]',pane);
  const detail=$('#jobDetail');
  if(!tasks.length){detail.innerHTML=empty('该时间窗没有记录到任务');return;}
  function select(node) {
    const j=jobs[+node.dataset.job];
    for(const b of tasks)b.setAttribute('aria-pressed',String(node===b));
    const window=j.counted===1?'源帧在计量窗内':j.counted===0?'源帧在计量窗外':'';
    const link=j.pair==null||!viewable(record)?'':'<a id="jobOpen" href="#work/'+encodeURIComponent(record.run_id)+'/'+j.pair+'">回看帧对 '+j.pair+' →</a>';
    detail.innerHTML='<div class="bar"><div class="inline"><h3>Core '+j.core+' · '+model(j)+' · 相机 '+source(j)+' · 帧 '+j.frame+
      (j.det==null?'':' · 检测框 '+j.det)+'</h3>'+(window?tag(window,j.counted?'':'neutral'):'')+'</div>'+link+'</div>'+
      '<dl>'+[['相对派发',j.start_ms],['队列等待',j.queue_ms],['线程耗时',j.duration_ms],['rknn_run',j.run_ms]].map(([k,v])=>
        '<div><dt>'+k+'</dt><dd>'+num(v,3)+(v==null?'':' <small>ms</small>')+'</dd></div>').join('')+'</dl>';
  }
  for(const task of tasks) {
    task.onclick=task.onfocus=()=>select(task);
    task.onkeydown=e=>{
      if(!['ArrowRight','ArrowLeft'].includes(e.key))return;
      e.preventDefault();
      const next=+task.dataset.job+(e.key==='ArrowRight'?1:-1);
      tasks.find(t=>+t.dataset.job===next)?.focus();
    };
  }
  select(tasks.find(t=>t.classList.contains('osnet'))||tasks[0]);
}
