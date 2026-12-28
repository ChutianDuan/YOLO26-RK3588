import {$,$$,icon,esc,btn,iconBtn,tag,row,act,num,count,pct,time,empty,option,request,notify,modal,metricBar} from './ui.js';
import {imageFor,identity,color,idText,paint,bars,trackMap,pixelGrid} from './render.js';

export const viewable = r=>(['dual-replay','dual-camera','single-replay','single-camera'].includes(r.kind) ||
  (r.review && ['image','video'].includes(r.kind))) &&
  ((r.origin==='native'&&['completed','partial','running','cancelled'].includes(r.status))||
   (r.origin==='archive'&&r.run_id==='legacy-dual-handoff'&&r.status==='historical'));

const groupNames={'clear-same':'清晰可见','occluded-same':'遮挡','overlap-different':'目标重叠',
  'crossing-same':'交汇候选','reappeared-same':'标注重现',ungrouped:'未分组'};
export const groupLabel=g=>Object.hasOwn(groupNames,g)?groupNames[g]:g;
const missNames={no_frame:'无检测帧',no_box:'无合格框',no_local_id:'无局部 ID',no_global_id:'无全局 ID',assignment_conflict:'匹配冲突'};
export const missLabel=k=>Object.hasOwn(missNames,k)?missNames[k]:'未匹配';
const eventNames={identity:'首次分配',association:'关联更新',cross:'跨镜关联',handoff:'交接候选',
  lost:'观测中断',return:'再次出现',missing:'检测缺失'};
const cameraName = i=>'相机 '+(i===0?'A':'B');
const imageFailure = e=>[400,422].includes(e.status)?'画面校验失败 · '+e.message:
  e.status===404?'画面未保留':e.name==='AbortError'?'':'画面读取失败 · '+e.message;
const trackSource = s=>({detected:'检测 + ByteTrack',async_corrected:'异步检测校正',lk:'LK 光流预测',
  disabled:'YOLO26 检测',empty:'无跟踪目标'}[s]||'YOLO26 检测');

function layout(single,source,kind,live) {
  const view = i=>'<div class="view" data-cam="'+i+'"><canvas aria-label="'+cameraName(i)+'"></canvas>'+
    '<div class="caption">'+icon('camera')+cameraName(i)+'</div><div class="hint-image">读取画面并索引帧记录…</div>'+
    (single?'':iconBtn('focus'+i,'单独查看'+cameraName(i),'focus','focus'))+'</div>';
  return '<div class="work"><section class="workspace panel"><div class="source">'+
    '<button id="source" class="plain pick" title="切换实验记录">'+icon('video')+'<span>'+esc(source)+'</span>'+icon('down')+'</button>'+
    tag(kind,live?'':'')+'<div class="tools"><span class="info" id="resolution"></span>'+
    (single?'':iconBtn('layout','切换双路 / 相机 A / 相机 B','grid'))+iconBtn('overlays','显示选项','layers')+
    iconBtn('expand','全屏画面','expand')+'</div></div>'+
    '<div class="viewport '+(single?'solo':'')+'">'+view(0)+(single?'':view(1))+'</div>'+
    '<div id="channels" class="channel-data"></div>'+
    '<div class="player-controls">'+iconBtn('previous','上一帧','prev')+iconBtn('play','播放','play','main')+iconBtn('next','下一帧','next')+
    '<select id="speed" aria-label="播放速度">'+[.25,.5,1,1.5,2].map(s=>option(s,s+'×',s===1)).join('')+'</select>'+
    '<button id="follow" class="plain secondary" hidden>跟随最新</button><span id="clock"></span><span id="position"></span></div>'+
    '<div class="timeline"><canvas aria-label="各时段每帧目标数"></canvas><input type="range" min="0" max="0" value="0" aria-label="帧时间轴" id="seek"></div>'+
    '<div class="media-footer"><span id="origin"></span><span id="trackInfo">点击目标查看详情</span></div></section>'+
    '<aside class="inspector panel"><div class="tabs"><button data-tab="list" class="active">目标列表 <span class="tag" id="boxCount">0</span></button>'+
    '<button data-tab="diagnostics">运行诊断</button><button data-tab="events">事件日志</button></div>'+
    '<div id="list"><label class="threshold">显示阈值<input type="range" id="threshold" min="0" max="1" value=".25" step=".01" style="--fill:25%"><output>0.25</output></label>'+
    '<div class="targets scroll"><table><thead><tr><th>ID</th><th>类别</th><th>置信度</th></tr></thead><tbody id="boxRows"></tbody></table></div>'+
    '<div id="details"></div></div><div id="diagnostics" class="side" hidden></div><div id="events" class="side" hidden></div></aside></div>'+
    '<section id="metrics"></section>';
}

export async function mountPlayer(root,run,choose,reopen) {
  const file=run.kind==='video'||run.kind==='image', still=run.kind==='image';
  const id=run.run_id,single=file||run.kind.startsWith('single'),camera=run.kind.endsWith('camera');
  let live=run.status==='running',following=live,paused=true,closed=false;
  const annotation=file&&run.quality?.find(q=>q.prediction_verified&&q.source_binding?.[0]?.verified);
  const dataset=annotation?.dataset?.split(' / ')[0];
  const title=run.scenario==='dual-handoff'?'跨镜交接 · 行人夹具':
    camera?single?'USB 摄像头':'双 USB 摄像头':(dataset?dataset+' · ':'')+run.title;
  root.dataset.run=id;
  root.innerHTML=layout(single,title,live?(camera?'实时采集':'回放中'):camera?'实摄记录':
    run.origin==='archive'?'历史归档':'离线回放',live);
  let page,position=-1,frame,images=[],imageErrors=[],allBoxes=[],selected,trajectory,selectedBox,mode=-1;
  let action=0,eventAction=0,trackAction=0,tab='list',filter='all',offset=0,onlyGid=null;
  let timer,anchor,fetchController,dragging=false,refreshOnSeek=false,currentRun=run,failures=0;
  const lifetime=new AbortController();
  const prefetched=new Map();
  // Follow requests deliberately fetch one pair. Keep only metadata for the
  // displayed samples, independent of the native JPEG retention window.
  const liveHistory=[];
  let trackUpdated=0,trackPending=false,observation;
  const flags={boxes:true,labels:true,trails:true,image:sessionStorage.getItem('hidePixels')!=='1'};
  const seek=$('#seek'), threshold=$('#threshold'), viewport=$('.viewport');
  const nextBtn=$('#next'),prevBtn=$('#previous'),playBtn=$('#play');
  const views=$$('.view'),graph=$('.timeline canvas');
  if(file) {
    viewport.classList.add('file');
    $('.view .caption').hidden=true;
    $('#channels').hidden=true;
    if(still) {
      $('.timeline').hidden=true;
      $('.player-controls').hidden=true;
    }
  }
  const eventsPane=$('#events'), diag=$('#diagnostics'),details=$('#details');
  const visible=()=>allBoxes.filter(b=>(mode===-1||mode===b.cam)&&b.score>=+threshold.value);
  const available=()=>flags.image && page && !page.originals && page.available?.length;
  const selectedIn=cam=>allBoxes.find(b=>identity(b)===selected&&b.cam===cam);
  const current=()=>{
    if(mode!==-1)return selectedIn(mode);
    const preferred=selectedIn(selectedBox?.cam);
    if(preferred&&preferred.score>=+threshold.value)return preferred;
    // In a shared view the visible peer can still be above threshold. Keep
    // the clicked observation as a fallback when neither camera shows a box.
    return allBoxes.find(b=>b.score>=+threshold.value&&identity(b)===selected)||
      preferred||allBoxes.find(b=>identity(b)===selected);
  };

  function updateMetrics() {
    if(live){
      const a=frame?.channels[0],b=frame?.channels[1];
      $('#metrics').innerHTML=metricBar([
        ['已索引记录',count(page?.total),single?'帧':'对','已读到的记录，包含预热'],
        [single?'到达至检测':'A · 采集至检测',num(a?.stats?.capture_to_detection_ms),'ms','当前显示帧，缺测留空'],
        [single?(run.params.replay_paced===false?'到达至输出':'源时间至输出'):'B · 采集至检测',
          num(single?a?.stats?.output_latency_ms:b?.stats?.capture_to_detection_ms),'ms','当前显示帧，缺测留空'],
        ['记录时长',num(page?.duration_ms/1000,1),'s','实时记录的源时间跨度，运行结束后显示计量窗汇总']]);
      return;
    }
    const m=currentRun.metrics||{};
    const warning=currentRun.status==='cancelled'?'实验已取消，保留记录仅供诊断。':
      currentRun.status==='partial'||m.window_complete===false?'计量窗口不完整，保留记录仅供诊断。':'';
    const notice=warning?'<div class="note warn">'+warning+'</div>':'';
    if(file) {
      const latency=key=>num(m.stages?.[key]?.mean);
      const phase=!run.params.video_tracking?'preprocess':run.params.video_flow===false?'tracker':'flow';
      $('#metrics').innerHTML=notice+metricBar([
        ['处理帧数',count(m.valid_frames),'帧','原生输出记录帧数'],
        ['模型推理',latency('infer'),'ms / 次','仅推理调用的平均耗时'],
        [{flow:'光流跟踪',tracker:'ByteTrack 跟踪',preprocess:'图像预处理'}[phase],latency(phase),
          'ms / 次','按该阶段实际调用次数平均'],
        ['总耗时',num(m.window_seconds,3),'s','文件处理用时，不含复核素材准备']]);
      return;
    }
    $('#metrics').innerHTML=notice+metricBar([
      ['实际检测',count(m.detected_frames),'帧','计量窗内所有通道的推理帧数'],
      ['检测吞吐',num(m.detection_fps),'FPS','所有通道实际检测 FPS 之和'],
      ['检测覆盖率',pct(m.detection_coverage),'','实际检测帧 / 有效输入帧'],
      [single?'画面输出 P99':'全程配对偏差 P95',num(single?m.output_p99_ms:m.sync_p95_ms),'ms',
        single?'帧到达应用至画面输出完成':'全程已匹配帧对的时间戳差，包含预热，不能证明曝光同步']]);
  }

  function draw() {
    if(!frame||closed)return;
    const boxes=visible();
    views.forEach((node,cam)=>{
      if(node.hidden)return;
      const channel=frame.channels[cam],hint=$('.hint-image',node);
      if(!channel)return;
      hint.hidden=!flags.image||!!images[cam];
      if(!images[cam])hint.textContent=imageErrors[cam]||(channel.frame==null?'该路没有帧记录':
        page.originals?'原图无法读取':page.retained?'该帧未保留，请选择已缓存画面':'本次未保存画面，仍可查看记录');
      paint($('canvas',node),images[cam],channel,boxes,selected,trajectory,flags,cam,page.dimensions);
    });
    bars(graph,page,position);
  }

  async function showMap() {
    if(!trajectory)return;
    pause();
    if(live)await refreshTrack();
    if(closed||!trajectory||$('#dialog').open)return;
    const map=trajectory,box=current()||selectedBox,tint=color(box);
    const cameras=[...new Set(map.points.map(p=>p[1]))];
    const cards=cameras.map(i=>'<div><h3>'+(file?'源文件':cameraName(i))+' · 像素坐标</h3><canvas class="pathmap" data-cam="'+i+'"></canvas></div>').join('');
    const ground=single?'':map.bounds?'<h3>统一地面轨迹 · 米</h3><canvas class="pathmap" id="ground"></canvas><p>使用框底边中点。实线为相机 A，虚线为相机 B。超出标定范围的观测不投影。</p>':
      '<p class="hint">此记录未绑定经核验的双路地面标定，仅展示各相机独立的像素轨迹。</p>';
    const d=modal('历史轨迹 · '+idText(box),'<div class="'+(cameras.length>1?'split':'')+'">'+cards+'</div>'+ground+
      '<div class="path-readout" id="cursor"></div><input type="range" id="scrub" min="0" max="'+(map.points.length-1)+'" aria-label="选择轨迹观测">'+
      '<p class="hint">共 '+count(map.count)+' 次观测，绘图步长 '+map.stride+'。点击轨迹选择观测，空心点为起点，实心点为终点。'+
      (flags.image&&images.some(Boolean)?'底图取打开时的画面。':'')+'</p><div class="actions">'+btn('firstObs','首次观测','prev')+
      btn('lastObs','末次观测','next')+btn('jumpObs','定位画面','target','main')+'</div>',true);
    const slider=$('#scrub');
    let index=map.points.findIndex(p=>p[0]===frame.key&&p[1]===box.cam);
    if(index<0)index=map.points.reduce((best,p,i)=>
      Math.abs(p[0]-frame.key)<Math.abs(map.points[best][0]-frame.key)?i:best,0);
    function selectPoint(p) {
      index=map.points.indexOf(p);slider.value=index;
      $('#cursor').dataset.pair=p[0];
      $('#cursor').textContent=(file?'源文件':cameraName(p[1]))+'　'+time(p[2]-page.origin)+
        '　('+num(p[3],1)+', '+num(p[4],1)+') px'+(p[5]?'　('+p[5].join(', ')+') m':'');
      for(const c of $$('.pathmap',d)) {
        const cam=Number(c.dataset.cam);
        const hits=trackMap(c,map,{tint,cursor:p,image:flags.image?images[cam]:null,roi:frame.channels[cam]?.stats?.roi});
        c.onclick=e=>{
          const rect=c.getBoundingClientRect(),x=e.clientX-rect.x,y=e.clientY-rect.y;
          const dist=h=>(h[1]-x)**2+(h[2]-y)**2;
          if(hits?.length)selectPoint(hits.reduce((best,h)=>dist(h)<dist(best)?h:best)[0]);
        };
      }
    }
    slider.oninput=()=>selectPoint(map.points[+slider.value]);
    selectPoint(map.points[index]);
    const jump=act(async p=>{
      const ref=observation;
      d.close();
      if(mode!==-1&&mode!==p[1])changeMode(p[1]);
      const loading=goKey(p[0]),revision=action;
      await loading;
      // Both cameras can observe this GID in one pair. The trajectory cursor
      // identifies the camera too; a late page must not undo a newer selection.
      if(closed||action!==revision||observation!==ref||frame?.key!==p[0])return;
      const target=selectedIn(p[1]);
      if(!target)return;
      selectedBox=target;
      renderRows();
      if(target.score<+threshold.value)notify('该路观测低于显示阈值，请降低阈值查看');
    });
    $('#firstObs').onclick=()=>jump(map.points[0]);
    $('#lastObs').onclick=()=>jump(map.points.at(-1));
    $('#jumpObs').onclick=()=>jump(map.points[index]);
  }

  function showDetails() {
    const here=current(),other=!here&&mode!==-1&&selectedIn(1-mode);
    const b=here||other||selectedBox;
    if(!b) {
      details.innerHTML=empty('选择画面中的目标或表格行，查看轨迹与关联');
      $('#trackInfo').textContent='未选择目标';
      return;
    }
    const xy=b.xyxy.map((v,i)=>num(100*v/page.dimensions[i%2],1));
    const tracked=trajectory?count(trajectory.count)+' 次 · '+num(trajectory.duration_ms/1000)+' s':
      b.lid==null?'单帧检测':'查询中…';
    details.innerHTML='<div class="track-head">轨迹详情 '+tag(idText(b))+
      (trajectory?btn('path','历史轨迹','target','plain'):'')+'</div>'+
      row('当前来源',file?(still?'图片检测':trackSource(b.source)):cameraName(b.cam)+' · '+(single?'跟踪快照':b.gid!=null?'检测 + OSNet':'YOLO26 检测'))+
      row('观测区间',tracked)+row(trajectory?'平均置信度':'当前置信度',num(trajectory?.score??b.score,3))+
      row('边界框 (%)','['+xy.join(', ')+']')+
      '<div class="fine">'+(here&&b.score<+threshold.value?'当前观测低于显示阈值':
        here?'左上、右下坐标，占画面宽高的百分比':
        other?'当前帧仅'+cameraName(b.cam)+' 有该目标，显示该路观测':'当前帧未见所选目标，显示最近选中的观测')+'</div>';
    if($('#path'))$('#path').onclick=act(showMap);
    $('#trackInfo').textContent='当前轨迹　'+idText(b)+' '+b.class+' · '+tracked;
  }

  function select(b) {
    ++trackAction;trackPending=false;
    // Keep the exact clicked observation while the current local box advances.
    // An OSNet result can arrive after this person leaves camera A.
    observation=b;selectedBox=b;selected=b&&identity(b);trajectory=null;
    updateGidFilter();
    draw();renderRows();
    refreshTrack();
  }

  async function refreshTrack() {
    const b=selectedBox;
    if(!b || b.lid==null)return;
    const n=++trackAction;
    trackUpdated=performance.now();trackPending=true;
    try {
      const ref=observation;
      const key=b.gid!=null?{id,gid:b.gid}:single?{id,camera:b.cam,lid:b.lid}:
        {id,camera:ref.cam,lid:ref.lid,pair:ref.pair,det:ref.det};
      const t=await request('track',key,null,lifetime.signal);
      if(closed||n!==trackAction)return;
      if(b.gid==null&&t.resolved_gid!=null) {
        const gid=t.resolved_gid;
        const match=allBoxes.find(x=>x.cam===ref.cam&&x.pair===ref.pair&&x.det===ref.det&&x.lid===ref.lid);
        if(match)match.gid=gid;
        // Resolve the global trajectory only if the selection is still current.
        select(allBoxes.find(x=>x.gid===gid&&x.cam===ref.cam)||allBoxes.find(x=>x.gid===gid)||{...ref,gid});
        return;
      }
      trajectory=t;showDetails();draw();
    } catch(e) {
      if(!closed&&n===trackAction&&!page.indexing)notify(e.message);
    } finally {
      if(n===trackAction)trackPending=false;
    }
  }

  function renderRows() {
    const boxes=visible();
    const body=$('#boxRows'),prior=body.contains(document.activeElement)?document.activeElement.dataset:null;
    $('#boxCount').textContent=boxes.length;
    // Keep both observations of the same global identity adjacent. The index
    // always refers to the original visible box, including after filtering.
    const groups=new Map();
    boxes.forEach((b,i)=>{
      const key=identity(b);
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(i);
    });
    const focused=current();
    body.innerHTML=[...groups.values()].flat().map(i=>{
      const b=boxes[i],active=identity(b)===selected;
      const badge=(single?'':(b.cam?'B ':'A '))+(b.gid!=null?'G'+b.gid:b.lid!=null?'L'+b.lid:'—');
      const local=b.gid!=null&&b.lid!=null?'<span class="lid"> L'+esc(b.lid)+'</span>':'';
      return '<tr tabindex="0" data-index="'+i+'" data-camera="'+b.cam+'" data-identity="'+esc(identity(b))+
         '" class="'+(active?'selected':'')+'" aria-selected="'+active+
         '" aria-current="'+(b===focused)+'" title="'+esc(idText(b))+'">'+
         '<td>'+esc(badge)+local+'</td><td><i class="swatch" style="--swatch:'+color(b)+'"></i>'+esc(b.class)+'</td>'+
         '<td><div class="conf"><div class="meter"><i style="--width:'+(b.score*100)+'%"></i></div>'+num(b.score)+'</div></td></tr>';
    }).join('')||'<tr><td colspan="3">'+empty('本帧没有满足显示阈值的目标')+'</td></tr>';
    if(prior?.identity){
      const same=[...body.rows].find(r=>r.dataset.camera===prior.camera&&r.dataset.identity===prior.identity);
      same?.focus({preventScroll:true});
    }
    showDetails();
  }

  function showStats() {
    if(!frame)return;
    const metrics=currentRun.metrics||{};
    if(file) {
      const s=frame.channels[0].stats;
      diag.innerHTML='<h3>源文件</h3>'+row('画面来源','文件复核缓存')+row('原始帧号（从 0 起）',frame.key)+row('图像分辨率',page.dimensions.join(' × '))+
        row('复核分辨率',page.jpeg_dimensions.join(' × '))+row('检测 / 跟踪框',s.detection_count+' / '+s.track_count)+
        (s.clipped_tracks || s.invisible_tracks ? row('边缘裁剪 / 画外',s.clipped_tracks+' / '+s.invisible_tracks) : '')+
        row('当前来源',still?'图片检测':trackSource(s.tracks_source))+
        (s.corrected_from_frame_index>=0?row('校正起点',s.corrected_from_frame_index):'')+
        '<h3>文件处理</h3>'+row('实际检测帧',count(metrics.detected_frames))+
        (still?'':row('检测 / 输出 FPS',num(metrics.detection_fps)+' / '+num(metrics.output_fps))+
          row('跟踪预测 FPS',num(metrics.prediction_fps)))+
        '<p class="hint">画面按文件帧号与推理记录一一对应。'+(still?'':'时间轴为帧号除以视频标称帧率。')+
        '复核用 JPEG 在实验结束后单独生成。</p>';
      return;
    }
    diag.innerHTML='<h3>帧记录</h3>'+row('采集帧 ID',frame.channels.map(c=>c.frame??'—').join(' / '))+
      row('源帧序号',frame.channels.map(c=>c.source_sequence??c.stats?.source_sequence??'—').join(' / '))+
      (!single?row('配对容差',num(page.tolerance_ms,1)+' ms'):'')+
      (single&&typeof page.schedule==='string'&&page.schedule.startsWith('masks=')?
        row('核掩码（按 Worker）',page.schedule.slice(6)):row('调度',page.schedule||'—'))+
      row('画面来源',page.originals?'源清单':(page.retained||0)+' 帧缓存')+
      frame.channels.map((channel,i)=>{
        const s=channel.stats,m=metrics.channels?.[i]||metrics;
        return '<h3>'+cameraName(i)+'</h3>'+row('采集 / 检测 FPS',num(m.capture_fps)+' / '+num(m.detection_fps))+
          row(single?'预测 / 输出 FPS':'预测 / 本机预览 FPS',num(m.prediction_fps)+' / '+num(m.output_fps))+
          (s?row(single?'推理 Worker':'推理核心',single?s.worker??'—':'Core '+s.core)+
            row('RGA / RKNN',num(s.rga_ms)+' / '+num(s.rknn_ms)+' ms')+
            row('后处理',num(s.postprocess_ms)+' ms')+
            row(single?'到达至检测':'采集至检测',num(s.capture_to_detection_ms)+' ms')+
            (single?row('防抖 / 预测跨度',num(s.stabilize_ms)+' / '+num(s.prediction_ms)+' ms'):
              row('队列 / 重排',num(s.queue_ms)+' / '+num(s.reorder_ms)+' ms')):empty('该帧没有检测记录'));
      }).join('')+
      '<p class="hint">FPS 取实验窗口，耗时取当前帧。未记录的数据保留为空。'+(page.legacy?'旧版按相等时间戳显示，未运行帧配对器。':'')+'</p>'+
      '<a class="inline secondary" href="#monitor/'+encodeURIComponent(id)+'">'+icon('pulse')+'查看实验采样与流水线</a>';
  }

  async function compareViews(event,b) {
    const other=event.previous_view;
    if(!other||!b||b.gid!==event.gid)return;
    const list=[other,{...b,p:event.p,ms:event.ms}];
    const gallery=$('#viewPair');
    gallery.innerHTML=list.map(v=>'<button type="button" title="跳转到该次观测"><canvas width="260" height="174"></canvas>'+
      '<span>'+cameraName(v.cam)+' · L'+v.lid+'<br>'+time(v.ms)+'</span></button>').join('');
    const buttons=$$('button',gallery);
    const present=images[b.cam];
    const missing=imageErrors[b.cam];
    for(const [i,v] of list.entries()) {
      buttons[i].onclick=act(async()=>{
        if(mode!==-1&&mode!==v.cam)changeMode(v.cam);
        await goKey(v.p);
        if(closed||frame?.key!==v.p)return;
        const match=allBoxes.find(x=>x.cam===v.cam&&x.gid===event.gid);
        select(match);
        if(match&&match.score<+threshold.value)notify('该目标低于显示阈值，请降低阈值查看');
      });
    }
    await Promise.all(list.map(async(v,i)=>{
      const canvas=$('canvas',buttons[i]), ctx=canvas.getContext('2d');
      try {
        if(!flags.image){
          pixelGrid(ctx,canvas.width,canvas.height);
          const [x,y,r,d]=v.xyxy,sx=canvas.width/page.dimensions[0],sy=canvas.height/page.dimensions[1];
          ctx.strokeStyle=color(b,true);ctx.lineWidth=2;
          ctx.strokeRect(x*sx,y*sy,(r-x)*sx,(d-y)*sy);
          return;
        }
        const image=i?present:await imageFor(id,v.p,v.cam,lifetime.signal,page.jpeg_dimensions);
        if(!flags.image||!canvas.isConnected)return;
        if(!image){canvas.replaceWith(document.createTextNode(missing||'画面未保留'));return;}
        const [l,t,r,d]=v.xyxy;
        const scale=Math.min(canvas.width/(r-l),canvas.height/(d-t))*.88;
        ctx.translate(canvas.width/2,canvas.height/2);
        ctx.scale(scale,scale);ctx.translate(-(l+r)/2,-(t+d)/2);
        ctx.drawImage(image,0,0);
        ctx.lineWidth=2.5/scale;ctx.strokeStyle=color(b,true);
        ctx.strokeRect(l,t,r-l,d-t);
      } catch(e) {
        if(!closed)canvas.replaceWith(document.createTextNode(imageFailure(e)));
      }
    }));
  }

  let scoreIndex=0,caseGroup='',outcome='';
  function eventControls(data,checks) {
    const labels={all:'全部事件',...(!single&&{cross:'跨镜关联',association:'身份更新'}),
      gap:'丢失与重现',anomaly:'异常帧',...(checks.length&&{checks:'标注核验'})};
    return '<div class="bar"><select id="eventFilter" aria-label="事件类别">'+
      Object.entries(labels).map(([k,v])=>option(k,v,filter===k)).join('')+
      '</select><span class="muted">'+count(data.total)+' 条</span>'+iconBtn('reloadEvents','更新事件','refresh')+'</div>';
  }

  function linkChecks(data,checks) {
    const score=checks[scoreIndex],groups=Object.keys(score.link_groups);
    const statuses={wrong:'身份判错',missing:'观测缺失',correct:'判断正确'};
    const endpoint=(v,i,side)=>'<button class="plain" data-link="'+i+'" data-end="'+side+'" '+
      (v.p==null?'disabled title="原生记录中缺少该帧"':'title="定位对应画面"')+'><b>'+
      (v.cam?'B':'A')+' · 源帧 '+v.seq+'</b><small>'+(v.p==null?'未记录':time(v.ms))+
      (v.gid!=null?' · G'+v.gid:' · '+missLabel(v.missing))+'</small></button>';
    return (checks.length>1?'<select id="linkScore" aria-label="标注集">'+checks.map((s,i)=>
      option(i,s.dataset+' · '+s.options.confidence+' / '+s.options.iou,i===scoreIndex)).join('')+'</select>':'')+
      '<div class="check-controls"><select id="caseGroup" aria-label="核验分组">'+option('','所有分组')+
      groups.map(g=>option(g,groupLabel(g),g===caseGroup)).join('')+
      '</select><select id="outcome" aria-label="核验结果">'+option('','所有结果')+
      Object.entries(statuses).map(([k,v])=>option(k,v,outcome===k)).join('')+'</select></div>'+
      '<p class="hint">点击源帧定位。任一侧缺少匹配观测时，单独计入缺失。'+
      (page?.same_source?'本次为同源回放。':'')+'</p><div class="checks">'+
      (data.items.map((r,i)=>'<div class="link-check"><div class="bar"><b>'+esc(groupLabel(r.group))+
      ' · '+(r.expect_same?'同人':'异人')+'</b>'+tag(statuses[r.status],r.status==='wrong'?'danger':r.status==='missing'?'neutral':'')+
      '</div><div>'+endpoint(r.a,i,'a')+endpoint(r.b,i,'b')+'</div></div>').join('')||empty('此条件下没有标注核验项'))+'</div>';
  }

  function updateGidFilter() {
    const control=$('#gidFilter',eventsPane);
    if(!control)return;
    const gid=onlyGid??selectedBox?.gid;
    control.parentElement.hidden=gid==null;
    control.nextElementSibling.textContent=gid==null?'':'仅查看 G'+gid+' 的事件';
  }

  function identityScores(record) {
    return (record.quality||[]).filter(q=>q.prediction_verified&&q.options.mode==='global'&&
      Object.keys(q.link_groups||{}).length&&[0,1].every(i=>q.source_binding?.[i]?.verified&&
        q.source_binding[i].manifest_evidence==='experiment'));
  }

  async function showEvents(refreshScores=false) {
    const revision=++eventAction;
    let checks=identityScores(currentRun);
    if((refreshScores||!currentRun.quality)&&run.kind==='dual-replay'&&currentRun.status==='completed') {
      // CLI scores can arrive after the recording was opened. Preserve the
      // selected score by digest, since files are sorted by name.
      const previous=checks[scoreIndex]?.file;
      const result=await request('report',{id},null,lifetime.signal);
      if(closed||revision!==eventAction)return;
      currentRun=result;
      checks=identityScores(result);
      const next=checks.findIndex(q=>q.file===previous);
      if(next<0&&filter==='checks') {
        caseGroup='';outcome='';offset=0;
        if(!checks.length)filter='all';
      }
      scoreIndex=Math.max(0,next);
    }
    const review=filter==='checks'&&checks.length;
    const data=review?await request('checks',{id,score:checks[scoreIndex].file,group:caseGroup,outcome,offset},null,lifetime.signal):
      await request('events',{id,filter,offset,gid:onlyGid},null,lifetime.signal);
    if(closed||revision!==eventAction)return;
    const pageSize=data.limit||80;
    eventsPane.innerHTML=eventControls(data,checks)+(review?linkChecks(data,checks):
      (single?'':'<label class="inline hint"><input type="checkbox" id="gidFilter" '+(onlyGid!==null?'checked':'')+'><span></span></label>')+
      '<p class="hint">观测间隔超过 500 ms 标记为中断。'+(single?'':
        '交接候选要求对侧检测记录覆盖后续 500 ms，需人工复核。'+
        (!run.params.web_fps?'未保存配对索引，双路均缺检测记录时无法定位。':''))+'</p>'+
      '<div class="events">'+(data.items.map((r,i)=>'<button class="event" data-event="'+i+'" title="'+
      esc((r.method||'')+'　余弦 '+num(r.similarity,3)+'　OSNet '+num(r.osnet)+' ms')+'"><time>'+time(r.ms)+'</time>'+
      eventNames[r.kind]+'<small>'+(r.cam?'B':'A')+' '+(r.gid?'G'+r.gid:'')+' '+(r.lid?'L'+r.lid:'')+'</small></button>').join('')||
      empty('当前筛选没有事件'))+'</div>')+
      '<div class="bar">'+(offset?btn('older','上一页','prev','plain'):'')+
      (offset+data.items.length<data.total?btn('newer','下一页','next','plain'):'')+'</div><div id="evidence"></div>';
    eventsPane.scrollTop=0;
    $('#eventFilter').onchange=act(async e=>{filter=e.target.value;offset=0;await showEvents();});
    $('#reloadEvents').onclick=act(()=>showEvents(true));
    if($('#older'))$('#older').onclick=act(async()=>{offset=Math.max(0,offset-pageSize);await showEvents();});
    if($('#newer'))$('#newer').onclick=act(async()=>{offset+=pageSize;await showEvents();});
    if(review) {
      if($('#linkScore'))$('#linkScore').onchange=act(async e=>{scoreIndex=+e.target.value;caseGroup='';offset=0;await showEvents();});
      $('#caseGroup').onchange=act(async e=>{caseGroup=e.target.value;offset=0;await showEvents();});
      $('#outcome').onchange=act(async e=>{outcome=e.target.value;offset=0;await showEvents();});
      for(const n of $$('[data-link]',eventsPane))n.onclick=act(async()=>{
        const v=data.items[n.dataset.link][n.dataset.end];
        if(v.p==null)return;
        if(mode!==-1&&mode!==v.cam)changeMode(v.cam);
        await goKey(v.p);
        if(closed||revision!==eventAction||frame?.key!==v.p)return;
        const b=v.gid==null?null:allBoxes.find(x=>x.cam===v.cam&&x.gid===v.gid);
        select(b);
        if(b&&b.score<+threshold.value)notify('该目标低于显示阈值，请降低阈值查看');
        for(const el of $$('[data-link]',eventsPane))el.classList.toggle('selected',el===n);
      });
      return;
    }
    updateGidFilter();
    if($('#gidFilter'))$('#gidFilter').onchange=act(async e=>{
      onlyGid=e.target.checked?(selectedBox?.gid??null):null;offset=0;await showEvents();
    });
    for(const node of $$('[data-event]',eventsPane))node.onclick=act(async()=>{
      const event=data.items[node.dataset.event];
      if(mode!==-1&&mode!==event.cam)changeMode(event.cam);
      await goKey(event.p);
      if(closed||revision!==eventAction||frame?.key!==event.p)return;
      const b=event.lid==null?null:allBoxes.find(x=>x.cam===event.cam&&x.lid===event.lid&&
        (event.gid==null||x.gid===event.gid));
      select(b);
      if(b&&b.score<+threshold.value)notify('该目标低于显示阈值，请降低阈值查看');
      const method={new:'新建身份',peer:'同批互配',gallery:'跨镜历史匹配',retained:'沿用绑定'};
      $('#evidence').innerHTML='<h3>'+eventNames[event.kind]+' · '+cameraName(event.cam)+'</h3>'+
        (event.previous_view?'<div id="viewPair"></div><small>上次跨路观测与本次观测，可点击定位</small>':'')+
        row('帧序号',position+1)+(event.gid?row('关联方式',method[event.method]||'未记录')+
        row('余弦相似度',num(event.similarity,3))+row('OSNet 耗时',num(event.osnet,2)+' ms')+
        row('关联总延迟',num(event.age,2)+' ms'):'');
      node.after($('#evidence'));
      for(const el of $$('[data-event]',eventsPane))el.classList.toggle('selected',node===el);
      if(event.previous_view)await compareViews(event,b);
    });
  }

  function changeMode(newMode) {
    mode=newMode; viewport.classList.toggle('solo',single||mode!==-1);
    views.forEach((v,i)=>v.hidden=mode!==-1&&mode!==i);
    if(!single) {
      $('#layout').classList.toggle('active',mode!==-1);
      $('#layout').title=mode===-1?'单独查看相机 A':mode===0?'单独查看相机 B':'返回双路';
    }
    renderRows();draw();
  }

  function setPosition(index) {
    const currentRow=page.frames[index-page.start];
    if(!currentRow)return;
    frame=currentRow;position=index;
    if(following){
      if(frame.key===liveHistory.at(-1)?.key)liveHistory.pop();
      if(frame.key<liveHistory.at(-1)?.key)liveHistory.length=0;
      liveHistory.push(frame);
      if(liveHistory.length>35)liveHistory.shift();
    }
    const history=following?liveHistory:page.frames.slice(Math.max(0,index-page.start-34),index-page.start+1);
    allBoxes=frame.channels.flatMap((channel,cam)=>channel.boxes.map(b=>{
      const path=[];
      if(b.lid!==null && flags.trails)for(const r of history){
        const c=r.channels[cam],other=c.boxes.find(x=>x.lid===b.lid&&(x.gid==null||b.gid==null||x.gid===b.gid));
        if(other)path.push([r.key,cam,c.timestamp,(other.xyxy[0]+other.xyxy[2])/2,other.xyxy[3]]);
      }
      return {...b,cam,pair:frame.key,path,source:channel.stats?.tracks_source};
    }));
    seek.max=page.total-1;seek.value=position;
    $('#clock').textContent=time(frame.ms)+' / '+time(page.duration_ms);
    $('#position').dataset.pair=frame.key;
    $('#position').textContent='帧 '+count(position+1)+' / '+count(page.total);
    const [a,b]=frame.channels;
    const skew=a.timestamp!=null&&b?.timestamp!=null?Math.abs(b.timestamp-a.timestamp):null;
    $('#channels').innerHTML=frame.channels.map((c,i)=>
      '<span><b>'+cameraName(i)+'</b>　'+(c.stats?(single?'预测跨度 '+num(c.stats.prediction_ms,1)+' ms':'Core '+c.stats.core+' · '+num(c.stats.capture_to_detection_ms,1)+' ms'):'无检测记录')+'</span>').join('')+
      (single?'':'<span>'+(page.legacy?'旧日志对时':'时间差')+' <b>'+num(skew)+' ms</b></span>');
    $('#resolution').textContent=page.dimensions.join(' × ')+(page.fps[0]?'　'+num(page.fps[0],1)+' FPS':'');
    $('#resolution').title='源尺寸及协商或清单标称帧率';
    const source=file?(still?'图片复核':'文件回放 · 按帧号对齐'):page.same_source?'同源双路回放 · 不用于现场关联验收':camera?'USB 实摄 · 仅保留最近缓存':
      (run.scenario==='dual-handoff'?'受控交接夹具':'MJPEG 回放')+(page.legacy?' · 旧版时间戳':'');
    $('#origin').textContent=source+(page.frame_integrity===false?' · 旧记录 · 图像未逐帧校验':'');
    $('#follow').hidden=!live||following;
    prevBtn.disabled=position<=0;nextBtn.disabled=position>=page.total-1;
    if(live)updateMetrics();
    if(following)showPlaying();
    if(!selected&&!following&&visible().length&&(position===0||available()))
      select(visible().find(b=>b.gid!=null)||visible()[0]);
    else if(selectedBox?.lid!=null&&selectedBox.gid==null){
      const assigned=allBoxes.find(b=>b.cam===observation.cam&&b.pair===observation.pair&&
          b.det===observation.det&&b.lid===observation.lid&&b.gid!=null);
      if(assigned)select(assigned);
    }
    if(current())selectedBox=current();
    if(selectedBox?.lid!=null&&!trackPending&&!page.indexing&&
       (!trajectory||(live&&performance.now()-trackUpdated>=1000)))refreshTrack();
    renderRows();draw();
    if(tab==='diagnostics')showStats();
  }

  function showPlaying(){
    playBtn.innerHTML=icon('pause');playBtn.title='暂停';playBtn.setAttribute('aria-label','暂停');
  }
  function cancelReads() {
    ++action;clearTimeout(timer);fetchController?.abort();
    for(const entry of prefetched.values())entry.controller.abort();
    prefetched.clear();
  }
  function pause() {
    cancelReads();paused=true;following=false;failures=0;
    playBtn.innerHTML=icon('play');playBtn.title='播放';playBtn.setAttribute('aria-label','播放');
    $('#follow').hidden=!live||following;
  }

  function tick() {
    if (closed||paused)return;
    if(position>=page.total-1){pause();return;}
    const next=page.frames[position+1-page.start];
    const due=anchor+(next?.ms??(frame.ms+33))/(+$('#speed').value);
    timer=setTimeout(act(async()=>{
      if(paused)return;
      let nextIndex=position+1;
      const dueMs=(performance.now()-anchor)*+$('#speed').value;
      while(nextIndex+1<page.start+page.frames.length && page.frames[nextIndex+1-page.start].ms<=dueMs)nextIndex++;
      await move(nextIndex);
      if(!closed&&!paused)tick();
    }),Math.max(0,due-performance.now()));
  }

  async function move(index,key=null,reload=false) {
    if(closed)return;
    clearTimeout(timer);
    const revision=++action;
    fetchController?.abort();fetchController=new AbortController();
    const signal=fetchController.signal;
    let nextPage=page;
    if(!page||key!=null||reload||index<page.start||index>=page.start+page.frames.length){
      try {
        nextPage=await request('page',{id,start:!page&&camera&&!live&&flags.image?-1:Math.max(0,index-24),
          size:following?1:72,seek:key,live:following?1:0},null,signal);
      } catch(e) {
        if(closed||revision!==action||e.name==='AbortError')return;
        // Don't leave an unverified live frame on screen as a completed report.
        if([400,422].includes(e.status)) {
          close();
          root.innerHTML='<section class="panel intro">'+icon('video')+'<h2>这份回放无法通过校验</h2><p>'+
            esc(e.message)+'</p>'+btn('reopen','重新加载','refresh','main')+'</section>';
          $('#reopen',root).onclick=reopen;
          throw new DOMException('回放校验失败','AbortError');
        }
        if(!reload||!paused) {
          pause();
          if(page){seek.value=position;draw();}
        }
        throw e;
      }
      if(closed||revision!==action)return;
      if(!nextPage.total) {
        if(following||nextPage.indexing)scheduleRead(300);
        else views.forEach(v=>$('.hint-image',v).textContent='未记录可分析画面');
        return;
      }
      if(following||key!=null||(!page&&camera&&flags.image))index=nextPage.start;
      index=Math.min(index,nextPage.total-1);
      if(index<nextPage.start||index>=nextPage.start+nextPage.frames.length)index=nextPage.start;
    }
    const target=nextPage.frames[index-nextPage.start];
    const load=(r,signal)=>Promise.all(r.channels.map(async (c,i)=>{
      if(!flags.image||!c.image)return {};
      if(live&&r.key===frame?.key&&images[i])return {image:images[i]};
      try{return {image:await imageFor(id,r.key,i,signal,nextPage.jpeg_dimensions)};}
      catch(e){return {error:imageFailure(e)};}
    }));
    const imgs=await ((!reload?prefetched.get(target.key)?.promise:null)??load(target,signal));
    if(closed||revision!==action)return;
    if(file&&!page) {
      const [width,height]=nextPage.dimensions;
      viewport.style.setProperty('--ratio',width/height);
    }
    // A failed digest check invalidates only this channel. Clear the old canvas
    // and keep the other image, timestamps and detection records aligned.
    page=nextPage;images=imgs.map(item=>item.image);imageErrors=imgs.map(item=>item.error);
    setPosition(index);
    const future=!paused&&!following&&page.originals?page.frames.slice(index-page.start+1,index-page.start+3):[];
    for(const [k,entry] of prefetched)if(!future.some(f=>f.key===k)){
      entry.controller.abort();prefetched.delete(k);
    }
    for(const f of future)if(!prefetched.has(f.key)){
      const controller=new AbortController();
      prefetched.set(f.key,{controller,promise:load(f,controller.signal)});
    }
    if(following||(page.indexing&&paused&&!dragging))
      scheduleRead(following?Math.max(60,1000/(run.params.web_fps||8)):80);
  }

  function scheduleRead(delay) {
    clearTimeout(timer);
    const revision=action;
    timer=setTimeout(()=>{if(!closed&&revision===action)readPage();},delay);
  }

  const targetPair=location.hash.split('/')[2];
  const initialKey=!single&&/^\d+$/.test(targetPair)&&Number.isSafeInteger(+targetPair)?+targetPair:null;
  async function readPage() {
    const revision=action+1;
    try {
      // Late events can insert a lower pair ID. Preserve a paused selection by key, not ordinal.
      const keep=page&&paused&&!following&&!dragging?frame?.key:null;
      await move(Math.max(position,0),page?keep:initialKey,true);
      if(revision===action)failures=0;
    } catch(e) {
      if(closed||revision!==action||e.name==='AbortError')return;
      const retry=!e.status||e.status===408||e.status>=500||(following&&e.status===404);
      if(retry&&(following||failures<3)) {
        const delay=Math.min(3000,300*2**Math.min(4,failures++));
        if(page)$('#origin').textContent='画面更新暂停 · 正在重试';
        scheduleRead(delay);
        return;
      }
      pause();
      if(page)notify(e.message);
      else views.forEach(v=>$('.hint-image',v).textContent=e.message);
    }
  }

  async function goKey(key) {pause();await move(position,key);}
  async function step(delta) {
    pause();if(!page)return;
    if(available()){
      const keys=delta>0?page.available:[...page.available].reverse();
      const k=keys.find(p=>delta>0?p>frame.key:p<frame.key);
      if(k!=null)return goKey(k);
      notify('已到缓存边界');return;
    }
    await move(Math.max(0,Math.min(page.total-1,position+delta)));
  }
  async function togglePlay() {
    if(!page)return;
    if(!paused||following){pause();return;}
    if(available()){
      if(frame.key>=page.available.at(-1))await goKey(page.available[0]);
      if(closed)return;
      clearTimeout(timer);paused=false;
      const advance=act(async()=>{
        if(paused||closed)return;
        const k=page.available.find(k=>k>frame.key);
        if(k==null){pause();return;}
        await move(position,k);
        if(!paused&&!closed)timer=setTimeout(advance,1000/(run.params.web_fps||8)/+$('#speed').value);
      });
      timer=setTimeout(advance,100);
    } else {
      if(position===page.total-1)await move(0);
      if(closed)return;
      clearTimeout(timer);paused=false;anchor=performance.now()-frame.ms/+$('#speed').value;tick();
    }
    if(!paused)showPlaying();
  }
  function keyboard(e) {
    if($('#dialog').open||e.ctrlKey||e.metaKey||e.altKey||e.target.closest('input,select,button,[tabindex="0"]'))return;
    if(e.key===' '){e.preventDefault();act(togglePlay)();}
    if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();act(()=>step(e.key==='ArrowLeft'?-1:1))();}
  }
  window.addEventListener('keydown',keyboard);
  const resize=new ResizeObserver(()=>draw());
  resize.observe(viewport);resize.observe(graph);
  playBtn.onclick=act(togglePlay);prevBtn.onclick=act(()=>step(-1));nextBtn.onclick=act(()=>step(1));
  $('#source').onclick=()=>choose();
  $('#speed').onchange=()=>{if(!paused)anchor=performance.now()-frame.ms/+$('#speed').value;};
  seek.oninput=()=>{pause();dragging=true;if(page)bars(graph,page,+seek.value);};
  seek.onchange=act(async()=>{
    const reload=refreshOnSeek;
    dragging=false;refreshOnSeek=false;
    await move(+seek.value,null,reload);
  });
  $('#follow').onclick=act(async()=>{if(!live)return;pause();following=true;await readPage();});
  threshold.oninput=()=>{
    threshold.style.setProperty('--fill',+threshold.value*100+'%');
    $('.threshold output').textContent=num(+threshold.value);
    renderRows();draw();
  };
  $('#boxRows').onclick=e=>{
    const tr=e.target.closest('[data-index]');
    if(!tr)return;
    const keyboard=e.detail===0;
    select(visible()[tr.dataset.index]);
    if(keyboard)$('#boxRows [aria-current=true]')?.focus({preventScroll:true});
  };
  $('#boxRows').onkeydown=e=>{
    if(['Enter',' '].includes(e.key)){e.preventDefault();e.target.click();}
    if(['ArrowDown','ArrowUp'].includes(e.key)){
      e.preventDefault();
      const next=e.key==='ArrowDown'?e.target.nextElementSibling:e.target.previousElementSibling;
      next?.focus();
    }
  };
  for(const t of $$('[data-tab]'))t.onclick=act(async()=>{
    tab=t.dataset.tab;
    for(const b of $$('[data-tab]')) {
      b.classList.toggle('active',b===t);$('#'+b.dataset.tab).hidden=b!==t;
    }
    if(tab==='events')await showEvents();
    if(tab==='diagnostics')showStats();
  });
  if(!single)$('#layout').onclick=()=>changeMode(mode===1?-1:mode+1);
  views.forEach((v,cam)=>{
    const focus=$('.focus',v);
    if(focus)focus.onclick=()=>changeMode(mode===cam?-1:cam);
    $('canvas',v).onclick=e=>{
      if(!page)return;
      const rect=e.target.getBoundingClientRect(),x=(e.clientX-rect.x)*page.dimensions[0]/rect.width,y=(e.clientY-rect.y)*page.dimensions[1]/rect.height;
      const hit=visible().filter(b=>b.cam===cam&&x>=b.xyxy[0]&&x<=b.xyxy[2]&&y>=b.xyxy[1]&&y<=b.xyxy[3]);
      const area=b=>(b.xyxy[2]-b.xyxy[0])*(b.xyxy[3]-b.xyxy[1]);
      select(hit.sort((a,b)=>area(a)-area(b))[0]);
      const row=$('#boxRows [aria-current=true]');
      if(row&&tab==='list') {
        const list=$('.targets'),bounds=list.getBoundingClientRect(),cell=row.getBoundingClientRect();
        const top=bounds.top+$('thead',list).offsetHeight;
        if(cell.top<top)list.scrollTop+=cell.top-top;
        else if(cell.bottom>bounds.bottom)list.scrollTop+=cell.bottom-bounds.bottom;
      }
    };
  });
  $('#expand').onclick=act(async()=>{if(document.fullscreenElement)await document.exitFullscreen();else await viewport.requestFullscreen();});
  $('#overlays').onclick=()=>{
    const d=modal('显示选项',Object.entries({image:'原始画面',boxes:'检测框',labels:'类别、置信度与身份',trails:'运动轨迹'}).map(([key,label])=>
      '<label class="inline setting"><input type="checkbox" data-flag="'+key+'" '+(flags[key]?'checked':'')+'>'+label+'</label>').join('')+
      '<p class="hint">关闭原始画面后，本标签页停止请求新图片，按各路像素坐标绘制结果。板端采集与保存策略保持不变。</p>'+
      '<p class="hint">显示阈值只影响当前画面和列表。轨迹与时间轴保留原始记录。</p>');
    for(const input of $$('[data-flag]',d))input.onchange=act(async()=>{
      flags[input.dataset.flag]=input.checked;
      if(input.dataset.flag!=='image'){if(frame)setPosition(position);return;}
      sessionStorage.setItem('hidePixels',flags.image?'0':'1');
      const resume=following;
      pause();following=resume;
      if(resume)$('#follow').hidden=true;
      images=[];imageErrors=[];
      // Clear hidden cameras as well. A delayed thumbnail must not disclose pixels after a toggle.
      for(const canvas of $$('.view canvas'))canvas.width=canvas.width;
      $('#viewPair')?.replaceChildren();
      if(frame)draw();
      if(following||!frame)await readPage();
      else await move(position);
    });
  };
  function close() {
    closed=true;live=false;paused=true;
    resize.disconnect();cancelReads();
    lifetime.abort();
    window.removeEventListener('keydown',keyboard);
  }
  updateMetrics();
  if(initialKey!=null&&live)pause();
  readPage();
  return {
    id,
    get live(){return live;},
    async finished(result) {
      if(closed||!live||result.run_id!==id)return;
      live=false;currentRun=result;updateMetrics();
      const badge=$(".source>.tag");badge.textContent=camera?"实摄记录":"离线回放";$("#follow").hidden=true;
      // Preserve a scrub in progress, but fetch the final frame range on release.
      if(dragging)refreshOnSeek=true;
      else {pause();await readPage();}
      if(!closed){
        refreshTrack();
        if(tab==='events')await showEvents();
        if(tab==='diagnostics')showStats();
      }
    },
    close
  };
}
