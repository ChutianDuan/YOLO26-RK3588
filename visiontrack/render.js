import {request, num} from './ui.js';

const palette=['#007f72','#2462cf','#a46300','#744fc3','#c74553','#007994','#a43698','#41801e'];
const bright=['#26f0cf','#61afff','#ffc62b','#bc98ff','#ff7a80','#46e9ff','#ff88e4','#a8ed69'];

export function identity(box) {
  if (box.gid!=null) return 'G'+box.gid;
  if (box.lid!=null) return 'C'+box.cam+'L'+box.lid;
  return 'D'+box.cam+'-'+box.det+'-'+box.pair;
}
export function color(box,light=false) {
  const n=box.gid!=null?box.gid-1:(box.lid??box.det)+box.cam*3;
  return (light?bright:palette)[n%palette.length];
}
export function idText(box) {
  return [box.gid!=null?'G'+box.gid:'',box.lid!=null?'L'+box.lid:''].filter(Boolean).join(' · ')||'未跟踪';
}
export async function imageFor(id,pair,camera,signal,[width,height]) {
  const blob=await request('picture',{id,pair,camera},null,signal,true);
  const url=URL.createObjectURL(blob);
  try {
    const img=new Image();
    img.src=url;
    await img.decode();
    if(img.naturalWidth!==width || img.naturalHeight!==height)throw Error('回放画面与记录尺寸不一致');
    return img;
  } finally { URL.revokeObjectURL(url); }
}

function ctxFor(canvas) {
  const w=canvas.clientWidth,h=canvas.clientHeight,scale=Math.max(1,Math.min(2,devicePixelRatio||1));
  if(!w||!h)return null;
  if(canvas.width!==Math.round(w*scale)||canvas.height!==Math.round(h*scale)){
    canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
  }
  const ctx=canvas.getContext('2d');
  ctx.setTransform(scale,0,0,scale,0,0);
  ctx.clearRect(0,0,w,h);
  return ctx;
}

function lines(ctx,points,transform,stroke) {
  if(points.length<2)return;
  ctx.beginPath();let prev=null;
  for(const p of points) {
    const xy=transform(p);
    if(!xy) {prev=null; continue;}
    const gap=prev&&(p[6]!==undefined&&prev[6]!==undefined?p[6]!==prev[6]:p[2]-prev[2]>500);
    if(!prev||gap)ctx.moveTo(...xy);else ctx.lineTo(...xy);
    prev=p;
  }
  ctx.strokeStyle=stroke;ctx.lineJoin='round';ctx.lineWidth=2.4;ctx.stroke();
}

// Pixel coordinates are local to each camera. The grid does not imply a ground calibration.
export function pixelGrid(ctx,w,h) {
  ctx.fillStyle='#142832';ctx.fillRect(0,0,w,h);
  ctx.lineWidth=1;ctx.strokeStyle='#29424d';
  ctx.beginPath();
  for(let i=1;i<8;i++){
    ctx.moveTo(w*i/8,0);ctx.lineTo(w*i/8,h);
    ctx.moveTo(0,h*i/8);ctx.lineTo(w,h*i/8);
  }
  ctx.stroke();
  ctx.font='12px Arial,sans-serif';ctx.fillStyle='#aec1c7';
  ctx.fillText('像素坐标 · 已隐藏原图',12,h-12);
}

export function paint(canvas,img,channel,boxes,selected,trajectory,flags,cam,[sourceW,sourceH]) {
  const ctx=ctxFor(canvas);
  if(!ctx||(!img&&flags.image))return;
  const w=canvas.clientWidth,h=canvas.clientHeight, sx=w/sourceW,sy=h/sourceH;
  if(flags.image){
    const roi=channel.stats?.roi||[0,0,img.naturalWidth,img.naturalHeight];
    ctx.drawImage(img,...roi,0,0,w,h);
  } else pixelGrid(ctx,w,h);
  const current=boxes.filter(b=>b.cam===cam).sort((a,b)=>a.score-b.score);
  // Keep the camera badge and the expand control readable even at the image edges.
  const taken=[[0,0,93,42],[w-43,0,w,43]];
  if(flags.trails) {
    for(const b of current) {
      if (b.lid==null) continue;
      let points=b.path;
      if(identity(b)===selected&&trajectory) {
        const observed=trajectory.points.filter(p=>p[1]===cam&&p[2]<=channel.timestamp);
        const last=observed.at(-1)?.[2]??-Infinity;
        points=observed.concat(b.path.filter(p=>p[2]>last));
      }
      lines(ctx,points,p=>[p[3]*sx,p[4]*sy],color(b,true));
    }
  }
  for(const b of current) {
    const active=identity(b)===selected;
    const [x1,y1,x2,y2]=b.xyxy;
    const x=x1*sx, y=y1*sy, width=(x2-x1)*sx,height=(y2-y1)*sy;
    const tint=color(b,true);
    ctx.globalAlpha=(selected && !active) ? .76 : 1;
    ctx.strokeStyle=tint;ctx.lineWidth=active?3:1.8;
    if(flags.boxes)ctx.strokeRect(x,y,width,height);
    if(flags.boxes&&active) {
      ctx.fillStyle=tint+'26';ctx.fillRect(x,y,width,height);
      ctx.lineWidth=1;ctx.strokeStyle='white';
      ctx.strokeRect(x+2,y+2,Math.max(0,width-4),Math.max(0,height-4));
    }
    ctx.globalAlpha=1;
  }
  if(!flags.labels)return;
  ctx.font='bold '+(w<390?10:w<580?11:14)+'px Arial,sans-serif';
  current.sort((a,b)=>(identity(b)===selected)-(identity(a)===selected)||b.score-a.score);
  for(const b of current) {
    const [x1,y1,x2,y2]=b.xyxy;
    const text=[b.gid!=null?'G'+b.gid:null,b.lid!=null?'L'+b.lid:null,b.class,num(b.score)].filter(Boolean).join(' ');
    const width=ctx.measureText(text).width+10, height=w<580?18:23;
    const x=Math.max(1,Math.min(w-width-1,x1*sx));
    let y=Math.max(1,y1*sy-height-2);
    const overlaps=top=>taken.some(([l,t,r,bot])=>x<r&&x+width>l&&top<bot&&top+height>t);
    for(const top of [y,y1*sy+2,Math.max(43,y1*sy+2),y2*sy+2,y2*sy-height-2,y-height-2,y+height+2]) {
      if(top>=1&&top+height<h&&!overlaps(top)){y=top;break;}
    }
    if(overlaps(y))continue;
    taken.push([x,y,x+width+1,y+height+1]);
    ctx.fillStyle=color(b);
    ctx.beginPath();ctx.roundRect(x,y,width,height,3);ctx.fill();
    ctx.fillStyle='white';ctx.textBaseline='middle';ctx.fillText(text,x+5,y+height/2+.5);
  }
}

export function bars(canvas,page,position) {
  const ctx=ctxFor(canvas);
  if(!ctx)return;
  const w=canvas.clientWidth, left=w>390?68:29, width=w-left-42, floor=canvas.clientHeight-28, top=9;
  canvas.parentElement.style.setProperty('--axis-left',left+'px');
  const max=Math.max(2,...page.bins.filter(Number.isFinite)), step=width/page.total;
  const cap=Math.ceil(max/2)*2;
  ctx.font=(w>600?'12px':'11px')+' Arial,sans-serif';ctx.fillStyle='#374659';ctx.textAlign='right';
  for(const value of [0,cap/2,cap]){
    const y=floor-value/cap*(floor-top);
    ctx.fillText(String(value),left-7,y+4);
    ctx.fillStyle='#e5ebee';ctx.fillRect(left-1,y,width+2,1);ctx.fillStyle='#374659';
  }
  if(w>390) {ctx.textAlign='left';ctx.fillText('目标数',0,top+4);}
  page.bins.forEach((v,i)=>{
    const x=left+step*i*page.bin_size;
    const extent=Math.min(left+width-x,step*page.bin_size);
    ctx.fillStyle=v===null?'#e0e7eb':'#96ded8';
    const height=v===null?4:(floor-top)*v/cap;
    ctx.fillRect(x,floor-height,Math.max(1,extent-1.6),height);
  });
  const markers=Math.min(w<520?4:10,page.total-1);
  ctx.textAlign='center';ctx.fillStyle='#455368';
  for(let i=0;i<=markers;i++){
    const fraction=i/Math.max(1,markers);
    const value=Math.floor((page.total-1)*fraction)+1;
    ctx.fillText(String(value),left+fraction*width,floor+20);
  }
  ctx.fillText('帧',w-7,floor+20);
  const x=left+width*(position/Math.max(1,page.total-1));
  ctx.fillStyle='#006f65';ctx.fillRect(x-1,top+4,2,floor-top-3);
  ctx.beginPath();ctx.arc(x,top+4,4.5,0,2*Math.PI);ctx.fill();
}

export function trackMap(canvas,trajectory,{tint,cursor,image,roi}) {
  const ctx=ctxFor(canvas);
  if(!ctx||!trajectory)return [];
  const w=canvas.clientWidth, h=canvas.clientHeight, ground=canvas.id==='ground';
  const [left,bottom,right,top]=ground?trajectory.bounds:[0,0,...trajectory.dimensions];
  const scale=Math.min((w-58)/(right-left),(h-44)/(top-bottom));
  const width=scale*(right-left),height=scale*(top-bottom);
  const l=(w-width)/2+11,t=(h-height)/2-5;
  const coord=p=>{
    if(ground&&!p[5])return null;
    const [x,y]=ground?p[5]:[p[3],p[4]];
    return [l+(x-left)*scale,t+(ground?top-y:y)*scale];
  };
  if(image&&!ground) {
    ctx.globalAlpha=.28;
    ctx.drawImage(image,...(roi||[0,0,image.naturalWidth,image.naturalHeight]),l,t,width,height);
    ctx.globalAlpha=1;
  }
  const steps=width<290?2:4;
  ctx.font='11px Arial, sans-serif';ctx.fillStyle='#465963';ctx.strokeStyle='#657d9044';ctx.lineWidth=1;
  const label=v=>num(v,ground?1:0);
  for(let i=0;i<=steps;i++){
    const x=l+i*width/steps,y=t+i*height/steps;
    ctx.beginPath();ctx.moveTo(x,t);ctx.lineTo(x,t+height);
    ctx.moveTo(l,y);ctx.lineTo(l+width,y);ctx.stroke();
    ctx.textAlign='center';ctx.textBaseline='top';
    ctx.fillText(label(left+i*(right-left)/steps),x,t+height+6);
    ctx.textAlign='right';ctx.textBaseline='middle';
    ctx.fillText(label(ground?top-i*(top-bottom)/steps:i*top/steps),l-5,y);
  }
  const hits=[];
  const mark=(p,r,fill,stroke)=>{
    const xy=p&&coord(p);if(!xy)return;
    ctx.setLineDash([]);ctx.beginPath();ctx.arc(...xy,r,0,2*Math.PI);
    ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke();
  };
  for(let cam=0;cam<2;cam++) {
    const path=trajectory.points.filter(p=>p[1]===cam && (ground||Number(canvas.dataset.cam)===cam));
    if(ground&&cam)ctx.setLineDash([6,4]);
    lines(ctx,path,coord,tint);
    mark(path[0],4,'white',tint);mark(path.at(-1),4,tint,'white');
    for(const p of path) {
      const location=coord(p);
      if(location)hits.push([p,...location]);
    }
    if(path.includes(cursor)) {
      mark(cursor,8,'#ffffffcc',tint);
      mark(cursor,4,tint,'white');
    }
  }
  return hits;
}
