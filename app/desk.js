"use strict";
const $ = id => document.getElementById(id);
const icons = {
 grid:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
 list:"M8 5h13M8 12h13M8 19h13M3 5h1M3 12h1M3 19h1",
 download:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
 upload:"M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
 fit:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6M8 8h8v8H8z",
 expand:"M14 3h7v7M21 3l-8 8M3 14v7h7M3 21l8-8",
 scan:"M3 8V3h5m8 0h5v5m0 8v5h-5m-8 0H3v-5M2 12h20M8 8h8v8H8z",
 play:"M6 4v16l14-8z",minus:"M5 12h14",plus:"M5 12h14M12 5v14",
 trash:"M3 6h18M9 6V3h6v3m-10 0 1 15h12l1-15M10 10v7m4 0v7"
};
for(const el of document.querySelectorAll('[data-i]')){
 el.insertAdjacentHTML('afterbegin','<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[el.dataset.i]+'"/></svg>');
}
let items=[], active, selected=-1, locked=false, stop=false, overlay=true, descending=true, notice;
let zoom=1, dx=0, dy=0, view, drag;
const cv=$('image'), ctx=cv.getContext('2d');
const text=(id,v)=>$(id).textContent=v;
const pct=v=>(v*100).toFixed(1);
const pad=i=>String(i+1).padStart(2,'0');
function toast(msg){
 clearTimeout(notice);text('toast',msg);
 notice=setTimeout(()=>text('toast',''),3000);
}
function button(parent, label, fn){
 const b=document.createElement('button');
 b.textContent=label;b.onclick=fn;parent.append(b);return b;
}
function status(it){
 return it.running?'检测中':it.error?'失败':!it.result?'待检测':it.result.boxes.length?'待复核':'未检出';
}
const pageSize=6;
let page=0, visible=[], job=null;
function summary(){
 const good=items.reduce((n,it)=>n+Number(!!it.result),0);
 const bad=items.reduce((n,it)=>n+Number(!!it.error),0);
 text('count',items.length);
 $('retry').hidden=!bad;
 $('retry').disabled=locked;
 $('folder').disabled=locked;
 $('progress').hidden=!items.length;
 const done=job?job.done:good+bad,total=job?job.total:items.length;
 $('meter').max=total||1;$('meter').value=done;
 text('summary','成功 '+good+' · 失败 '+bad+' · 未完成 '+(items.length-good-bad));
 const running=items.find(it=>it.running);
 text('work',job?(running?'检测中 '+running.name:job.state)+'  '+done+'/'+total:'就绪');
 $('prev').disabled=!page;$('next').disabled=(page+1)*pageSize>=items.length;
 text('page',items.length?(page+1)+' / '+Math.ceil(items.length/pageSize):'');
 for(const {it,b,flag} of visible){
  b.title=it.name+' · '+status(it);
  b.classList.toggle('active',it===active);
  flag.textContent=it.running?'…':it.error?'失败':it.result?it.result.boxes.length+' 处':'';
  flag.className=it.error?'warn':'';
 }
}
function release(){
 for(const row of visible)URL.revokeObjectURL(row.url);
 visible=[];
}
function queue(){
 release();
 const strip=$('strip');strip.replaceChildren();
 items.slice(page*pageSize,(page+1)*pageSize).forEach((it,i)=>{
  const b=button(strip,'',()=>activate(it)),url=URL.createObjectURL(it.file);
  const img=new Image(),num=document.createElement('span'),flag=document.createElement('u');
  img.decoding='async';img.src=url;img.alt='预览';
  num.textContent=pad(page*pageSize+i);
  b.append(img,num,flag);visible.push({it,url,flag,b});
 });
 summary();
}
$('prev').onclick=()=>{if(page){page--;queue()}};
$('next').onclick=()=>{if((page+1)*pageSize<items.length){page++;queue()}};
function activate(it){
 if(active&&active!==it){
  URL.revokeObjectURL(active.url);active.thumb=null;active.url=null;
 }
 active=it;selected=-1;overlay=true;zoom=1;dx=dy=0;
 text('coords','X —　 Y —');text('scale','—');
 if(it&&!it.thumb){
  const img=new Image();
  it.url=URL.createObjectURL(it.file);it.thumb=img;
  img.onload=()=>{if(it===active&&it.thumb===img)render()};
  img.onerror=()=>{
   if(!it.running&&!it.result&&!it.error)it.error='无法解码，请检查或替换图片';
   if(it===active)render();summary()
  };
  img.src=it.url;
 }
 page=it?Math.floor(items.indexOf(it)/pageSize):0;
 if(!it||!visible.some(row=>row.it===it))queue();else summary();
 render();
}
function draw(){
 const w=cv.clientWidth,h=cv.clientHeight,dpr=window.devicePixelRatio||1;
 cv.width=w*dpr;cv.height=h*dpr;ctx.scale(dpr,dpr);
 const im=active?.thumb;
 view=null;
 if($('scope'))$('scope').hidden=true;
 if(!im?.naturalWidth||!im.complete||!w||!h)return;
 const fit=Math.min((w-34)/im.naturalWidth,(h-36)/im.naturalHeight);
 const s=fit*zoom,W=im.naturalWidth*s,H=im.naturalHeight*s;
 dx=Math.max(-W/2,Math.min(W/2,dx));dy=Math.max(-H/2,Math.min(H/2,dy));
 const x=(w-W)/2+dx,y=(h-H)/2+dy;
 view={x,y,s,W,H};text('scale',Math.round(s*100)+'%');
 ctx.drawImage(im,x,y,W,H);
 if(overlay) paint(ctx,active.result,x,y,s,1,selected);
}
function paint(c,r,x,y,s,k,pick){
 if(!r)return;
 c.save();c.scale(k,k);
 r.boxes.forEach((b,i)=>{
  const l=(x+s*b.x1)/k,t=(y+s*b.y1)/k,w=s*(b.x2-b.x1)/k,h=s*(b.y2-b.y1)/k;
  c.strokeStyle=c.fillStyle=i===pick?'#64ffe1':'#ffb24c';
  c.lineWidth=2;c.shadowColor='#0008';c.shadowBlur=4;
  c.strokeRect(l,t,w,h);
  const ty=t>21?t-19:t;
  c.fillRect(l-1,ty,25,19);c.shadowBlur=0;
  c.fillStyle='#151a1c';c.font='bold 13px Consolas';c.fillText(pad(i),l+4,ty+14);
 });
 c.restore();
}
function focusBox(i){
 selected=i;overlay=true;
 const b=active.result.boxes[i],im=active.thumb;
 const fit=Math.min((cv.clientWidth-34)/im.naturalWidth,(cv.clientHeight-36)/im.naturalHeight);
 zoom=Math.max(1,Math.min(16,Math.min(cv.clientHeight,cv.clientWidth)/4/Math.max(b.x2-b.x1,b.y2-b.y1)/fit));
 dx=(im.naturalWidth-b.x1-b.x2)*fit*zoom/2;
 dy=(im.naturalHeight-b.y1-b.y2)*fit*zoom/2;
 render();$('details').querySelector('.active')?.scrollIntoView({block:'nearest'});
}
function render(){
 const it=active,im=it?.thumb,r=im?.complete&&im.naturalWidth?it?.result:null;
 $('empty').hidden=!!it;
 document.body.classList.toggle('blank',!it);
 $('exportResults').disabled=!items.length||locked;
 for(const id of ['original','marked','reset','sort'])$(id).disabled=!r;
 if($('lens'))$('lens').disabled=!it;
 text('filename',it?.name||'图像预览');text('source',it?('本地'):'');
 text('size',im?.naturalWidth?im.naturalWidth+' × '+im.naturalHeight+' px':'—');
 text('verdict',it?status(it):'等待检测');
 $('verdict').classList.toggle('warn',!!r?.boxes.length||!!it?.error);
 text('num',r?r.boxes.length:'—');
 text('max',r?.boxes.length?pct(Math.max(...r.boxes.map(b=>b.score))):'—');
 text('timeLabel',r?.batch_size>1?'批均耗时':'推理耗时');
 text('ms',r?r.elapsed_ms.toFixed(1):'—');
 if(r?.boxes.length)$('max').insertAdjacentHTML('beforeend','<small>%</small>');
 if(r)$('ms').insertAdjacentHTML('beforeend','<small>ms</small>');
 $('original').classList.toggle('on',!overlay);$('marked').classList.toggle('on',overlay);
 $('stage').classList.toggle('busy',!!it&&it.running);
 $('run').disabled=locked||!im?.naturalWidth;
 $('run').lastChild.nodeValue=locked?'正在检测…':r?'重新检测':'开始检测';
 $('save').disabled=!r;$('batch').disabled=!items.length||locked&&!batching;
 for(const id of ['threshold','clear','upload','replace'])$(id).disabled=locked;
 document.querySelectorAll('[data-t]').forEach(b=>b.disabled=locked);
 const list=$('details');list.replaceChildren();
 list.classList.toggle('placeholder',!r?.boxes.length);
 if(!r?.boxes.length){
  list.textContent=it?.error||(!it?'等待导入图像':it.running?'正在分析电路板…':r?'当前阈值未检出，请人工复核':'点击开始检测以定位疑似缺陷');
  if(!it){
   list.innerHTML='<div class="target" aria-hidden="true"></div><b>暂无检测结果</b><small>导入图像并开始检测后<br>可在这里查看缺陷局部与置信度</small>';
  }
 }else{
  const order=r.boxes.map((_,i)=>i);
  if(descending)order.sort((a,b)=>r.boxes[b].score-r.boxes[a].score);
  for(const i of order){
   const b=r.boxes[i], row=button(list,'',()=>focusBox(i));
   row.className='row'+(selected===i?' active':'');
   const tile=document.createElement('canvas');tile.width=tile.height=120;
   const size=Math.max(b.x2-b.x1,b.y2-b.y1)*2.45;
   tile.getContext('2d').drawImage(im,(b.x1+b.x2-size)/2,(b.y1+b.y2-size)/2,size,size,0,0,120,120);
   const info=document.createElement('div');
   info.innerHTML='<span>'+pct(b.score)+'%</span><small>'+pad(i)+'</small><b></b><progress max="1" value="'+b.score+'"></progress>';
   info.querySelector('b').textContent=b.zh;
   row.append(tile,info);
  }
 }
 text('note',r?'本图检测阈值 '+r.conf_used.toFixed(2)+' · 结果仅供人工复核':'仅辅助人工复核，未检出不代表合格');
 draw();
}
function fit(){zoom=1;dx=dy=0;selected=-1;render()}
function magnify(f,x=cv.clientWidth/2,y=cv.clientHeight/2){
 const next=Math.max(1,Math.min(20,zoom*f)), ratio=next/zoom;
 dx=dx*ratio+(x-cv.clientWidth/2)*(1-ratio);
 dy=dy*ratio+(y-cv.clientHeight/2)*(1-ratio);
 zoom=next;if(zoom===1)dx=dy=0;draw();
}
cv.onwheel=e=>{e.preventDefault();magnify(Math.exp(-e.deltaY*.0015),e.offsetX,e.offsetY)};
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,dx,dy]};
cv.onpointermove=e=>{
 if(!view)return;
 if(drag){dx=drag[2]+e.clientX-drag[0];dy=drag[3]+e.clientY-drag[1];draw()}
 const x=(e.offsetX-view.x)/view.s,y=(e.offsetY-view.y)/view.s;
 text('coords',x>=0&&y>=0&&x<active.thumb.naturalWidth&&y<active.thumb.naturalHeight?'X '+Math.floor(x)+'　 Y '+Math.floor(y):'X —　 Y —');
};
cv.onpointerup=e=>{
 if(drag&&overlay&&view&&Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<4){
  const x=(e.offsetX-view.x)/view.s,y=(e.offsetY-view.y)/view.s;
  const i=active.result?.boxes.findIndex(b=>x>=b.x1&&x<=Math.max(b.x2,b.x1+25/view.s)&&y>=b.y1-19/view.s&&y<=b.y2);
  if(i>=0)focusBox(i);
 }
 drag=null;
};
cv.onpointercancel=()=>drag=null;
$('minus').onclick=()=>magnify(.75);$('plus').onclick=()=>magnify(1.333);
$('fit').onclick=$('reset').onclick=cv.ondblclick=fit;
$('original').onclick=()=>{overlay=false;render()};
$('marked').onclick=()=>{overlay=true;render()};
$('sort').onclick=()=>{descending=!descending;text('sort',descending?'置信度 ↓':'编号 ↑');render()};
$('expand').onclick=()=>document.body.classList.toggle('focus');
new ResizeObserver(draw).observe(cv);
document.onkeydown=e=>{
 if($('records').open)return;
 if(e.key==='Escape')document.body.classList.remove('focus');
 if(e.key==='f'&&!e.ctrlKey)$('expand').click();
};
let batching=false;
function changeThreshold(){
 text('value',($('threshold').value/100).toFixed(2));
 document.querySelectorAll('[data-t]').forEach(b=>b.classList.toggle('on',b.dataset.t===$('threshold').value));
}
$('threshold').oninput=changeThreshold;
for(const b of document.querySelectorAll('[data-t]'))b.onclick=()=>{$('threshold').value=b.dataset.t;changeThreshold()};
function clear(){
 job=null;items=[];activate(null);
}
$('clear').onclick=()=>{if(confirm('清空队列与本次结果？原始图片不会删除。'))clear()};
function importFiles(files){
 if(locked)return toast('请等待当前检测结束');
 const before=items.length;
 const fingerprint=f=>[f.webkitRelativePath||f.name,f.size,f.lastModified].join('|');
 const known=new Set(items.map(it=>fingerprint(it.file)));
 for(const file of files){
  if(!/\.(jpe?g|png|bmp)$/i.test(file.name)||known.has(fingerprint(file)))continue;
  known.add(fingerprint(file));
  items.push({file,name:file.webkitRelativePath||file.name,error:file.size>16*1024*1024?'图片超过 16 MiB':null});
 }
 const added=items.length-before;
 if(added){job=null;activate(items[before])}
 toast('新增 '+added+' 张 · 过滤 '+(files.length-added)+' 个非图片或重复文件');
}
$('pick').onclick=$('upload').onclick=()=>$('files').click();
$('folder').onclick=()=>$('directory').click();
for(const id of ['files','directory'])$(id).onchange=e=>{importFiles(e.target.files);e.target.value=''};
document.ondragover=e=>{e.preventDefault();document.body.classList.add('drag')};
document.ondragleave=()=>document.body.classList.remove('drag');
document.ondrop=e=>{e.preventDefault();document.body.classList.remove('drag');importFiles(e.dataTransfer.files)};
function frame(file){
 const header=new ArrayBuffer(4);
 new DataView(header).setUint32(0,file.size);
 return [header,file];
}
async function send(group,conf){
 const one=group.length===1;
 const body=one?group[0].file:new Blob(group.flatMap(it=>frame(it.file)));
 const api=one?'detect_raw':'detect_batch';
 const controller=new AbortController();
 const timeout=setTimeout(()=>controller.abort(),90000);
 try{
  const response=await fetch('/api/'+api+'?conf='+conf,{method:'POST',body,signal:controller.signal});
  const data=await response.json();
  if(!response.ok)throw Error(data.error);
  if(one)return [data];
  if(!Array.isArray(data)||data.length!==group.length)throw Error('批次响应不完整');
  return data;
 }finally{clearTimeout(timeout)}
}
async function run(all=false,retry=false){
 if(locked||!active)return;
 const conf=Number($('value').textContent);
 const remaining=items.filter(it=>!it.error&&(!it.result||it.result.conf_used!==conf));
 const todo=retry?items.filter(it=>it.error):!all?[active]:remaining.length?remaining:items.filter(it=>!it.error);
 if(!todo.length)return toast('请重试失败项或替换图片');
 locked=true;batching=all;stop=false;
 job={done:0,total:todo.length,state:'准备中'};
 let cursor=0;
 const start=performance.now();
 if(all)text('batch','停止检测');
 render();
 async function consume(){
  while(!stop&&cursor<todo.length){
   const part=todo.slice(cursor,cursor+4);cursor+=part.length;
   const group=part.filter(it=>it.file.size>0&&it.file.size<=16*1024*1024);
   for(const it of part){
    it.result=null;it.running=group.includes(it);
    it.error=it.running?null:'文件为空或超过 16 MiB';
   }
   summary();
   if(part.includes(active)){selected=-1;render()}
   try{
    const rows=group.length?await send(group,conf):[];
    group.forEach((it,i)=>{
     const r=rows[i];
     if(r.error)it.error=r.error;else it.result=r;
    });
   }catch(e){for(const it of group)it.error='检测失败 · '+e.message}
   for(const it of part)it.running=false;
   job.done+=part.length;summary();
   if(part.includes(active))render();
  }
 }
 try{
  await Promise.all([consume(),consume()]);
 }finally{
  locked=batching=false;
  job.state=(stop&&job.done<job.total?'已停止':'已完成')+' · '+((performance.now()-start)/1000).toFixed(1)+' s';
  $('batch').innerHTML=batchLabel;
  summary();render();
  if(all)toast(job.state+' · '+job.done+'/'+job.total);
 }
}
const batchLabel=$('batch').innerHTML;
$('batch').onclick=()=>{if(batching){stop=true;text('batch','正在停止…')}else run(true)};
$('run').onclick=()=>run();
$('retry').onclick=()=>run(true,true);
function download(blob,name){
 if(!blob)return toast('导出失败');
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
$('save').onclick=()=>{
 const it=active,c=document.createElement('canvas');
 c.width=it.result.width;c.height=it.result.height;
 const g=c.getContext('2d');g.drawImage(it.thumb,0,0);
 paint(g,it.result,0,0,1,Math.max(1,c.width/1100),-1);
 c.toBlob(blob=>{
  download(blob,it.name+'.marked.png');
  toast('已生成原尺寸标注图 · 若未下载请检查浏览器下载权限');
 });
};
$('exportResults').onclick=()=>{
 if(!items.length)return toast('当前队列为空');
 const records=items.map(it=>({file:it.name,source:'本地',status:status(it),error:it.error,detection:it.result}));
 download(new Blob([JSON.stringify({exportedAt:new Date(),records},null,2)],{type:'application/json'}),'TraceVision-'+Date.now()+'.json');
};
$('history').onclick=()=>{
 const rows=$('rows');
 let idx=0;
 function listPage(){
 rows.textContent=items.length?'':'当前队列为空';
 if(idx)button(rows,'上一页',()=>{idx-=50;listPage()});
 items.slice(idx,idx+50).forEach(it=>button(rows,it.name+'　'+status(it)+(it.result?'　'+it.result.boxes.length+' 处 · 阈值 '+it.result.conf_used:''),()=>{$('records').close();activate(it)}));
 if(items.length>idx+50)button(rows,'下一页',()=>{idx+=50;listPage()});
 rows.scrollTop=0;
 }
 listPage();$('records').showModal();
};
$('close').onclick=()=>$('records').close();
$('desk').onclick=fit;
summary();render();
fetch('/api/model').then(r=>r.json()).then(m=>{
 text('model',(m.run==='p2ema_board'?'YOLO11n · P2 + EMA':m.run||m.name)+'　/　'+m.imgsz+' px');
 $('model').className='ready';
}).catch(()=>{text('model','服务连接异常');toast('请检查本机检测服务')});

const lens=document.createElement('button');
lens.disabled=!active;lens.id='lens';lens.title='局部放大镜 · L';
lens.innerHTML='<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="10" cy="10" r="7"/><path d="M15 15l6 6M7 10h6M10 7v6"/></svg>';
$('save').before(lens);
const scope=document.createElement('div');
scope.id='scope';scope.hidden=true;
scope.innerHTML='<canvas width="292" height="292"></canvas><span></span>';
$('stage').append(scope);
lens.onclick=()=>{lens.classList.toggle('on');scope.hidden=true};
document.addEventListener('keydown',e=>{if(e.key==='l'&&!e.ctrlKey&&!$('records').open)lens.click()});
cv.addEventListener('pointerleave',()=>scope.hidden=true);
cv.addEventListener('pointermove',e=>{
 scope.hidden=true;
 if(!view||drag||!lens.classList.contains('on'))return;
 const x=(e.offsetX-view.x)/view.s,y=(e.offsetY-view.y)/view.s;
 const im=active.thumb;
 if(x<0||y<0||x>=im.naturalWidth||y>=im.naturalHeight)return;
 const g=scope.firstChild.getContext('2d');
 const side=Math.min(146,146/(view.s*3));
 g.clearRect(0,0,292,292);
 g.drawImage(im,x-side/2,y-side/2,side,side,0,0,292,292);
 g.strokeStyle='#75ffde';g.lineWidth=2;
 g.beginPath();g.moveTo(132,146);g.lineTo(160,146);g.moveTo(146,132);g.lineTo(146,160);g.stroke();
 scope.lastChild.textContent='X '+Math.floor(x)+'   Y '+Math.floor(y);
 scope.style.left=(e.offsetX>cv.clientWidth/2?14:cv.clientWidth-165)+'px';
 scope.style.top='14px';scope.hidden=false;
});

$('empty').onclick=e=>{if(!e.target.closest('button'))$('files').click()};
$('replace').onclick=()=>$('replacement').click();
$('replacement').onchange=async e=>{
 const file=e.target.files[0],old=active;
 e.target.value='';
 if(!file||!old||locked)return;
 if(!/\.(jpe?g|png|bmp)$/i.test(file.name)||file.size>16*1024*1024)return toast('请选择 16 MiB 以内的 JPG、PNG 或 BMP');
 const url=URL.createObjectURL(file),thumb=new Image();
 thumb.src=url;
 try{
  await thumb.decode();
  const idx=items.indexOf(old);
  if(idx<0||locked||old!==active)return URL.revokeObjectURL(url);
  job=null;
  items[idx]={file,url,name:file.name,thumb};
  activate(items[idx]);
 }catch{URL.revokeObjectURL(url);toast('图片无法解码，已保留原图')}
};
