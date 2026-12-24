(() => {
  'use strict';
  const root=document.getElementById('spatial-demo');
  if (!root) return;
  const el=name=>document.getElementById('sp-'+name);
  const tasks=[...root.querySelectorAll('[data-case]')];
  const layers=['rgb','box','cameras','path'].map(el);
  const canvases=[...root.querySelectorAll('canvas')];
  const loadNote=root.querySelector('.sp-loading');
  const controls=[...root.querySelectorAll('.sp-time button,.sp-meter input,.sp-time select')];
  const markers={
    '07-stack':['Pick red','Move green','Align','Add orange','Reset'],
    '05-tower':['Base post','Grip board','Upper post','Top board','Cap'],
    '06-handoff':['First slot','Right arm','Exchange','Left arm','Final slot'],
    '08-clutter':['Tile 9','Tile 5','Tile 3','Tile 2','Reset']
  };
  const cache=window.WallSpatialData=Object.create(null);
  const pending=new Map();
  const base='assets/spatial/';
  const angles=['A','B','C'];
  const pad=i=>String(i).padStart(2,'0');
  const mm=a=>a.map(x=>Math.round(x*1000)).join('  ');
  const percent=g=>Math.round(g*100)+'%';
  const f1=x=>x.toFixed(1);
  let data,track,source,current=0,loadId=0,started=false;
  const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)');
  let inView=false,wantsPlay=false;
  let upcoming=null;
  function nextTask(id){
    const index=tasks.findIndex(b=>b.dataset.case===id);
    return tasks[(index+1)%tasks.length].dataset.case;
  }
  function makeTrack(id){
    const v=document.createElement('video');
    v.muted=true;v.playsInline=true;v.preload='auto';
    v.src=base+id+'.views.mp4';
    return v;
  }
  function releaseTrack(v){
    v.pause();v.removeAttribute('src');v.load();
  }
  function busy(value) {
    controls.forEach(b=>b.disabled=value);
    loadNote.hidden=!value;
    root.setAttribute('aria-busy',value);
  }
  function getData(id) {
    if (cache[id]) return Promise.resolve(cache[id]);
    if (pending.has(id)) return pending.get(id);
    const job=new Promise((resolve,reject)=>{
      const s=document.createElement('script');
      s.src=base+id+'.js';
      s.onload=()=>cache[id]?resolve(cache[id]):reject(new Error('Missing frame data'));
      s.onerror=()=>reject(new Error('Unavailable frame data'));
      document.head.append(s);
    }).finally(()=>pending.delete(id));
    pending.set(id,job);
    return job;
  }
  function line(ctx,xy,color,width) {
    if (!xy) return;
    ctx.beginPath();ctx.moveTo(xy[0],xy[1]);
    for(let i=2;i<xy.length;i+=2) ctx.lineTo(xy[i],xy[i+1]);
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
  }
  function drawPath(ctx,arm,path) {
    const c=arm==='L'?'#79ddf2':'#ffcc6e';
    const dark='#122722';
    for(const l of path.lines) line(ctx,l,dark,5.6);
    for(const l of path.lines) line(ctx,l,c,3.2);
    // Skip short or invalid segments. Mark the direction of the last clear motion.
    for(const l of path.lines.slice().reverse()){
      if (!l) continue;
      const [u,v,x,y]=l,d=Math.hypot(x-u,y-v);
      if(d<19) continue;
      const dx=(x-u)/d,dy=(y-v)/d,mx=(x+u)/2,my=(y+v)/2;
      const a=[mx-4*dx+4*dy,my-4*dy-4*dx,mx+2*dx,my+2*dy,mx-4*dx-4*dy,my-4*dy+4*dx];
      line(ctx,a,dark,4);line(ctx,a,c,2);break;
    }
    for(let i=path.uv_px.length-1;i>=0;i--){
      const q=path.uv_px[i];if(!q)continue;
      const [x,y]=q,r=i===0?5.3:(i===1?4.2:3.4);
      ctx.save();ctx.translate(x,y);ctx.beginPath();
      if(arm==='L') ctx.arc(0,0,r,0,Math.PI*2);
      else {ctx.rotate(Math.PI/4);ctx.rect(-r*.82,-r*.82,1.64*r,1.64*r);}
      ctx.fillStyle=i?c:dark;ctx.fill();ctx.strokeStyle=i?dark:c;ctx.lineWidth=i?1.25:2.3;ctx.stroke();
      ctx.restore();
    }
  }
  function crosshair(ctx,k) {
    const x=k[0][2], y=k[1][2];
    for(const [c,w] of [['#23302d',3],['#fff',1.4]]){
      line(ctx,[x-10,y,x+10,y],c,w);line(ctx,[x,y-10,x,y+10],c,w);
      ctx.beginPath();ctx.arc(x,y,6,0,2*Math.PI);ctx.stroke();
    }
  }
  function label(ctx,b,f) {
    if(!b||!f.label)return;
    const [x,y,w,h,a,b0,u,v]=f.label;
    const title=data.names[b.id];
    line(ctx,[a,b0,u,v],'#283b30',2.5);
    line(ctx,[a,b0,u,v],'#91f5ae',1.2);
    ctx.fillStyle='#232b26';ctx.fillRect(x,y,w,h);
    ctx.save();
    ctx.font='bold 15px Arial, sans-serif';ctx.textAlign='center';
    ctx.fillStyle='#b6fac9';ctx.fillText(title,x+w/2,y+18,w-10);
    ctx.restore();
  }
  let preferredOffset=1;
  function waypoint(f){
    const requested=el('side').value;
    const side=requested==='auto'?(data.steps[f.step].arm==='right'?'R':'L'):requested;
    const arm=f.motion[side];
    const hi=Math.min(preferredOffset,arm.xyz_m.filter(Boolean).length-1);
    const xyz=arm.xyz_m[hi],point=arm.uv_px[hi];
    const ms=data.offsets[hi];
    return {side,hi,xyz,point,ms};
  }
  function paintPoint(ctx,f){
    const {point,ms,side}=waypoint(f);
    if(!point)return;
    const [x,y]=point;
    ctx.save();ctx.translate(x,y);
    for(const [col,pen] of [['#122822',4.5],['white',2.5]]){
      ctx.beginPath();ctx.arc(0,0,10,0,Math.PI*2);
      ctx.lineWidth=pen;ctx.strokeStyle=col;ctx.stroke();
    }
    const label=side+'  '+(ms?'+'+ms+' ms':'Now');
    ctx.font='bold 13px Arial, sans-serif';
    const w=ctx.measureText(label).width+14;
    const left=Math.min(635-w-x,Math.max(5-x,-w/2)),top=y<68?17:-40;
    ctx.fillStyle='#152721';ctx.fillRect(left,top,w,22);
    ctx.fillStyle='white';ctx.fillText(label,left+7,top+16);
    ctx.restore();
  }
  function refreshPoint(f){
    const {xyz,point,hi,side}=waypoint(f);
    Array.from(el('offsets').children).forEach((b,i)=>{
      b.disabled=!f.motion[side].xyz_m[i];b.setAttribute('aria-pressed',String(i===hi));
    });
    const image=point?'('+point.map(Math.round).join(', ')+') px':'outside the head view';
    el('pixel').textContent=(side==='L'?'Left':'Right')+' in A   ('+xyz.map(v=>Math.round(v*1000)).join(', ')+') mm   →   '+image;
  }
  [0,200,400,600,800].forEach((ms,i)=>{
    const b=document.createElement('button');b.type='button';
    b.textContent=ms?'+'+ms+' ms':'Now';
    b.addEventListener('click',()=>{pauseForInspection();preferredOffset=i;paintFrame(current);});
    el('offsets').append(b);
  });
  el('side').addEventListener('change',()=>paintFrame(current));
  function paint(f,image=source) {
    if (!image) return;
    canvases.forEach((canvas,i)=>{
      const ctx=canvas.getContext('2d',{alpha:false});
      ctx.setTransform(canvas.width/640,0,0,canvas.height/480,0,0);
      ctx.lineCap='round';ctx.lineJoin='round';
      ctx.fillStyle='#15221f';ctx.fillRect(0,0,640,480);
      if(el('rgb').checked){
        const crop=i?[640,(i-1)*240,320,240]:[0,0,640,480];
        ctx.drawImage(image,...crop,0,0,640,480);
      }
      if(!f)return; // The preview can arrive before the frame annotations.
      if(el('cameras').checked)crosshair(ctx,f.rig['K_'+angles[i]]);
      if(el('box').checked){
        const target=f.boxes.find(b=>b.role==='target');
        const ordered=i?[f.wrists[i-1]]:[...f.boxes.filter(b=>b!==target),target];
        for(const b of ordered){
          if(!b)continue;
          const active=i||b===target;
          const pen=active?(i?3:2.1):1.1;
          const color=active?'#91f5ae':(b.role==='support'?'#ccffdc':'#d9fce29c');
          for(const seg of b.lines){
            line(ctx,seg,'#0c1c1699',pen+1.6);line(ctx,seg,color,pen);
          }
        }
        if(!i)label(ctx,target,f);
      }
      if(!i&&el('path').checked){
        drawPath(ctx,'L',f.motion.L);drawPath(ctx,'R',f.motion.R);
        if(el('cameras').checked)paintPoint(ctx,f);
      }
    });
  }
  function showRig(rig){
    const parts=['<path d="M20 18H220 M20 54H220 M20 90H220 M20 126H220 M40 10V146 M80 10V146 M120 10V146 M160 10V146 M200 10V146" fill="none" stroke="#dddfd7"/>'];
    const pos=([x,,z])=>[120+186*x,18+184*z];
    const rows=[];
    for(const cam of angles){
      const k=rig['K_'+cam],T=rig['T_A_from_'+cam]||[[1,0,0,0],[0,1,0,0],[0,0,1,0]];
      const center=T.slice(0,3).map(row=>row[3]),[x,y]=pos(center);
      const color={A:'#1f332a',B:'#38647d',C:'#a15628'}[cam];
      const ends=[0,640].map(u=>pos(T.slice(0,3).map(r=>r[3]+.14*(r[0]*(u-k[0][2])/k[0][0]+r[2]))));
      parts.push('<polygon points="'+[[x,y],...ends].map(q=>q.join(',')).join(' ')+'" fill="'+color+'" fill-opacity=".12" stroke="'+color+'" stroke-width="1.5"/>');
      parts.push('<circle cx="'+x+'" cy="'+y+'" r="3.8" fill="'+color+'"/><text x="'+(x+(cam==='B'?-15:6))+'" y="'+(y-3)+'" font-size="12" font-weight="600" fill="'+color+'">'+cam+'</text>');
      rows.push('K'+cam+'   '+[k[0][0],k[1][1],k[0][2],k[1][2]].map(f1).join('  '));
    }
    parts.push('<text x="120" text-anchor="middle" y="164" font-family="monospace" font-size="10" fill="#42594c">TOP VIEW   X →   Z ↓</text>');
    el('rig').querySelector('svg').innerHTML=parts.join('');
    el('matrix').textContent='fx, fy, cx, cy  (px)\n'+rows.join('\n')+'\n'+['B','C'].map(cam=>cam+' → A   t = ['+mm(rig['T_A_from_'+cam].slice(0,3).map(r=>r[3]))+'] mm').join('\n');
  }
  function paintProgress(f,s){
    const local=f.subtask_progress_pct,span=s.end-s.start,offset=current-s.start;
    el('sub-scrub').max=span;
    el('sub-scrub').value=offset;
    el('sub-scrub').setAttribute('aria-valuetext',local+'% of subtask '+(f.step+1)+' of '+data.steps.length+', '+s.prompt);
    el('sub-progress').textContent=local+'%';
    el('sub-fill').style.setProperty('--pos',offset*100/span+'%');
    const completed=f.step+Number(current===s.end);
    el('count').textContent=completed+' of '+data.steps.length+' complete';
  }
  function nextText(s,end){
    if(s===data.steps.at(-1))return end?s.next:'Final subtask';
    return 'Next  ·  '+s.next;
  }
  // Reserve enough room for every subtask at the current width. Controls stay put during playback.
  const brief=root.querySelector('.sp-brief');
  let lastWidth=0;
  function measureBrief(force=false){
    if(!data||!brief.clientWidth||(!force&&brief.clientWidth===lastWidth))return;
    lastWidth=brief.clientWidth;
    const probe=document.createElement('div');
    probe.style.width=lastWidth+'px';probe.className='sp-measure';probe.setAttribute('aria-hidden','true');
    for(const s of data.steps){
      const entry=brief.cloneNode(true);
      entry.style.minHeight='0';
      entry.querySelectorAll('[id]').forEach(n=>n.removeAttribute('id'));
      entry.querySelector('.sp-subgoal').textContent=s.prompt;
      entry.querySelector('.sp-constraint').textContent=s.constraint;
      entry.querySelector('.sp-next').textContent=nextText(s,true);
      probe.append(entry);
    }
    brief.after(probe);
    const height=Math.ceil(Math.max(...Array.from(probe.children,e=>e.getBoundingClientRect().height)));
    probe.remove();
    brief.style.minHeight=height+'px';
  }
  new ResizeObserver(()=>measureBrief()).observe(brief);
  document.fonts.ready.then(()=>measureBrief(true));
  function paintFrame(t){
    if(!data||!source)return;
    current=Math.min(data.frames.length-1,Math.max(0,t));
    const f=data.frames[current],s=data.steps[f.step];
    const target=f.boxes.find(b=>b.id===s.target);
    paint(f);
    root.dataset.frame=String(current);
    root.dataset.case=data.id;
    el('scrub').value=current;
    el('segments').style.setProperty('--pos',current*100/(data.frames.length-1)+'%');
    el('progress').textContent=f.progress_pct+'%';
    paintProgress(f,s);
    const elapsed=(current===data.frames.length-1?current+1:current)/data.fps;
    el('clock').textContent=f1(elapsed)+' / '+f1(data.frames.length/data.fps)+' s';
    el('scrub').setAttribute('aria-valuetext',f.progress_pct+'% progress, '+f1(elapsed)+' seconds, subtask '+(f.step+1)+' of '+data.steps.length+', '+s.prompt);
    el('stage').textContent=pad(f.step+1)+' / '+pad(data.steps.length);
    el('action').dataset.arm=s.arm;
    el('action').textContent=(s.arm==='both'?'Both arms':s.arm==='right'?'Right arm':'Left arm')+' · '+s.verb;
    el('subgoal').textContent=s.prompt;
    el('constraint').textContent=s.constraint;
    el('next').textContent=nextText(s,current===data.frames.length-1);
    el('target').textContent=target?data.names[target.id]:'No active object';
    el('target').title=target?target.id:'';
    el('xyz').textContent=target?mm(target.center_m):'—';
    el('size').textContent=target?mm(target.size_m):'—';
    el('grippers').textContent='L '+percent(f.motion.L.open[0])+'   R '+percent(f.motion.R.open[0]);
    el('rig').hidden=!el('cameras').checked;
    root.querySelector('.sp-legend').hidden=!el('path').checked;
    el('waypoint').hidden=el('rig').hidden||!el('path').checked;
    if(!el('waypoint').hidden) refreshPoint(f);
    if(!el('rig').hidden) showRig(f.rig);
    for(const b of el('stops').children){
      b.setAttribute('aria-current',String(Number(b.dataset.tick)===current));
    }
    el('back').disabled=current===0;
    el('forward').disabled=current===data.frames.length-1;
  }
  function playIcon(){
    const active=track&&!track.paused&&!track.ended;
    el('play').setAttribute('aria-label',active?'Pause':'Play');
    el('play').querySelector('path').setAttribute('d',active?'M5 4h5v16H5zm9 0h5v16h-5z':'M6 4v16l14-8z');
  }
  // Scrolling away suspends playback. A deliberate pause or seek stays paused.
  function pauseForInspection(){
    wantsPlay=false;
    track?.pause();
  }
  function syncPlayback(){
    if(!track||!data)return;
    if(!inView||document.hidden||!wantsPlay){track.pause();return;}
    if(track.ended){
      if(!reducedMotion.matches)select(nextTask(data.id));
      else wantsPlay=false;
      return;
    }
    if(!track.paused)return;
    const v=track;
    v.play().catch(error=>{
      if(v!==track||error.name==='AbortError')return;
      wantsPlay=false;
      playIcon();
    });
  }
  function seek(t,resume=false){
    if(!data||!track||!Number.isFinite(track.duration))return;
    wantsPlay=resume;
    track.pause();
    t=Math.max(0,Math.min(t,data.frames.length-1));
    // Seek inside each half-open 100 ms presentation interval.
    track.currentTime=(t+.03)/data.fps;
  }
  async function select(id,requestedFrame) {
    const token=++loadId;
    const task=tasks.find(b=>b.dataset.case===id);
    started=true;
    if(track)releaseTrack(track);
    if(upcoming&&(upcoming.id!==id||upcoming.video.error)){
      releaseTrack(upcoming.video);
      upcoming=null;
    }
    const poster=new Image();
    const focusPreview=requestedFrame===undefined?reducedMotion.matches:requestedFrame>0;
    poster.onload=()=>{
      if(token===loadId&&!source)paint(null,poster);
    };
    // The original JPGs show an inspection frame in the middle of each task.
    if(focusPreview||!upcoming||upcoming.video.readyState<2){
      poster.src=focusPreview?base+id+'.jpg':task.dataset.preview;
    }
    const v=track=upcoming?.video||makeTrack(id);
    upcoming=null;
    data=null;source=null;
    el('side').value='auto';
    if(task.getAttribute('aria-pressed')!=='true')el('goal').textContent=cache[id]?.goal||task.textContent;
    tasks.forEach(b=>b.setAttribute('aria-pressed',String(b===task)));
    el('progress').textContent='—';
    el('sub-progress').textContent='—';
    el('count').textContent='—';
    busy(true);loadNote.textContent='Preparing replay…';
    v.defaultPlaybackRate=v.playbackRate=Number(el('rate').value);
    playIcon();
    function failed(){
      if(token!==loadId)return;
      loadNote.textContent='This view could not load. Choose another task or reload the page.';
      loadNote.hidden=false;
      root.setAttribute('aria-busy','false');
    }
    const ready=v.readyState>=1?Promise.resolve():new Promise((resolve,reject)=>{
      v.addEventListener('loadedmetadata',resolve,{once:true});
      v.addEventListener('error',reject,{once:true});
      v.addEventListener('emptied',()=>{if(token!==loadId)resolve();},{once:true});
    });
    try {
      const annotations=getData(id).then(next=>{
        if(token===loadId)el('goal').textContent=next.goal;
        return next;
      });
      const [next]=await Promise.all([annotations,ready]);
      if(token!==loadId)return;
      data=next;
      measureBrief(true);
      el('scrub').max=data.frames.length-1;
      el('segments').replaceChildren(...data.steps.slice(1).map(s=>{
        const gap=document.createElement('i');
        gap.style.left=(s.start*100/(data.frames.length-1))+'%';
        return gap;
      }));
      const stops=[0,...data.stops,data.frames.length-1];
      const captions=['Start 0%',...markers[id],'End 100%'];
      el('stops').replaceChildren(...stops.map((t,i)=>{
        const b=document.createElement('button');
        b.type='button';b.dataset.tick=t;
        const name=document.createElement('span'),time=document.createElement('small');
        name.textContent=captions[i];
        time.textContent=f1((t===data.frames.length-1?t+1:t)/data.fps)+' s';
        b.append(name,time);
        b.title=time.textContent+' · Overall '+data.frames[t].progress_pct+'% · Subtask '+data.frames[t].subtask_progress_pct+'% · '+data.steps[data.frames[t].step].prompt;
        b.addEventListener('click',()=>seek(t));return b;
      }));
      const pinned=Number.isInteger(requestedFrame)&&requestedFrame>=0&&requestedFrame<data.frames.length;
      const autoplay=!pinned&&!reducedMotion.matches;
      const initial=pinned?requestedFrame:(autoplay?0:data.focus);
      v.addEventListener('error',failed,{once:true});
      v.addEventListener('play',playIcon);
      v.addEventListener('pause',playIcon);
      const display=t=>{
        if(token!==loadId||v.seeking||v.readyState<2)return;
        source=v;paintFrame(t);
      };
      v.addEventListener('seeked',()=>{
        if(token!==loadId)return;
        busy(false);display(Math.floor(v.currentTime*data.fps+1e-5));
        syncPlayback();
      });
      if(v.requestVideoFrameCallback){
        const onFrame=(_,meta)=>{
          if(token!==loadId)return;
          if(!v.paused)display(Math.round(meta.mediaTime*10));
          v.requestVideoFrameCallback(onFrame);
        };
        v.requestVideoFrameCallback(onFrame);
      }else{
        const tick=()=>{
          if(token!==loadId||v.paused)return;
          const t=Math.floor(v.currentTime*10+1e-5);
          if(t!==current)display(t);
          requestAnimationFrame(tick);
        };
        v.addEventListener('play',tick);
      }
      // Buffer only the next task, giving the visible replay a head start.
      const nextId=nextTask(id);
      const canPrepare=()=>token===loadId&&!upcoming&&!v.paused&&!v.seeking&&wantsPlay&&
        inView&&!document.hidden&&!reducedMotion.matches&&!navigator.connection?.saveData;
      v.addEventListener('playing',()=>{
        if(canPrepare())getData(nextId).catch(()=>{}); // Retry on selection if the preload fails.
      });
      v.addEventListener('timeupdate',()=>{
        if(!canPrepare())return;
        const ahead=v.buffered.length?v.buffered.end(0)-v.currentTime:0;
        if((v.currentTime>=1&&ahead>=3*v.playbackRate)||v.duration-v.currentTime<=4*v.playbackRate){
          upcoming={id:nextId,video:makeTrack(nextId)};
        }
      });
      v.addEventListener('ended',()=>{
        if(token!==loadId||!v.ended)return;
        playIcon();display(data.frames.length-1);
        syncPlayback();
      });
      if(initial===0&&v.readyState>=2){
        // A preloaded video is already on frame zero. Avoid another seek at handoff.
        busy(false);
        display(0);
        wantsPlay=autoplay;
        syncPlayback();
      }else{
        seek(initial,autoplay);
      }
    }catch(e){failed();}
  }
  tasks.forEach(b=>b.addEventListener('click',()=>select(b.dataset.case)));
  layers.forEach(b=>b.addEventListener('change',()=>paintFrame(current)));
  el('play').addEventListener('click',()=>{
    if(!track||!data)return;
    if(!track.paused){pauseForInspection();return;}
    if(track.ended||current===data.frames.length-1){seek(0,true);return;}
    wantsPlay=true;
    syncPlayback();
  });
  el('back').addEventListener('click',()=>seek(current-1));
  el('forward').addEventListener('click',()=>seek(current+1));
  el('scrub').addEventListener('input',e=>seek(Number(e.target.value)));
  for (const slider of [el('scrub'),el('sub-scrub')]){
    slider.addEventListener('pointerdown',pauseForInspection);
    slider.addEventListener('keydown',e=>{
      if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End','PageUp','PageDown'].includes(e.key))pauseForInspection();
    });
  }
  el('sub-scrub').addEventListener('input',e=>{
    if(!data||!data.frames[current])return;
    const s=data.steps[data.frames[current].step];
    seek(Math.min(s.end,s.start+Number(e.target.value)));
  });
  el('rate').addEventListener('change',e=>{if(track)track.playbackRate=Number(e.target.value);});
  document.addEventListener('visibilitychange',syncPlayback);
  reducedMotion.addEventListener('change',()=>{
    if(reducedMotion.matches)pauseForInspection();
  });
  new IntersectionObserver(entries=>{
    inView=entries.at(-1).intersectionRatio>=.15;
    syncPlayback();
  },{threshold:.15}).observe(root.querySelector('.sp-scene'));
  busy(true);
  // Prepare one viewport ahead. The scene observer still gates actual playback.
  const margin=navigator.connection?.saveData?0:window.innerHeight;
  new IntersectionObserver((entries,observer)=>{
    if(!entries.at(-1).isIntersecting)return;
    observer.disconnect();
    if(started)return;
    const params=new URLSearchParams(location.search);
    const id=params.get('demo');
    const approved=tasks.some(b=>b.dataset.case===id);
    select(approved?id:tasks[0].dataset.case,approved&&params.has('frame')?Number(params.get('frame')):undefined);
  },{rootMargin:margin+'px 0px'}).observe(root);
})();
