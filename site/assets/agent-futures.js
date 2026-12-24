(() => {
  const figure = document.getElementById('agent-futures');
  if (!figure) return;
  const rows = [...figure.querySelectorAll('.decision-values tbody tr')];
  const score = row => Number(row.querySelector('.decision-value').textContent);
  const best = rows.reduce((a, b) => score(a) > score(b) ? a : b);
  const choice = best.querySelector('th').textContent;
  const agent = figure.querySelector('.decision-agent .actor-heading span');
  const model = figure.querySelector('.decision-model .actor-heading span');
  const robot = figure.querySelector('.robot-state');
  const links = ['.decision-observation','[data-message="instruction"]','[data-message="futures"]','[data-message="choice"]','.decision-command']
    .map(selector => figure.querySelector(selector));
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const clamp = x => Math.min(1,Math.max(0,x));
  const ease = x => x*x*(3-2*x);
  const period = 18000;

  // The atlases contain pre-rendered frames of the agent's candidate futures.
  async function loadScene(selector, file) {
    const canvas = figure.querySelector(selector);
    const context = canvas.getContext('2d', {alpha:false});
    if (!context) throw new Error('Canvas unavailable');
    const atlas = new Image();
    atlas.src = new URL(file, assetBase);
    await atlas.decode();
    const w=canvas.width, h=canvas.height;
    if (atlas.naturalWidth!==w*8 || atlas.naturalHeight!==h*6) throw new Error('Unexpected scene dimensions');
    let lastFrame=-1;
    return n => {
      if (n===lastFrame) return;
      context.drawImage(atlas,(n%8)*w,Math.floor(n/8)*h,w,h,0,0,w,h);
      lastFrame=n;
      canvas.dataset.frame=String(n);
    };
  }
  const assetBase = new URL('.',document.currentScript.src);
  const phases = [
    [0,     'observe', 'Reads the robot’s camera view',    'Waiting for the instruction'],
    [1500,  'instruct','Instructs WALL-WM 2.0',            'Receives the instruction'],
    [2750,  'imagine', 'Waiting for predicted outcomes',  'Samples three action trajectories'],
    [6500,  'return',  'Receives three predicted futures','Returns the predicted outcomes'],
    [7750,  'score',   'Scores each imagined outcome',    'Waiting for the agent’s choice'],
    [10150, 'select',  'Selects '+choice+' · highest value','Waiting for the agent’s choice'],
    [11300, 'choose',  'Returns choice '+choice+' to the model','Receives the selected trajectory'],
    [12600, 'output',  'Selected trajectory '+choice,     'Outputs actions for '+choice],
    [14000, 'execute', 'Selected trajectory '+choice,     'Action sequence delivered']
  ];
  function write(node, value) {
    if (node.textContent!==value) node.textContent=value;
  }
  function signal(link, t, reverse=false) {
    link.toggleAttribute('data-active',t>=0 && t<1);
    link.style.setProperty('--packet',100*(reverse?1-clamp(t):clamp(t))+'%');
  }
  let predictions, execution;
  function draw(ms) {
    const [,phase,agentText,modelText]=phases.findLast(([start])=>ms>=start);
    figure.dataset.phase=phase;
    figure.toggleAttribute('data-camera',ms<6500);
    figure.toggleAttribute('data-observed',ms>=1250);
    write(agent,agentText);write(model,modelText);
    signal(links[0],ms/1500,true);
    signal(links[1],(ms-1500)/1250);
    signal(links[2],(ms-6500)/1250,true);
    signal(links[3],(ms-11300)/1300);
    signal(links[4],(ms-12600)/1400);
    links[4].toggleAttribute('data-issued',ms>=12600);
    write(links[3].querySelector('span'),ms>=10150?'Select '+choice:'Selection');
    write(links[4].querySelector('span'),ms>=12600?'WM action '+choice:'WM action');
    rows.forEach((row,i)=>{
      row.toggleAttribute('data-scored',ms>=8000+i*670);
      row.toggleAttribute('data-selected',ms>=10150 && row===best);
    });
    predictions(ms>=12600 ? 47 : Math.round(44*ease(clamp((ms-2750)/3500))));
    const progress=clamp((ms-14000)/3300);
    execution(Math.round(47*ease(progress)));
    write(robot,ms<14000?'Holding position':progress<1?'Executing WM action '+choice:'Block placed. Cup undisturbed.');
  }
  let inView=false, frame=0, start;
  function tick(now) {
    if (start===undefined) start=now;
    draw((now-start)%period);
    frame=requestAnimationFrame(tick);
  }
  function refresh() {
    if (!execution) return;
    cancelAnimationFrame(frame);
    start=undefined;
    draw(reduced.matches?13300:0);
    if(inView && !document.hidden && !reduced.matches) frame=requestAnimationFrame(tick);
  }
  new IntersectionObserver(([entry])=>{inView=entry.isIntersecting;refresh();}).observe(figure);
  const preload = new IntersectionObserver(async ([entry])=>{
    if (!entry.isIntersecting) return;
    preload.disconnect();
    try {
      [predictions,execution]=await Promise.all([
        loadScene('.imagined-scene','agent-futures-3d.webp'),
        loadScene('.actual-scene','agent-execution-3d.webp')
      ]);
      figure.dataset.ready='';
      refresh();
    } catch {
      // The same animation remains available as a standalone GIF.
      delete figure.dataset.loading;
    }
  },{rootMargin:'600px'});
  figure.dataset.loading='';
  preload.observe(figure);
  document.addEventListener('visibilitychange',refresh);
  reduced.addEventListener('change',refresh);
})();
