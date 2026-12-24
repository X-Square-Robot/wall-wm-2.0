(() => {
  const sheet = document.querySelector('#causal-learning .causal-sheet');
  if (!sheet) return;
  const strip = sheet.querySelector('.wm-strip');
  const frames = [...strip.querySelectorAll('.wm-shot')];
  const clip = strip.querySelector('video');
  const toggle = sheet.querySelector('.wm-toggle');
  const ring = toggle.querySelector('.wm-elapsed');
  const action = sheet.querySelector('.wm-action');
  const video = sheet.querySelector('.wm-video');
  const attention = sheet.querySelector('.wm-bridge');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let automatic = !motion.matches;
  let visible = false;
  let request, lastStep;

  // Sync to the 24 fps edit. The last 60 frames hold the stack for backpropagation.
  function flow(node, time, start, end) {
    const moving = time >= start && time < end;
    node.classList.toggle('flowing', moving);
    node.classList.toggle('received', time >= end);
    if (moving) node.style.setProperty('--flow', (time - start) / (end - start) * 100 + '%');
  }

  function draw() {
    const t = clip.currentTime;
    const step = t < .5 ? 0 : t < 1.75 ? 1 : t < 3 ? 2 : t < 5 ? 3 : -1;
    if (step !== lastStep) {
      if (step < 0) delete strip.dataset.step;
      else strip.dataset.step = step;
      frames.forEach((frame, index) => frame.classList.toggle('is-active', step === index));
      lastStep = step;
    }
    ring.setAttribute('stroke-dashoffset', 1 - t / clip.duration);
    flow(video, t, 5, 5.65);
    flow(attention, t, 5.65, 6.85);
    flow(action, t, 6.1, 6.85);
    if (!clip.paused) request = requestAnimationFrame(draw);
  }

  function setPlaying(playing) {
    cancelAnimationFrame(request);
    toggle.classList.toggle('is-playing', playing);
    toggle.setAttribute('aria-label', playing ? 'Pause training animation' : 'Play training animation');
    if (playing) draw();
  }

  function sync() {
    if (!automatic || !visible || document.hidden) {
      clip.pause();
      return;
    }
    clip.play().catch(error => {
      if (error.name !== 'AbortError') setPlaying(false);
    });
  }

  toggle.hidden = false;
  toggle.addEventListener('click', () => {
    automatic = clip.paused;
    sync();
  });
  clip.addEventListener('playing', () => setPlaying(true));
  clip.addEventListener('pause', () => setPlaying(false));
  clip.addEventListener('error', () => {
    setPlaying(false);
    toggle.hidden = true;
    delete strip.dataset.step;
  });
  motion.addEventListener('change', () => {
    automatic = !motion.matches;
    sync();
  });
  document.addEventListener('visibilitychange', sync);
  new IntersectionObserver(entries => {
    visible = entries.at(-1).intersectionRatio >= .2;
    sync();
  }, {threshold: .2}).observe(sheet);
})();
