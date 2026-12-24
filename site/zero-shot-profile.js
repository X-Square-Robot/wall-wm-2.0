(() => {
  const figure = document.querySelector('#zero-shot-profile');
  const svg = figure.querySelector('.zero-profile-plot');
  const rows = Array.from(figure.querySelectorAll('tbody tr'));
  const radius = 152;
  const maxScore = 10;

  function point(index, score) {
    const angle = index * 2 * Math.PI / rows.length;
    const r = radius * score / maxScore;
    return [Math.sin(angle) * r, -Math.cos(angle) * r];
  }

  function draw(tag, attributes, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  }

  for (let score = maxScore; score >= 2; score -= 2) {
    draw('polygon', {
      class: score === maxScore ? 'profile-ring profile-rim' : 'profile-ring',
      points: rows.map((_, i) => point(i, score)).join(' ')
    });
  }
  rows.forEach((_, i) => {
    const [x, y] = point(i, maxScore);
    draw('line', {class: 'profile-spoke', x1: 0, y1: 0, x2: x, y2: y});
  });

  // Both polygons encode scores out of 10. Success rates are labels only.
  const series = ['profile-wm', 'profile-oss'].map(name => {
    const points = rows.map((row, i) => point(i, Number(row.querySelector('.' + name).textContent)));
    draw('polygon', {class: 'profile-results ' + name, points: points.join(' ')});
    return points;
  });
  const markers = rows.map((row, i) => {
    const [cx, cy] = series[0][i];
    const [x, y] = series[1][i];
    return [
      draw('circle', {class: 'profile-measurement profile-wm', cx, cy, r: 4.3}),
      draw('rect', {class: 'profile-measurement profile-oss', x: x - 3.8, y: y - 3.8, width: 7.6, height: 7.6})
    ];
  });

  // Offset the outer tick labels to clear the two score lines.
  for (let score = 2; score <= maxScore; score += 2) {
    const r = radius * score / maxScore;
    const x = r * (score <= 6 ? .3 : .7);
    draw('text', {class: 'profile-tick', x, y: -r + x / Math.sqrt(3)}, score);
  }

  const [hint, detail] = figure.querySelector('.profile-readout').children;
  const labels = rows.map(row => row.querySelector('button'));
  let pinned = null;

  function compare(row) {
    hint.hidden = !!row;
    detail.hidden = !row;
    if (row) {
      detail.querySelector('.profile-wm').textContent = 'WALL-WM 2.0  ' + row.querySelector('.profile-wm').textContent;
      detail.querySelector('.profile-oss').textContent = 'WALL-OSS-1.0  ' + row.querySelector('.profile-oss').textContent;
    }
    rows.forEach((item, i) => {
      labels[i].setAttribute('aria-pressed', item === pinned);
      item.classList.toggle('comparing', item === row);
      for (const marker of markers[i]) marker.classList.toggle('dimmed', !!row && item !== row);
    });
  }

  rows.forEach((row, i) => {
    row.addEventListener('pointerenter', e => { if (e.pointerType === 'mouse') compare(row); });
    row.addEventListener('pointerleave', () => compare(pinned));
    labels[i].addEventListener('focus', () => compare(row));
    labels[i].addEventListener('blur', () => compare(pinned));
    labels[i].addEventListener('click', () => {
      pinned = pinned === row ? null : row;
      compare(pinned);
    });
  });
})();

// The grid uses one decoder. Only the chosen full-length video loads in the viewer.
(() => {
  const reel = document.querySelector('#shot-reel');
  const toggle = document.querySelector('.shot-toggle');
  const viewer = document.querySelector('#shot-viewer');
  const player = viewer.querySelector('video');
  const cells = [...document.querySelectorAll('.shot-cell')];
  const clips = [...document.querySelectorAll('.shot-cell [data-src]')];
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  document.querySelector('.shot-count').textContent = clips.length + ' clips';
  let visible = false;
  let autoplay = !motion.matches;
  let current = 0;

  function syncPlayback() {
    if (visible && autoplay && !document.hidden && !viewer.open) {
      reel.play().catch(() => {}); // The play button is also available when autoplay is blocked.
    } else {
      reel.pause();
    }
  }
  function updateControl() {
    toggle.classList.toggle('playing', !reel.paused);
    toggle.setAttribute('aria-label', reel.paused ? 'Play previews' : 'Pause previews');
  }
  reel.addEventListener('play', updateControl);
  reel.addEventListener('pause', updateControl);
  toggle.addEventListener('click', () => {
    autoplay = reel.paused;
    syncPlayback();
  });
  motion.addEventListener('change', () => {
    autoplay = !motion.matches;
    syncPlayback();
  });
  document.addEventListener('visibilitychange', syncPlayback);
  new IntersectionObserver(entries => {
    visible = entries.at(-1).isIntersecting;
    syncPlayback();
  }).observe(reel);

  // Pick & Place and Tool Use change pairs halfway through the composite.
  function activeClip(cell) {
    return reel.currentTime >= reel.duration / 2 ? cell.lastElementChild : cell.querySelector('[data-src]');
  }
  function labelCell(cell) {
    cell.setAttribute('aria-label', cell.firstElementChild.textContent + ' · ' + activeClip(cell).textContent);
  }
  const rotating = cells.filter(cell => cell.querySelector('[data-src] + [data-src]'));
  let secondHalf = false;
  reel.addEventListener('timeupdate', () => {
    const next = reel.currentTime >= reel.duration / 2;
    if (secondHalf === next) return;
    secondHalf = next;
    rotating.forEach(labelCell);
  });

  function showClip(index) {
    current = (index + clips.length) % clips.length;
    const clip = clips[current];
    viewer.querySelector('#shot-category').textContent = clip.parentElement.firstElementChild.textContent;
    viewer.querySelector('#shot-instruction').textContent = clip.textContent;
    viewer.querySelector('.playback-speed').textContent = clip.dataset.speed + ' playback';
    viewer.querySelector('.shot-nav span').textContent = (current + 1) + ' / ' + clips.length;
    player.muted = true;
    player.poster = clip.dataset.poster;
    player.src = clip.dataset.src;
    player.play().catch(() => {}); // Native controls remain available.
  }
  for (const cell of cells) {
    labelCell(cell);
    cell.addEventListener('click', () => {
      const selected = activeClip(cell);
      reel.pause();
      viewer.showModal();
      showClip(clips.indexOf(selected));
    });
  }
  for (const button of viewer.querySelectorAll('[data-step]')) {
    button.addEventListener('click', () => showClip(current + Number(button.dataset.step)));
  }
  viewer.querySelector('.shot-bar button').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', e => {
    if (e.target !== viewer) return;
    const box = viewer.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) viewer.close();
  });
  viewer.addEventListener('close', () => {
    player.pause();
    player.removeAttribute('src');
    player.load();
    syncPlayback();
  });
})();
