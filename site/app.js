const zeroShotFigure = document.querySelector('.zero-shot-figure');
const zeroShotTablist = zeroShotFigure.querySelector('[role="tablist"]');
const zeroShotTrack = document.querySelector('#zero-shot-track');
const zeroShotTabs = [...zeroShotFigure.querySelectorAll('[role="tab"]')];
const zeroShotSlides = [...zeroShotTrack.querySelectorAll('.zero-shot-clips')];
const tabIdForSlide = slide => slide.getAttribute('aria-labelledby');
const zeroShotTabStarts = zeroShotTabs.map(tab => zeroShotSlides.findIndex(slide => tabIdForSlide(slide) === tab.id));
const zeroShotPrevious = document.querySelector('#zero-shot-prev');
const zeroShotNext = document.querySelector('#zero-shot-next');
const zeroShotPage = document.querySelector('#zero-shot-page');
const demoSummary = zeroShotFigure.querySelector('.demo-summary');
const pickSlides = zeroShotSlides.filter(slide => tabIdForSlide(slide) === 'tab-pick');
const pickVideos = pickSlides.flatMap(slide => [...slide.querySelectorAll('video')]);
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let activeSlide = 0;
let scrollTimer;

// Keep the selected category visible without scrolling the article vertically.
function revealCategory(behavior) {
  const tab = zeroShotTablist.querySelector('[aria-selected="true"]');
  const width = zeroShotTablist.clientWidth;
  let left = tab.offsetLeft - (width - tab.offsetWidth) / 2;
  // Avoid leaving an isolated count at the edge when the previous label fits.
  const previous = tab.previousElementSibling;
  if (previous && Math.abs(previous.offsetLeft - 16 - left) < width * .15) {
    left = previous.offsetLeft - 16;
  }
  zeroShotTablist.scrollTo({left, behavior});
}

function updateTabEdges() {
  const {scrollLeft, clientWidth, scrollWidth} = zeroShotTablist;
  zeroShotTablist.classList.toggle('more-left', scrollLeft > 1);
  zeroShotTablist.classList.toggle('more-right', scrollWidth - clientWidth - scrollLeft > 1);
}
zeroShotTablist.addEventListener('scroll', updateTabEdges, {passive: true});
new ResizeObserver(updateTabEdges).observe(zeroShotTablist);

function selectZeroShotSlide(index) {
  if (index === activeSlide) return;
  activeSlide = index;
  const visibleSlide = zeroShotSlides[index];
  const visibleTab = tabIdForSlide(visibleSlide);
  demoSummary.textContent = document.getElementById(visibleTab).dataset.summary;
  for (const tab of zeroShotTabs) {
    const selected = tab.id === visibleTab;
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  revealCategory(reducedMotion.matches ? 'instant' : 'smooth');
  for (const slide of zeroShotSlides) {
    slide.inert = slide !== visibleSlide;
    if (slide.inert) slide.querySelectorAll('video').forEach(video => video.pause());
  }
  const pages = zeroShotSlides.filter(slide => tabIdForSlide(slide) === visibleTab);
  zeroShotPage.hidden = pages.length < 2;
  if (!zeroShotPage.hidden) {
    zeroShotPage.textContent = `${pages.indexOf(visibleSlide) + 1} / ${pages.length}`;
  }
  zeroShotPrevious.disabled = index === 0;
  zeroShotNext.disabled = index === zeroShotSlides.length - 1;
}

function scrollToZeroShotSlide(index, behavior = reducedMotion.matches ? 'instant' : 'smooth') {
  if (!zeroShotSlides[index]) return;
  selectZeroShotSlide(index);
  zeroShotTrack.scrollTo({left: index * zeroShotTrack.clientWidth, behavior});
}

function openLinkedZeroShotSlide() {
  const id = location.hash.slice(1);
  const index = zeroShotSlides.findIndex(slide => slide.id === id || tabIdForSlide(slide) === id);
  if (index !== -1) scrollToZeroShotSlide(index, 'instant');
}

zeroShotTabs.forEach((tab, index) => {
  const count = zeroShotFigure.querySelectorAll('[aria-labelledby="' + tab.id + '"] video').length;
  const badge = document.createElement('sup');
  badge.textContent = count;
  badge.setAttribute('aria-hidden', 'true');
  tab.dataset.summary = tab.textContent + ' · ' + count + ' demos';
  if (index === 0) demoSummary.textContent = tab.dataset.summary;
  tab.setAttribute('aria-label', tab.textContent + ', ' + count + ' demos');
  tab.append(badge);
  tab.addEventListener('click', () => scrollToZeroShotSlide(zeroShotTabStarts[index]));
  tab.addEventListener('keydown', event => {
    const count = zeroShotTabs.length;
    const indexes = {ArrowLeft: (index + count - 1) % count, ArrowRight: (index + 1) % count, Home: 0, End: count - 1};
    const next = indexes[event.key];
    if (next === undefined) return;
    event.preventDefault();
    scrollToZeroShotSlide(zeroShotTabStarts[next]);
    zeroShotTabs[next].focus({preventScroll: true});
  });
});
zeroShotPrevious.addEventListener('click', () => scrollToZeroShotSlide(activeSlide - 1));
zeroShotNext.addEventListener('click', () => scrollToZeroShotSlide(activeSlide + 1));
zeroShotTrack.addEventListener('keydown', event => {
  if (event.target !== zeroShotTrack) return;
  const offsets = {ArrowLeft: -1, ArrowRight: 1};
  const offset = offsets[event.key];
  if (offset === undefined) return;
  event.preventDefault();
  scrollToZeroShotSlide(activeSlide + offset);
});
zeroShotTrack.addEventListener('scroll', () => {
  clearTimeout(scrollTimer);
  scrollTimer = setTimeout(() => {
    const nearest = Math.round(zeroShotTrack.scrollLeft / zeroShotTrack.clientWidth);
    selectZeroShotSlide(Math.max(0, Math.min(nearest, zeroShotSlides.length - 1)));
  }, 120);
}, {passive: true});
let slideWidth = zeroShotTrack.clientWidth;
new ResizeObserver(() => {
  const width = zeroShotTrack.clientWidth;
  if (width === slideWidth) return;
  slideWidth = width;
  clearTimeout(scrollTimer);
  scrollToZeroShotSlide(activeSlide, 'instant');
  revealCategory('instant');
}).observe(zeroShotTrack);
window.addEventListener('hashchange', openLinkedZeroShotSlide);
openLinkedZeroShotSlide();

// On narrow screens the section number and its parent heading share one line.
for (const group of document.querySelectorAll('#capabilities .capability-group')) {
  const title = group.querySelector('h3').textContent;
  for (const index of group.querySelectorAll('.capability-heading > span')) {
    const label = document.createElement('span');
    label.className = 'group-label';
    label.setAttribute('aria-hidden', 'true');
    label.textContent = title.replaceAll('-', '‑');
    index.append(label);
  }
}

// Keep the original links available on desktop, in print and without JavaScript.
for (const list of document.querySelectorAll('.capability-contents')) {
  const toggle = document.createElement('button');
  const count = document.createElement('span');
  toggle.type = 'button';
  toggle.className = 'section-toggle';
  list.id = list.closest('.article-section').id + '-contents';
  toggle.setAttribute('aria-controls', list.id);
  toggle.setAttribute('aria-expanded', 'false');
  count.textContent = list.querySelectorAll('[data-toc]').length + ' topics';
  toggle.append('In this section', count);
  list.before(toggle);
  toggle.addEventListener('click', () => {
    toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true'));
  });
  list.addEventListener('click', event => {
    if (event.target.closest('a')) toggle.setAttribute('aria-expanded', 'false');
  });
  list.parentElement.addEventListener('keydown', event => {
    if (event.key === 'Escape' && toggle.offsetWidth && toggle.getAttribute('aria-expanded') === 'true') {
      toggle.setAttribute('aria-expanded', 'false');
      toggle.focus();
    }
  });
}

// Count prose and explanatory captions across all method tabs, excluding video galleries.
const article = document.querySelector('.article-grid > article');
const readingWords = [...article.querySelectorAll('p, figcaption')]
  .filter(node => !node.closest('#feature-film, .zero-shot-figure, .zero-profile, .dexterity-figure, .event-predictions, .robot-gallery'))
  .reduce((count, node) => count + (node.textContent.match(/\S+/g) || []).length, 0);
const wordsPerMinute = 200;
document.querySelector('.read-time').textContent = Math.ceil(readingWords / wordsPerMinute) + ' min read';

// Reuse the in-article contents for the rail so their order and anchors stay in sync.
const toc = document.querySelector('.toc');
const progress = document.querySelector('.reading-progress');
const chapters = [...toc.querySelectorAll(':scope > a')].map(link => {
  const section = document.querySelector(link.hash);
  const list = document.createElement('ul');
  list.className = 'toc-subsections';
  const children = [...section.querySelectorAll('a[data-toc]')].map(source => {
    const item = document.createElement('li');
    const child = document.createElement('a');
    child.href = source.hash;
    child.textContent = source.dataset.toc;
    child.dataset.number = source.querySelector('.contents-number').textContent;
    child.title = source.lastElementChild.textContent.trim();
    item.append(child);
    list.append(item);
    return {link: child, section: document.querySelector(child.hash)};
  });
  if (children.length) link.after(list);
  return {link, section, children};
});

// Keep one set of anchors for both the desktop rail and the mobile disclosure.
const readingNav = document.querySelector('.reading-nav');
const tocToggle = readingNav.querySelector('.toc-toggle');
const compactNav = matchMedia('(max-width: 959px)');
const tocNumber = tocToggle.querySelector('.toc-number');
const tocName = tocToggle.querySelector('.toc-name');
readingNav.classList.add('ready');
function setContentsOpen(open) {
  tocToggle.setAttribute('aria-expanded', String(open));
  if (!open) return;
  readingNav.classList.remove('is-away');
  if (toc.getBoundingClientRect().bottom > innerHeight) {
    readingNav.scrollIntoView({block: 'start', behavior: 'instant'});
  }
  // Start at a full link, even when the current chapter is near the end.
  const links = [...toc.querySelectorAll('a')];
  const rows = Math.floor(toc.clientHeight / links[0].offsetHeight);
  const start = Math.min(links.indexOf(currentLink) - Math.floor(rows / 3), links.length - rows);
  toc.scrollTop = links[Math.max(0, start)].offsetTop - links[0].offsetTop;
}
tocToggle.addEventListener('click', () => setContentsOpen(tocToggle.getAttribute('aria-expanded') !== 'true'));
toc.addEventListener('click', event => {
  if (compactNav.matches && event.target.closest('a')) setContentsOpen(false);
});
readingNav.addEventListener('keydown', event => {
  if (event.key === 'Escape' && tocToggle.getAttribute('aria-expanded') === 'true') {
    setContentsOpen(false);
    tocToggle.focus({preventScroll: true});
  }
});
for (const type of ['pointerdown', 'focusin']) {
  document.addEventListener(type, event => {
    if (tocToggle.getAttribute('aria-expanded') === 'true' && !readingNav.contains(event.target)) setContentsOpen(false);
  });
}
compactNav.addEventListener('change', () => {
  setContentsOpen(false);
  readingNav.classList.remove('is-away');
  scheduleReadingPosition();
});

let lastNavY = scrollY;
function updateNavVisibility() {
  if (!compactNav.matches) return;
  const delta = scrollY - lastNavY;
  if (Math.abs(delta) < 12) return;
  lastNavY = scrollY;
  const hide = delta > 0 && article.getBoundingClientRect().top < 0 &&
    tocToggle.getAttribute('aria-expanded') === 'false';
  readingNav.classList.toggle('is-away', hide);
}

let activeChapter, currentLink;
function updateReadingPosition() {
  const max = document.documentElement.scrollHeight - innerHeight;
  const marker = Math.max(152, innerHeight * .3);
  const reached = entry => entry.section.getBoundingClientRect().top <= marker;
  const chapter = chapters.findLast(reached) || chapters[0];
  updateNavVisibility();
  const child = chapter.children.findLast(entry => {
    const {top, bottom} = entry.section.getBoundingClientRect();
    return top <= marker && bottom > marker;
  });
  const link = child ? child.link : chapter.link;
  progress.style.width = (max > 0 ? scrollY / max * 100 : 0) + '%';
  if (link === currentLink) return;

  activeChapter?.link.classList.remove('active');
  chapter.link.classList.add('active');
  currentLink?.removeAttribute('aria-current');
  link.setAttribute('aria-current', 'location');
  activeChapter = chapter;
  currentLink = link;
  tocNumber.textContent = child ? link.dataset.number : link.firstElementChild.textContent;
  tocName.textContent = child ? link.textContent : link.lastChild.textContent;
  // A short window may require scrolling inside the rail itself.
  if (!compactNav.matches && toc.scrollHeight > toc.clientHeight) {
    const top = link.getBoundingClientRect().top - toc.getBoundingClientRect().top;
    if (top < 0) toc.scrollTop += top;
    else if (top + link.offsetHeight > toc.clientHeight) toc.scrollTop += top + link.offsetHeight - toc.clientHeight;
  }
}
let readingFrame;
function scheduleReadingPosition() {
  if (readingFrame) return;
  readingFrame = requestAnimationFrame(() => {
    readingFrame = 0;
    updateReadingPosition();
  });
}
window.addEventListener('scroll', scheduleReadingPosition, {passive: true});
window.addEventListener('resize', scheduleReadingPosition);
new ResizeObserver(scheduleReadingPosition).observe(article);
updateReadingPosition();
// The intranet site runs over HTTP, where the Clipboard API may be unavailable.
const copyButton = document.querySelector('#copy-citation');
const citation = document.querySelector('#bibtex');
const copyStatus = document.querySelector('#copy-status');
let resetCopyLabel;
function copySelectedCitation() {
  const selection = window.getSelection();
  const range = document.createRange();
  range.selectNodeContents(citation);
  selection.removeAllRanges();
  selection.addRange(range);
  try {
    if (document.execCommand('copy')) {
      selection.removeAllRanges();
      return true;
    }
  } catch {
    // Leave only the BibTeX selected for manual copying.
  }
  return false;
}

copyButton.addEventListener('click', async () => {
  clearTimeout(resetCopyLabel);
  copyStatus.textContent = '';
  let copied = false;
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(citation.textContent);
      copied = true;
    } catch {
      // Clipboard permission may be denied even in a secure context.
    }
  }
  if (!copied) copied = copySelectedCitation();
  const label = copyButton.firstChild;
  const icon = copyButton.querySelector('span');
  label.textContent = copied ? 'Copied ' : 'Copy BibTeX ';
  icon.textContent = copied ? '✓' : '↗';
  if (copied) {
    resetCopyLabel = setTimeout(() => {
      label.textContent = 'Copy BibTeX ';
      icon.textContent = '↗';
    }, 2400);
  } else {
    copyStatus.textContent = 'BibTeX selected. Use Copy or press ⌘C / Ctrl+C.';
  }
});

// Leave the narrated film under reader control, separate from muted demo autoplay.
const film = document.querySelector('#day-film');
const filmPlay = document.querySelector('.film-play');
film.controls = false;
filmPlay.hidden = false;
// Make one choice per viewing session. Switching sources during playback
// would discard the buffered video and interrupt the narration.
const watchFilm = document.querySelector('#watch-film');
let filmPrepared = false;
function prepareFilm() {
  if (filmPrepared) return;
  filmPrepared = true;
  const connection = navigator.connection;
  // The poster comes from the same host. Ignore cache hits and avoid a speed test.
  const cover = performance.getEntriesByName(film.poster).at(-1);
  const mbps = cover?.transferSize && cover.duration > 0
    ? 8 * cover.encodedBodySize / cover.duration / 1000
    : connection?.downlink;
  if (!connection?.saveData && mbps >= 5) film.src = film.dataset.highSrc;
}
function warmFilm() {
  if (filmPrepared || document.hidden || navigator.connection?.saveData) return;
  prepareFilm();
  film.preload = 'metadata';
}
for (const trigger of [watchFilm, filmPlay]) {
  trigger.addEventListener('pointerenter', warmFilm, {once:true});
  trigger.addEventListener('focus', warmFilm, {once:true});
}
// Let the browser read the MP4 index as the viewer approaches the film.
// Scrolling past the player never starts playback.
const filmApproach = new IntersectionObserver(entries => {
  if (!entries.at(-1).isIntersecting) return;
  warmFilm();
  filmApproach.disconnect();
}, {rootMargin: '400px 0px'});
filmApproach.observe(film);

function playFilmAt(seconds) {
  prepareFilm();
  filmPlay.hidden = true;
  film.controls = true;
  if (film.currentTime !== seconds) film.currentTime = seconds;
  film.play().catch(() => {
    // Let the reader retry with native controls if playback was blocked.
    if (film.paused) film.focus({preventScroll: true});
  });
}
// Start synchronously with the reader's click so the film can play with sound.
watchFilm.addEventListener('click', event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  if (film.paused) playFilmAt(film.ended ? 0 : film.currentTime);
  film.focus({preventScroll: true});
});
filmPlay.addEventListener('click', () => {
  playFilmAt(0);
  film.focus({preventScroll: true});
});
for (const button of document.querySelectorAll('.film-chapters button')) {
  button.addEventListener('click', () => playFilmAt(Number(button.dataset.time)));
}

const horizonVideo=document.querySelector('#horizon-video');
horizonVideo.addEventListener('play',()=>pickVideos.forEach(video=>video.pause()));
pickVideos.forEach(video=>video.addEventListener('play',()=>horizonVideo.pause()));

function bufferedAhead(video) {
  for (let i = 0; i < video.buffered.length; i++) {
    if (video.buffered.start(i) <= video.currentTime && video.currentTime <= video.buffered.end(i)) {
      return video.buffered.end(i) - video.currentTime;
    }
  }
  return 0;
}

// Posters can arrive a little early. Never start a large media request just
// because a reader is passing a section, or a card peeks into a carousel.
const posters = new IntersectionObserver(entries => {
  for (const {target: video, isIntersecting} of entries) {
    if (!isIntersecting) continue;
    video.poster = video.dataset.poster;
    posters.unobserve(video);
  }
}, {rootMargin: '280px 0px'});
document.querySelectorAll('video[data-poster]').forEach(video => posters.observe(video));

function hasLead(video, seconds) {
  if (video.error || video.ended) return true;
  if (video.readyState < video.HAVE_FUTURE_DATA || video.seeking) return false;
  // Some browsers cap native preload. Measure the lead in viewing seconds at 2× too.
  const target = Math.min(seconds * video.playbackRate, video.duration - video.currentTime);
  return bufferedAhead(video) + .05 >= target || video.networkState === video.NETWORK_IDLE;
}

function suspendDownload(video) {
  if (!video.paused || video.ended || video.networkState !== video.NETWORK_LOADING ||
      video === document.pictureInPictureElement || video === document.fullscreenElement) return;
  // pause() alone leaves the HTTP request running. Keep completed clips cached
  // and restore the playhead on partially downloaded clips when revisited.
  const position = video.currentTime;
  video.preload = 'none';
  video.load();
  if (position > 0) {
    video.addEventListener('loadedmetadata', () => {
      if (video.currentTime === 0) video.currentTime = position;
    }, {once: true});
  }
}

// Four simultaneous streams at 2× need about 6 Mbps before network overhead.
// Choose once, before any clip starts, and keep the full-rate files for fast links.
const iclPairs = [...document.querySelectorAll('.icl-demo-pair')];
const fullRateICL = !navigator.connection?.saveData && navigator.connection?.downlink >= 9;
function iclStartDelay(pair) {
  if (fullRateICL || pair.querySelector('video').readyState) return 0;
  // When both examples enter at once, give the more visible pair a head start.
  const visibleHeight = node => {
    const rect = node.getBoundingClientRect();
    return Math.min(innerHeight, rect.bottom) - Math.max(0, rect.top);
  };
  const first = iclPairs.reduce((a, b) => visibleHeight(a) >= visibleHeight(b) ? a : b);
  return first !== pair && first.querySelector('video').paused ? 1200 : 0;
}

// A pair shares one readiness check so the two sides still start together.
function watchPlayback(target, videos, leadSeconds, threshold) {
  const isICL = iclPairs.includes(target);
  const bufferingPauses = new Set();
  const slide = target.closest('.zero-shot-clips');
  const viewer = slide && document.querySelector('#shot-viewer');
  const events = ['canplay', 'canplaythrough', 'progress', 'suspend', 'seeked', 'error'];
  let visible = false, waiting = false, resume = true, timer, release;

  function stopWaiting() {
    waiting = false;
    clearTimeout(timer);
    for (const video of videos) {
      for (const event of events) video.removeEventListener(event, startWhenReady);
    }
  }
  function play() {
    stopWaiting();
    for (const video of videos) {
      if (!video.ended && !video.error) video.play().catch(error => {
        if (video.hasAttribute('data-inline-loop') && error.name === 'NotAllowedError') video.controls = true;
      });
    }
  }
  function startWhenReady() {
    if (waiting && videos.every(video => hasLead(video, leadSeconds))) play();
  }
  function buffer() {
    waiting = true;
    for (const video of videos) {
      for (const event of events) video.addEventListener(event, startWhenReady);
      video.preload = 'auto';
    }
    startWhenReady();
  }
  function update() {
    clearTimeout(release);
    stopWaiting();
    if (!visible || slide?.inert || viewer?.open || document.hidden || reducedMotion.matches) {
      for (const video of videos) {
        if (video !== document.pictureInPictureElement && video !== document.fullscreenElement) video.pause();
      }
      release = setTimeout(() => videos.forEach(suspendDownload), 350);
      return;
    }
    if (!resume) return;
    timer = setTimeout(buffer, 140 + (isICL ? iclStartDelay(target) : 0));
  }
  for (const video of videos) {
    video.addEventListener('play', () => {
      resume = true;
      stopWaiting();
    });
    // A slow reference stream must not leave its paired execution running ahead.
    if (isICL) video.addEventListener('waiting', () => {
      if (!visible || waiting || document.hidden || reducedMotion.matches ||
          videos.some(v => v.paused || v.seeking || v.error)) return;
      for (const v of videos) {
        bufferingPauses.add(v);
        v.pause();
      }
      buffer();
    });
    video.addEventListener('pause', () => {
      if (bufferingPauses.delete(video)) return;
      if (visible && !viewer?.open && !video.closest('[hidden], [inert]') && !document.hidden && !video.ended && !reducedMotion.matches) resume = false;
    });
    // Hold the shorter side on its last frame until the other side finishes.
    video.addEventListener('ended', () => {
      if (!videos.every(v => v.ended || v.error)) return;
      for (const v of videos) if (!v.error) v.currentTime = 0;
      if (visible && !document.hidden && !reducedMotion.matches) play();
    });
  }
  // Pause the gallery behind the radar's video viewer without losing manual pause state.
  if (slide) {
    const observer = new MutationObserver(update);
    observer.observe(slide, {attributeFilter: ['inert']});
    observer.observe(viewer, {attributeFilter: ['open']});
  }
  document.addEventListener('visibilitychange', update);
  reducedMotion.addEventListener('change', update);
  new IntersectionObserver(entries => {
    // When enlarged, the visible crop can be smaller than the inline threshold.
    visible = entries.at(-1).intersectionRatio >= threshold || !!target.closest('#method-viewer[open]');
    update();
  }, {threshold}).observe(target);
}

function setupPairedPlayback(pair, controls, leadSeconds) {
  const videos = [...pair.querySelectorAll('video')];
  controls.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    // Only the transfer stage buttons specify offsets on the encoded timelines.
    videos[0].currentTime = Number(button.dataset.sim || 0);
    videos[1].currentTime = Number(button.dataset.real || 0);
    for (const video of videos) video.play().catch(() => {});
  });
  controls.hidden = false;
  watchPlayback(pair, videos, leadSeconds, .35);
}
// The real clip already encodes 2× speed. Both transfer timelines play at their native rate.
setupPairedPlayback(document.querySelector('.transfer-pair'), document.querySelector('.transfer-stages'), 1.5);
for (const pair of iclPairs) {
  for (const video of pair.querySelectorAll('video')) {
    if (fullRateICL) video.src = video.dataset.highSrc;
    video.defaultPlaybackRate = 2;
    video.playbackRate = 2;
  }
  setupPairedPlayback(pair, pair.closest('.icl-example').querySelector('.icl-replay'), 1.5);
}

document.querySelectorAll('.robot-demo-video').forEach(video => {
  if (video.closest('.transfer-pair, .icl-demo-pair')) return;
  if (video.hasAttribute('data-inline-loop')) {
    // Keep the figure unobstructed unless the reader needs manual playback.
    const syncControls = () => { video.controls = reducedMotion.matches && !video.closest('#method-viewer'); };
    syncControls();
    reducedMotion.addEventListener('change', syncControls);
    watchPlayback(video, [video], .3, .15);
    return;
  }
  watchPlayback(video, [video], 4, .5);
});

function setupPanelTabs(tablist) {
  const tabs = [...tablist.querySelectorAll('[role="tab"]')];
  function selectTab(selected) {
    for (const tab of tabs) {
      const panel = document.getElementById(tab.getAttribute('aria-controls'));
      const active = tab === selected;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      panel.hidden = !active;
      if (!active) panel.querySelectorAll('video').forEach(video => video.pause());
    }
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', event => {
      const count = tabs.length;
      const indexes = {ArrowLeft: (index + count - 1) % count, ArrowRight: (index + 1) % count, Home: 0, End: count - 1};
      const next = tabs[indexes[event.key]];
      if (!next) return;
      event.preventDefault();
      selectTab(next);
      next.focus();
    });
  });
  function openLinkedTab() {
    const selected = tabs.find(tab => '#' + tab.id === location.hash || '#' + tab.getAttribute('aria-controls') === location.hash);
    if (selected) selectTab(selected);
  }
  window.addEventListener('hashchange', openLinkedTab);
  openLinkedTab();
}
document.querySelectorAll('.dexterity-tabs, .method-tabs').forEach(setupPanelTabs);

// Inspect the architecture figures and the digital twin at a legible scale.
(() => {
  const dialog = document.querySelector('#method-viewer');
  if (!dialog.showModal) return;
  const viewport = dialog.querySelector('.method-viewport');
  const position = dialog.querySelector('.method-position');
  const zoomIn = dialog.querySelector('.method-in');
  const zoomOut = dialog.querySelector('.method-out');
  const fit = dialog.querySelector('.method-zoom');
  const play = dialog.querySelector('.method-play');
  const stage = document.querySelector('.twin-stage');
  const video = stage.querySelector('video');
  const expand = document.querySelector('.twin-expand');
  const detailWidth = 1152, maxWidth = 2048;
  let restoreControls, returnTarget;

  // Rotation can reflow several screens of content above the figure.
  // Keep the figure in view until the reader interacts with the article again.
  function keepFigureVisible() {
    if (!returnTarget || dialog.open) return;
    const {top, bottom, height} = returnTarget.getBoundingClientRect();
    const minimum = Math.min(height, innerHeight) * .25;
    if (bottom < minimum || top > innerHeight - minimum) {
      window.scrollBy({top: top + (height - innerHeight) / 2, behavior:'instant'});
    }
  }
  window.addEventListener('resize', keepFigureVisible);
  for (const type of ['pointerdown', 'wheel', 'keydown', 'hashchange']) {
    window.addEventListener(type, () => {
      if (!dialog.open) returnTarget = null;
    }, {passive:true});
  }

  function updatePosition() {
    const {clientWidth, scrollWidth, scrollLeft} = viewport;
    if (!clientWidth) return;
    position.hidden = scrollWidth <= clientWidth;
    position.style.setProperty('--visible', 100 * clientWidth / scrollWidth + '%');
    position.style.setProperty('--offset', 100 * scrollLeft / scrollWidth + '%');
    zoomIn.disabled = scrollWidth >= maxWidth;
    zoomOut.disabled = position.hidden && viewport.scrollHeight <= viewport.clientHeight;
  }

  // Keep the same detail in view when changing magnification.
  function setWidth(width, x, y) {
    const overview = width <= viewport.clientWidth;
    const {scrollLeft, scrollTop, scrollWidth, scrollHeight, clientWidth, clientHeight} = viewport;
    x ??= (scrollLeft + clientWidth / 2) / scrollWidth;
    y ??= (scrollTop + clientHeight / 2) / scrollHeight;
    viewport.classList.toggle('fit', overview);
    viewport.style.setProperty('--detail-width', Math.min(maxWidth, width) + 'px');
    fit.textContent = overview ? 'Detail' : 'Fit';
    fit.setAttribute('aria-label', overview ? 'Enlarge figure' : 'Fit to screen');
    viewport.scrollTo(viewport.scrollWidth * x - viewport.clientWidth / 2,
                      viewport.scrollHeight * y - viewport.clientHeight / 2);
    updatePosition();
  }

  function openFigure(title, media, event) {
    // A tap zooms into that part of the figure. The button starts on the left.
    const rect = event.target.getBoundingClientRect();
    const tapped = event.detail && event.target.matches('img,video');
    returnTarget = media === video ? stage : event.currentTarget.querySelector('img');
    dialog.querySelector('strong').textContent = title;
    play.hidden = media !== video;
    if (media === video) {
      restoreControls = video.controls;
      video.controls = false;
    }
    dialog.showModal();
    viewport.append(media);
    setWidth(Math.max(detailWidth, viewport.clientWidth),
      tapped ? (event.clientX - rect.left) / rect.width : 0,
      tapped ? (event.clientY - rect.top) / rect.height : 0);
  }

  for (const link of document.querySelectorAll('.method-figure-scroll a')) {
    link.setAttribute('aria-haspopup', 'dialog');
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const tab = document.getElementById(link.closest('[role="tabpanel"]').getAttribute('aria-labelledby'));
      openFigure('WALL-WM-2.0-' + tab.querySelector('b').textContent, link.querySelector('img').cloneNode(), event);
    });
  }

  // Reuse the player and its buffer. The stage reserves its place in the article.
  expand.hidden = false;
  expand.addEventListener('click', event => openFigure('Digital twins', video, event));
  video.addEventListener('click', event => {
    if (!dialog.open && !video.controls) openFigure('Digital twins', video, event);
  });
  function updatePlay() {
    play.classList.toggle('is-playing', !video.paused);
    play.setAttribute('aria-label', video.paused ? 'Play video' : 'Pause video');
  }
  video.addEventListener('play', updatePlay);
  video.addEventListener('pause', updatePlay);
  updatePlay();
  play.addEventListener('click', () => {
    if (video.paused) video.play().catch(updatePlay);
    else video.pause();
  });
  zoomIn.addEventListener('click', () => setWidth(viewport.scrollWidth * 1.4));
  zoomOut.addEventListener('click', () => setWidth(viewport.scrollWidth / 1.4));
  fit.addEventListener('click', () => setWidth(viewport.classList.contains('fit')
    ? Math.max(detailWidth, viewport.clientWidth * 1.4) : 0));
  viewport.addEventListener('scroll', updatePosition, {passive:true});
  new ResizeObserver(updatePosition).observe(viewport);
  dialog.querySelector('.method-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => {
    if (viewport.contains(video)) {
      stage.append(video);
      video.controls = restoreControls || reducedMotion.matches;
    }
    viewport.replaceChildren();
    keepFigureVisible();
  });
})();

// Keep native scrolling and snapping for both automatic and manual navigation.
const gallery=document.querySelector('#robot-gallery-track');
if(gallery){
  const cards=[...gallery.querySelectorAll('.robot-demo-card')];
  const previous=document.querySelector('#robot-gallery-prev'),next=document.querySelector('#robot-gallery-next');
  const counter=document.querySelector('#robot-gallery-count');
  let visiblePlayers = [];
  const positions=()=>cards.map(card=>card.getBoundingClientRect().left-gallery.getBoundingClientRect().left+gallery.scrollLeft);
  const scrollToCard=target=>gallery.scrollTo({left:target,behavior:reducedMotion.matches?'instant':'smooth'});
  function moveGallery(direction){
    const points=positions(),current=gallery.scrollLeft;
    const target=direction>0?points.find(point=>point>current+3):points.slice().reverse().find(point=>point<current-3);
    scrollToCard(target??(direction>0?gallery.scrollWidth:0));
  }
  function updateGallery(){
    const bounds=gallery.getBoundingClientRect();
    const visible=cards.map((card,index)=>({index,bounds:card.getBoundingClientRect()})).filter(card=>card.bounds.left+card.bounds.width/2>=bounds.left&&card.bounds.left+card.bounds.width/2<=bounds.right);
    visiblePlayers = visible.map(({index}) => cards[index].querySelector('video'));
    if(visible.length){
      const first=String(visible[0].index+1).padStart(2,'0'),last=String(visible.at(-1).index+1).padStart(2,'0');
      const label=`${first===last?first:`${first}–${last}`} / ${String(cards.length).padStart(2,'0')}`;
      if(counter.textContent!==label)counter.textContent=label;
    }
    previous.disabled=gallery.scrollLeft<=2;
    next.disabled=gallery.scrollLeft>=gallery.scrollWidth-gallery.clientWidth-2;
  }
  previous.addEventListener('click',()=>moveGallery(-1));
  next.addEventListener('click',()=>moveGallery(1));
  gallery.addEventListener('keydown',event=>{
    if(event.target!==gallery)return;
    if(event.key==='ArrowLeft'||event.key==='ArrowRight'){event.preventDefault();moveGallery(event.key==='ArrowRight'?1:-1)}
    if(event.key==='Home'||event.key==='End'){event.preventDefault();scrollToCard(event.key==='Home'?0:gallery.scrollWidth)}
  });
  const toggle = document.querySelector('#robot-gallery-auto');
  const progress = toggle.querySelector('circle');
  const dwellMs = 8000;
  let automatic = !reducedMotion.matches;
  let inView = false, hovering = false, touching = false;
  let countdown, scrollTimer, scrollFrame = 0, drag = null;

  function stopCountdown() {
    countdown?.cancel();
    countdown = null;
  }
  function scheduleAdvance() {
    stopCountdown();
    if (!automatic || !inView || document.hidden || hovering || touching || drag ||
        gallery.matches(':focus-visible') || gallery.querySelector('video:focus') ||
        document.fullscreenElement || gallery.scrollWidth <= gallery.clientWidth) return;
    // Give every visible demo its full viewing time, even on a cold cache.
    if (!reducedMotion.matches && visiblePlayers.some(video =>
      !video.error && (video.paused || video.readyState < video.HAVE_FUTURE_DATA)
    )) return;

    // The ring is also the timer, so it always matches the next transition.
    countdown = progress.animate([{strokeDashoffset: 100}, {strokeDashoffset: 0}], dwellMs);
    countdown.onfinish = () => {
      if (next.disabled) {
        // Return directly rather than scrolling backwards through every video.
        gallery.scrollTo({left: 0, behavior: 'instant'});
        if (!reducedMotion.matches) gallery.animate([{opacity: .4}, {opacity: 1}], 320);
      } else {
        moveGallery(1);
      }
    };
  }
  function setAutomatic(enabled) {
    automatic = enabled;
    toggle.classList.toggle('is-paused', !enabled);
    toggle.title = enabled ? 'Pause automatic scrolling' : 'Start automatic scrolling';
    toggle.setAttribute('aria-label', toggle.title);
    counter.setAttribute('aria-live', enabled ? 'off' : 'polite');
    scheduleAdvance();
  }
  toggle.hidden = false;
  setAutomatic(automatic);
  toggle.addEventListener('click', () => setAutomatic(!automatic));
  reducedMotion.addEventListener('change', () => setAutomatic(!reducedMotion.matches));
  new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= .5;
    scheduleAdvance();
  }, {threshold: .5}).observe(gallery);
  document.addEventListener('visibilitychange', scheduleAdvance);
  document.addEventListener('fullscreenchange', scheduleAdvance);
  gallery.addEventListener('pointerenter', event => {
    if (event.pointerType === 'mouse') { hovering = true; stopCountdown(); }
  });
  gallery.addEventListener('pointerleave', event => {
    if (drag && !drag.moved) endDrag(event);
    hovering = false;
    scheduleAdvance();
  });
  gallery.addEventListener('touchstart', () => { touching = true; stopCountdown(); }, {passive: true});
  for (const event of ['touchend', 'touchcancel']) {
    gallery.addEventListener(event, () => { touching = false; scheduleAdvance(); }, {passive: true});
  }
  gallery.addEventListener('focusin', scheduleAdvance);
  gallery.addEventListener('focusout', () => queueMicrotask(scheduleAdvance));
  for (const event of ['playing', 'waiting', 'pause', 'error']) {
    gallery.addEventListener(event, e => {
      if (visiblePlayers.includes(e.target)) scheduleAdvance();
    }, true);
  }
  gallery.addEventListener('scroll', () => {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(() => { updateGallery(); scrollFrame = 0; });
    stopCountdown();
    clearTimeout(scrollTimer);
    scrollTimer = setTimeout(scheduleAdvance, 160);
  }, {passive:true});
  new ResizeObserver(() => { updateGallery(); scheduleAdvance(); }).observe(gallery);
  gallery.addEventListener('pointerdown',event=>{
    if(event.pointerType!=='mouse'||event.button!==0||event.target.closest('a,button,video'))return;
    drag={id:event.pointerId,x:event.clientX,left:gallery.scrollLeft,moved:false};
  });
  gallery.addEventListener('pointermove',event=>{
    if(!drag||event.pointerId!==drag.id)return;
    const distance=event.clientX-drag.x;
    if(!drag.moved&&Math.abs(distance)>5){drag.moved=true;gallery.setPointerCapture(event.pointerId);gallery.classList.add('is-dragging')}
    if(drag.moved){event.preventDefault();gallery.scrollLeft=drag.left-distance}
  });
  function endDrag(event){
    if(!drag||event.pointerId!==drag.id)return;
    const moved=drag.moved;
    drag=null;
    if(gallery.hasPointerCapture(event.pointerId))gallery.releasePointerCapture(event.pointerId);
    gallery.classList.remove('is-dragging');
    if(moved){
      const max=gallery.scrollWidth-gallery.clientWidth;
      const target=positions().map(point=>Math.min(max,point)).reduce((best,point)=>Math.abs(point-gallery.scrollLeft)<Math.abs(best-gallery.scrollLeft)?point:best,0);
      scrollToCard(target);
    }
  }
  gallery.addEventListener('pointerup',endDrag);
  gallery.addEventListener('pointercancel',endDrag);
  gallery.addEventListener('lostpointercapture',endDrag);
  updateGallery();
}
