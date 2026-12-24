(() => {
  const figure = document.querySelector('#manipv2-comparison');
  const chart = figure.querySelector('.manipv2-charts');
  const body = figure.querySelector('#manipv2-scores').tBodies[0];
  const tasks = [...body.rows].map(row => {
    const [name, baseline, model] = row.cells;
    const pi = Number(baseline.textContent);
    const wm = Number(model.textContent);
    return {row, label: row.dataset.short || name.textContent, pi, wm, delta: wm - pi};
  }).sort((a, b) => b.delta - a.delta);

  // Both panels use the same zero baseline, tick interval and score scale.
  const peak = Math.max(...tasks.map(t => Math.max(t.wm, t.pi)));
  const step = 20;
  const ceiling = Math.max(step, Math.ceil(peak / step) * step);
  chart.style.setProperty('--tick-spacing', (100 * step / ceiling) + '%');

  function add(parent, tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }

  function bar(lanes, model, score) {
    const strip = add(lanes, 'div', 'manipv2-bar manipv2-' + model);
    add(strip, 'i', 'manipv2-fill').style.width = (100 * score / ceiling) + '%';
    add(strip, 'span', 'manipv2-value', score);
  }

  const half = Math.ceil(tasks.length / 2);
  const index = n => String(n).padStart(2, '0');
  for (let start = 0; start < tasks.length; start += half) {
    const group = tasks.slice(start, start + half);
    const panel = add(chart, 'div', 'manipv2-panel');
    const axis = add(panel, 'div', 'manipv2-axis');
    add(axis, 'span', 'manipv2-range', 'Tasks ' + index(start + 1) + '–' + index(start + group.length));
    const ticks = add(axis, 'div', 'manipv2-ticks');
    for (let tick = 0; tick <= ceiling; tick += step) add(ticks, 'span', '', tick);

    for (const task of group) {
      const row = add(panel, 'div', 'manipv2-task');
      add(row, 'span', 'manipv2-name', task.label);
      const lanes = add(row, 'div', 'manipv2-lanes');
      bar(lanes, 'wm', task.wm);
      bar(lanes, 'pi', task.pi);
      body.append(task.row);
    }
  }

  const mean = key => (tasks.reduce((sum, task) => sum + task[key], 0) / tasks.length).toFixed(2);
  figure.querySelector('[data-mean-model]').textContent = mean('wm');
  figure.querySelector('[data-mean-base]').textContent = mean('pi');
  figure.querySelector('[data-wins]').textContent = tasks.filter(t => t.delta > 0).length + ' of ' + tasks.length + ' tasks';

  // Retain the full task names and scores for screen readers and as a no-script fallback.
  figure.querySelector('.manipv2-data').classList.add('visually-hidden');
})();
