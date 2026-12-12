export default function({ parentElement, data, setTriggerValue }) {
  const chart = parentElement.querySelector('#quadrant-chart');
  if (!chart || !data?.points?.length) return;
  chart.replaceChildren();
  const add = (parent, tag, cls, text) => {
    const el = document.createElement(tag);
    el.className = cls;
    if (text) el.textContent = text;
    parent.append(el);
    return el;
  };
  const grid = add(chart, 'div', 'q-grid');
  grid.setAttribute('role', 'group');
  grid.setAttribute('aria-label', '企业散点图。用方向键切换企业，按回车查看诊断，也可用上方查找企业。');
  add(grid, 'span', 'q-axis held', '有\n长期持股');
  add(grid, 'span', 'q-axis absent', '未见\n长期持股');
  add(grid, 'span', 'q-axis low', '长期表述得分较低');
  add(grid, 'span', 'q-axis high', '得分较高');
  data.groups.forEach((group, i) => {
    const label = add(grid, 'span', 'q-summary');
    label.style.left = i < 2 ? '62%' : '2%';
    label.style[i % 2 ? 'bottom' : 'top'] = '2%';
    label.setAttribute('aria-label', group.label + '，' + group.count + ' 家，占 ' + group.share);
    add(label, 'b', '', group.count + ' 家').style.color = group.color;
    add(label, 'span', '', group.share);
  });
  const tip = add(chart, 'div', 'q-tip');
  tip.hidden = true;
  tip.setAttribute('aria-hidden','true');
  let active = 0;
  let chosen = false;
  // Keep one tab stop for the whole plot, even for years with 500+ companies.
  const buttons = data.points.map((p, index) => {
    const group = data.groups[p.group];
    const dot = add(grid, 'button', group.muted ? 'q-dot muted' : 'q-dot');
    dot.type = 'button';
    dot.tabIndex = index ? -1 : 0;
    dot.style.left = p.x + '%';
    dot.style.top = (100 - p.y / 108 * 100) + '%';
    dot.style.setProperty('--tone', group.color);
    const details = [p.anon_code + ' · ' + p.province + ' · ' + p.sector_name,
      '长期表述 ' + p.text_display_pct, p.holding, 'NQI ' + p.nqi_pct + '　TFP ' + p.tfp_pct];
    dot.setAttribute('aria-label', '查看企业诊断，' + details.join('，'));
    const show = () => {
      tip.replaceChildren();
      details.forEach((line,i) => add(tip, i ? 'div' : 'b', '', line));
      tip.hidden = false;
      const x = grid.offsetLeft + dot.offsetLeft;
      const y = grid.offsetTop + dot.offsetTop;
      const left = Math.min(x - tip.offsetWidth/2, chart.clientWidth - tip.offsetWidth - 2);
      tip.style.left = Math.max(2, left) + 'px';
      tip.style.top = (y < tip.offsetHeight + 16 ? y + 13 : y - tip.offsetHeight - 13) + 'px';
    };
    dot.onfocus = () => {
      buttons[active].tabIndex = -1;
      active = index;
      dot.tabIndex = 0;
      show();
    };
    dot.onpointerenter = show;
    dot.onpointerleave = dot.onblur = () => { tip.hidden = true; };
    dot.onclick = () => {
      if (chosen) return;
      chosen = true;
      dot.classList.add('chosen');
      tip.hidden = true;
      setTriggerValue('firm', p.anon_code);
    };
    return dot;
  });
  grid.onkeydown = (e) => {
    if (e.key === 'Escape') { tip.hidden = true; return; }
    const dirs = { ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1] };
    const dir = dirs[e.key];
    if (!dir || e.altKey || e.metaKey || e.ctrlKey) return;
    e.preventDefault();
    const here = buttons[active];
    let distance = Infinity, next = here;
    for (const candidate of buttons) {
      const dx = candidate.offsetLeft - here.offsetLeft;
      const dy = candidate.offsetTop - here.offsetTop;
      const along = dx * dir[0] + dy * dir[1];
      const across = Math.abs(dy * dir[0] - dx * dir[1]);
      if (along <= 0 || (dir[0] && across)) continue;
      const cost = along + across * 2;
      if (cost < distance) { distance = cost; next = candidate; }
    }
    next.focus({preventScroll:true});
  };
}
