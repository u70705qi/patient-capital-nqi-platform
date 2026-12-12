export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector('#quick-find');
  if (!root || !data?.items) return;
  const shortcut = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘ K' : 'Ctrl + K';
  const lens = '<svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="7.3"/><path d="m16 16 5 5"/></svg>';
  root.innerHTML = `
    <button type="button" class="qf-open" title="快速查找（${shortcut}）" aria-label="快速查找"
      aria-haspopup="dialog" aria-keyshortcuts="Control+k Meta+k">${lens}</button>
    <dialog aria-label="快速查找">
      <div class="qf-panel">
        <div class="qf-search">${lens}
          <input type="text" role="combobox" placeholder="查找功能、指标、省市或企业编号"
            aria-label="搜索平台" aria-controls="qf-options" aria-autocomplete="list"
            aria-expanded="true" spellcheck="false" autocomplete="off" autofocus>
          <button type="button" class="qf-close" aria-label="关闭查找" title="关闭（Esc）">
            <svg aria-hidden="true" viewBox="0 0 24 24"><path d="m6 6 12 12M18 6 6 18"/></svg>
          </button>
        </div>
        <div id="qf-status" role="status" aria-live="polite"></div>
        <div id="qf-options" role="listbox" aria-labelledby="qf-status"></div>
        <div class="qf-footer"><span>仅在本机查找</span><span>↑ ↓ 选择　回车打开　Esc 关闭</span></div>
      </div>
    </dialog>`;
  const dialog = root.querySelector('dialog'), input = root.querySelector('input');
  const list = root.querySelector('#qf-options'), status = root.querySelector('#qf-status');
  const clean = value => String(value ?? '').normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  const index = data.items.map(item => ({
    item, name: clean(item.title), words: clean([item.group, item.hint, item.keywords])
  }));
  let hits = [], active = -1;

  function select(i, scroll = false) {
    if (i < 0 || i >= hits.length) return;
    list.children[active]?.setAttribute('aria-selected', 'false');
    active = i;
    const row = list.children[i];
    row.setAttribute('aria-selected', 'true');
    input.setAttribute('aria-activedescendant', row.id);
    if (scroll) row.scrollIntoView({block: 'nearest'});
  }
  function choose(i) {
    if (!dialog.open || !hits[i]) return;
    const id = hits[i].item.id;
    dialog.close();
    setTriggerValue('navigate', id);
  }
  function render() {
    const query = clean(input.value);
    const parts = input.value.trim().split(/\s+/).map(clean).filter(Boolean);
    // Prefer complete codes, then titles, then aliases or several search terms.
    const score = ({name, words, item}) => {
      if (!query) return item.featured ? 1 : 0;
      if (name === query) return 6;
      if (name.startsWith(query)) return 5;
      if (name.includes(query)) return 4;
      if (words.includes(query)) return 3;
      return parts.every(p => name.includes(p) || words.includes(p)) ? 2 : 0;
    };
    for (const entry of index) entry.rank = score(entry);
    hits = index.filter(x => x.rank).sort((a, b) => b.rank - a.rank);
    active = -1;
    input.removeAttribute('aria-activedescendant');
    status.textContent = !query ? '常用入口' : hits.length ? '找到 ' + hits.length + ' 项' : '没有匹配的结果';
    list.replaceChildren();
    list.scrollTop = 0;
    if (!hits.length) {
      status.textContent += '，试试“绿色专利”、省市名或脱敏编号。';
      return;
    }
    const rows = document.createDocumentFragment();
    hits.forEach(({item}, i) => {
      const row = document.createElement('div');
      row.id = 'qf-item-' + i;
      row.setAttribute('role', 'option');
      row.dataset.index = i;
      for (const [tag, text] of [['small', item.group], ['b', item.title], ['span', item.hint]]) {
        const field = document.createElement(tag);
        field.textContent = text || '';
        row.append(field);
      }
      rows.append(row);
    });
    list.append(rows);
    select(0);
  }
  function open() {
    if (dialog.open) return;
    input.value = '';
    render();
    dialog.showModal();
    input.focus({preventScroll:true});
  }
  const shortcutKey = e => {
    if (!(e.metaKey || e.ctrlKey) || e.altKey || e.shiftKey || e.key.toLowerCase() !== 'k'
      || e.defaultPrevented || e.isComposing || !root.isConnected || dialog.open) return;
    const target = e.composedPath()[0];
    if (target.isContentEditable || target.matches?.('input,textarea,select,[role="textbox"]')
      || document.querySelector('.st-key-guide_window,dialog[open],[role="dialog"][aria-modal="true"]')) return;
    e.preventDefault();
    open();
  };
  root.querySelector('.qf-open').onclick = open;
  root.querySelector('.qf-close').onclick = () => dialog.close();
  dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
  input.oninput = render;
  input.onkeydown = e => {
    if (e.isComposing || e.keyCode === 229 || !hits.length) return;
    if (e.key === 'Enter') { e.preventDefault(); choose(active); }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      select((active + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % hits.length, true);
    }
  };
  list.onpointermove = e => {
    const row = e.target.closest('[role=option]');
    if (row && e.pointerType === 'mouse' && +row.dataset.index !== active) select(+row.dataset.index);
  };
  list.onclick = e => {
    const row = e.target.closest('[role=option]');
    if (row) choose(+row.dataset.index);
  };
  dialog.onclose = () => {
    if (dialog.open) return;
    input.value = '';
    list.replaceChildren();
    hits = [];
  };
  window.addEventListener('keydown', shortcutKey);
  return () => {
    window.removeEventListener('keydown', shortcutKey);
    if (dialog.open) dialog.close();
    root.replaceChildren();
  };
}
