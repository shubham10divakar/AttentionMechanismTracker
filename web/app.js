// Runs on the mechanism list and on every guide page.
{
const $ = (i) => document.getElementById(i);
// A mechanism whose paper is on the timeline shares the timeline's read mark ("atl-read-v1").
const load = (k) => { try { return JSON.parse(localStorage.getItem(k) || '{}'); } catch (e) { return {}; } };
const slot = (el) => (el.dataset.tl ? ['atl-read-v1', el.dataset.tl] : ['atm-read-v1', el.dataset.slug]);
const isRead = (el) => { const [k, id] = slot(el); return !!load(k)[id]; };
const setRead = (el, on) => {
  const [k, id] = slot(el), all = load(k);
  if (on) all[id] = true; else delete all[id];
  try { localStorage.setItem(k, JSON.stringify(all)); } catch (e) { /* private window: the mark is not kept */ }
};

window.renderMath = () => document.querySelectorAll('.m,.M').forEach((el) => {
  if (!el.dataset.tex) el.dataset.tex = el.textContent;
  window.katex.render(el.dataset.tex, el, { displayMode: el.classList.contains('M'), throwOnError: false });
});

const mark = $('mark');
if (mark) {
  const show = () => { const r = isRead(mark); mark.setAttribute('aria-pressed', r); mark.textContent = r ? 'Read ✓' : 'Mark as read'; };
  mark.onclick = () => { setRead(mark, !isRead(mark)); show(); };
  show();
}

if ($('q')) {
  const cards = [...document.querySelectorAll('.mech')], rows = [...document.querySelectorAll('#five tbody tr')];
  const url = new URLSearchParams(location.search);
  const state = { dom: url.get('domain') || '', core: url.get('core') || '', view: url.get('view') === 'five' ? 'five' : 'cards' };
  $('q').value = url.get('q') || '';
  const paint = () => {
    const q = $('q').value.trim().toLowerCase(), unread = $('unread').checked;
    let n = 0;
    const show = (el) => (!state.dom || el.dataset.dom === state.dom) && (!state.core || el.dataset.core === state.core)
      && (!q || el.dataset.find.includes(q)) && (!unread || !isRead(el));
    cards.forEach((c, i) => {
      const on = show(c);
      c.hidden = !on; rows[i].hidden = !on; n += on;
      c.classList.toggle('read', isRead(c));
    });
    document.querySelectorAll('.fam,.dom').forEach((g) => { g.hidden = !g.querySelector('.mech:not([hidden])'); });
    $('cards').hidden = state.view !== 'cards'; $('five').hidden = state.view !== 'five' || !n;
    $('none').hidden = n > 0;
    $('count').textContent = `${n} of ${cards.length} mechanisms`;
    document.querySelectorAll('[data-set]').forEach((b) => b.setAttribute('aria-pressed', state[b.dataset.set] === b.dataset.v));
    const p = new URLSearchParams();
    if (state.dom) p.set('domain', state.dom);
    if (state.core) p.set('core', state.core);
    if (state.view === 'five') p.set('view', 'five');
    if (q) p.set('q', q);
    history.replaceState(null, '', location.pathname + (p.size ? `?${p}` : '') + location.hash);
  };
  document.querySelectorAll('[data-set]').forEach((b) => {
    b.onclick = () => { const { set, v } = b.dataset; state[set] = state[set] === v && set !== 'view' ? '' : v; paint(); };
  });
  $('q').oninput = paint; $('unread').onchange = paint;
  window.addEventListener('pageshow', paint);
  paint();
}
}
