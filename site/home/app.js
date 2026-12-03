(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const R = window.RESULTS || {};
  const F = window.FACTS || {};

  window.fillV();

  // reveal on scroll; reduced motion or no IntersectionObserver shows everything at once
  document.documentElement.classList.add('is-in');
  const rv = document.querySelectorAll('[data-rv]');
  if (reduced || !('IntersectionObserver' in window)) {
    rv.forEach((el) => el.classList.add('is-in'));
  } else {
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); }
      }
    }, { rootMargin: '0px 0px -8% 0px' });
    rv.forEach((el) => io.observe(el));
  }

  // copy buttons
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const text = document.getElementById(b.dataset.copy).innerText;
    try {
      await navigator.clipboard.writeText(text);
      const old = b.textContent; b.textContent = 'copied';
      setTimeout(() => { b.textContent = old; }, 1200);
    } catch (err) { b.textContent = 'select and copy'; }
  }));

  // author block from CITE (generated from CITATION.cff; same list and affiliations as the arXiv version)
  const authorsEl = document.getElementById('authors');
  if (authorsEl && window.CITE && window.CITE.affiliations) {
    const units = [];
    for (const a of window.CITE.affiliations) if (!units.includes(a.affiliation)) units.push(a.affiliation);
    const sup = (i) => `<sup>${i}</sup>`;
    const names = window.CITE.affiliations.map((a) => {
      const i = units.indexOf(a.affiliation) + 1;
      const star = a.name === window.CITE.corresponding.name ? '<sup>*</sup>' : '';
      return `<span class="authors__name">${a.name}${sup(i)}${star}</span>`;
    });
    const units_html = units.map((u, i) => `<li>${u}</li>`).join('');
    authorsEl.innerHTML =
      `<p class="authors__list">${names.join(' ')}</p>` +
      `<ol class="authors__units" start="1">${units_html}</ol>` +
      `<p class="authors__corr">* Corresponding author: ${window.CITE.corresponding.email}</p>`;
  }

  // BibTeX from CITE (generated from CITATION.cff)
  if (window.CITE) document.getElementById('bibtex-code').textContent = window.CITE.bibtex;

  // main chart: colour drift (lower is better), Self-Forcing 240 s
  const chart = document.getElementById('chart-sf240');
  const sf = R.sf240;
  if (chart && sf) {
    const max = Math.max(...sf.rows.map((r) => r.dE)) * 1.08;
    for (const r of sf.rows) {
      const row = document.createElement('div');
      row.className = 'bar' + (r.ours ? ' bar--ours' : '');
      row.innerHTML =
        `<span class="bar__label"></span>` +
        `<span class="bar__track"><span class="bar__fill" style="width:${(100 * r.dE / max).toFixed(2)}%"></span></span>` +
        `<span class="bar__val">${r.dE.toFixed(2)}</span>`;
      row.querySelector('.bar__label').textContent = r.label;
      chart.append(row);
    }
  }

  // full tables
  const host = document.getElementById('tables');
  const cols = {
    full: [['dE', 'ΔE ↓', 2], ['dyn', 'Dyn ↑', 1], ['imgDrop', 'Img drop ↓', 2], ['imaging', 'Imaging ↑', 2],
           ['subject', 'Subject ↑', 2], ['anchoring', 'Anchoring', 2]],
    short: [['dE', 'ΔE ↓', 2], ['dyn', 'Dyn ↑', 1]],
  };
  if (host) {
    for (const key of ['sf240', 'cf240', 'sf60', 'cf60', 'll']) {
      const t = R[key];
      if (!t) continue;
      const set = key === 'll' ? cols.short : cols.full;
      const tbl = document.createElement('table');
      const head = `<thead><tr><th scope="col">Method</th>${set.map(([, l]) => `<th scope="col">${l}</th>`).join('')}</tr></thead>`;
      const body = t.rows.map((r) =>
        `<tr${r.ours ? ' class="ours"' : ''}><td></td>${set.map(([k, , d]) =>
          `<td>${r[k] === undefined ? '—' : Number(r[k]).toFixed(d)}</td>`).join('')}</tr>`).join('');
      tbl.innerHTML = `<caption>${t.title} · n = ${t.n}</caption>${head}<tbody>${body}</tbody>`;
      tbl.querySelectorAll('tbody tr').forEach((tr, i) => { tr.firstElementChild.textContent = t.rows[i].label; });
      const wrap = document.createElement('div');
      wrap.className = 'tbl';
      wrap.append(tbl);
      host.append(wrap);
    }
  }
  void F;
})();
