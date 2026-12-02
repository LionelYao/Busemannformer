/* Standalone geometry illustration. No dependencies or network requests. */
(() => {
  'use strict';
  if (customElements.get('hsa-explorer')) return;

  const KEYS = [
    { id: 'k1', label: 'k₁', x: 0.39, y: -0.08, color: '#be6a15' },
    { id: 'k2', label: 'k₂', x: 0.72, y: 0.17, color: '#164eb8' },
    { id: 'k3', label: 'k₃', x: -0.34, y: 0.36, color: '#6b7c95' },
  ];
  const dot = (a) => a.x * a.x + a.y * a.y;
  const squaredGap = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
  const distance = (q, k) => Math.acosh(Math.max(1,
    1 + (2 * squaredGap(q, k)) / ((1 - dot(q)) * (1 - dot(k)))));
  const busemann = (v, k) => Math.log(squaredGap(k, v) / (1 - dot(k)));
  const softmax = (scores) => {
    const largest = Math.max(...scores);
    const values = scores.map((score) => Math.exp(score - largest));
    const total = values.reduce((sum, value) => sum + value, 0);
    return values.map((value) => value / total);
  };
  const distanceCircle = (q, d) => {
    const t = Math.tanh(d / 2);
    const denominator = 1 - t * t * dot(q);
    const factor = (1 - t * t) / denominator;
    return { x: q.x * factor, y: q.y * factor,
      r: ((1 - dot(q)) * t) / denominator };
  };
  const horocircle = (v, b) => {
    const e = Math.exp(b);
    return { x: v.x / (1 + e), y: v.y / (1 + e), r: e / (1 + e) };
  };
  const project = (p) => ({ x: 159 + p.x * 116, y: 145 - p.y * 116 });

  class HsaExplorer extends HTMLElement {
    constructor() {
      super();
      this.attachShadow({ mode: 'open' });
      this.mode = 'hsa';
      this.angle = 15;
      this.initialized = false;
    }

    connectedCallback() {
      if (this.initialized) return;
      this.initialized = true;
      this.shadowRoot.innerHTML = `
        <style>
          :host { display:block; color:#142a46; font-family:ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
          * { box-sizing:border-box; }
          .explorer { background:#f8fafd; border:1px solid #d9e3ef; border-radius:15px; padding:20px 25px 15px; }
          .eyebrow { margin:0; font-size:13px; line-height:1.5; font-weight:650; letter-spacing:.1em; text-transform:uppercase; color:#576c86; }
          .layout { display:grid; grid-template-columns:minmax(0,1fr) minmax(240px,1fr); align-items:center; gap:28px; }
          .diagram { margin:0; min-width:0; }
          svg { display:block; width:100%; height:300px; overflow:visible; }
          .controls { min-width:0; padding:8px 0; }
          .toggle { display:inline-flex; padding:3px; gap:3px; background:#eaf0f8; border:1px solid #d8e2ee; border-radius:7px; }
          button { appearance:none; border:0; border-radius:4px; background:transparent; padding:7px 17px; font-family:inherit; font-size:14px; line-height:1.4; font-weight:600; color:#455e7d; cursor:pointer; }
          button[aria-pressed="true"] { color:#164eb8; background:#fff; box-shadow:0 1px 3px #142a4615; }
          button:focus-visible, input:focus-visible { outline:2px solid #164eb8; outline-offset:4px; }
          .direction { display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin:17px 0 5px; font-size:14px; font-weight:550; }
          #angle-value { color:#164eb8; font-variant-numeric:tabular-nums; }
          input[type="range"] { display:block; width:100%; height:18px; margin:0; accent-color:#164eb8; cursor:pointer; }
          .score-heading { display:flex; align-items:center; justify-content:space-between; gap:10px; margin:14px 0 9px; font-size:13px; color:#526986; }
          #formula { color:#142a46; font-family:ui-serif,Georgia,serif; font-size:16px; }
          .weights { display:grid; gap:8px; }
          .weight { display:grid; grid-template-columns:25px minmax(0,1fr) 49px; align-items:center; gap:9px; font-size:14px; }
          .key-label { font-weight:650; }
          .track { height:7px; border-radius:2px; overflow:hidden; background:#e4ebf4; }
          .fill { height:100%; width:0; border-radius:2px; transition:width .18s ease; }
          .percent { text-align:right; font-size:14px; font-variant-numeric:tabular-nums; color:#425b79; }
          .explanation { min-height:63px; margin:14px 0 0; font-size:14px; line-height:1.5; color:#526986; }
          .explanation strong { font-weight:650; color:#142a46; }
          .footer { border-top:1px solid #e2e9f2; padding-top:10px; display:flex; justify-content:space-between; gap:7px 20px; flex-wrap:wrap; font-size:13px; line-height:1.5; color:#61758e; }
          .sr-only { position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0; }
          @media (max-width:620px) {
            .explorer { padding:17px 18px 13px; }
            .layout { grid-template-columns:1fr; gap:0; }
            svg { height:244px; }
            .controls { padding:0 0 13px; }
            .explanation { min-height:0; }
          }
          @media (prefers-reduced-motion:reduce) { .fill { transition:none; } }
        </style>
        <section class="explorer" aria-label="Interactive comparison of distance and horospherical attention">
          <p class="eyebrow">One query. Three fixed keys.</p>
          <div class="layout">
            <figure class="diagram">
              <svg viewBox="0 0 330 285" role="img" aria-labelledby="diagram-title diagram-description">
                <title id="diagram-title">Horospherical attention in the Poincaré disk</title>
                <desc id="diagram-description"></desc>
                <defs><clipPath id="disk-clip"><circle cx="159" cy="145" r="116"/></clipPath></defs>
                <circle cx="159" cy="145" r="116" fill="#fff" stroke="#a5b8d0" stroke-width="1.2"/>
                <g id="contours" clip-path="url(#disk-clip)" fill="none" stroke-width="1.3"></g>
                <line id="ray" x1="159" y1="145" stroke="#91a7c5" stroke-width="1.2" stroke-dasharray="3 4"/>
                <circle cx="159" cy="145" r="2.4" fill="#a2b4cc"/>
                <g id="key-points"></g>
                <circle id="query" r="5.2" fill="#142a46" stroke="#fff" stroke-width="1.8"/>
                <text id="query-label" fill="#142a46" font-size="14" font-weight="650">q</text>
                <g id="boundary-point">
                  <circle id="boundary" r="4.5" fill="#fff" stroke="#142a46" stroke-width="1.6"/>
                  <text id="boundary-label" fill="#142a46" font-size="14" font-style="italic">v</text>
                </g>
                <text x="159" y="280" text-anchor="middle" fill="#61758e" font-size="13">Unit Poincaré disk · query radius 0.50</text>
              </svg>
            </figure>
            <div class="controls">
              <div class="toggle" role="group" aria-label="Attention scoring rule">
                <button type="button" data-mode="distance" aria-pressed="false">Distance</button>
                <button type="button" data-mode="hsa" aria-pressed="true">HSA</button>
              </div>
              <div class="direction"><label for="query-angle">Query direction</label><output id="angle-value" for="query-angle">15°</output></div>
              <input id="query-angle" type="range" min="-35" max="65" step="1" value="15" aria-describedby="angle-help">
              <span id="angle-help" class="sr-only">Rotate the query and its boundary direction between minus 35 and 65 degrees. The three keys stay fixed.</span>
              <div class="score-heading"><span>Attention weight · τ = 1</span><span id="formula">s = −Bᵥ(k)</span></div>
              <div class="weights" aria-label="Normalized attention weights">
                ${KEYS.map((k) => `<div class="weight" id="row-${k.id}"><span class="key-label" style="color:${k.color}">${k.label}</span><div class="track" aria-hidden="true"><div class="fill" id="bar-${k.id}" style="background:${k.color}"></div></div><span class="percent" id="weight-${k.id}"></span></div>`).join('')}
              </div>
              <p class="explanation" id="explanation"></p>
              <div id="announcement" class="sr-only" role="status" aria-live="polite" aria-atomic="true"></div>
            </div>
          </div>
          <div class="footer"><span id="contour-caption">Curves: equal Busemann score through k₁ and k₂.</span><span>Illustrative geometry · not a benchmark</span></div>
        </section>`;

      this.shadowRoot.querySelectorAll('[data-mode]').forEach((button) => {
        button.addEventListener('click', () => {
          this.mode = button.dataset.mode;
          this.update(true);
        });
      });
      const slider = this.shadowRoot.getElementById('query-angle');
      slider.addEventListener('input', () => {
        this.angle = Number(slider.value);
        this.update(false);
      });
      slider.addEventListener('change', () => this.update(true));
      this.update(false);
    }

    update(announce) {
      const root = this.shadowRoot;
      const rad = (this.angle * Math.PI) / 180;
      const v = { x: Math.cos(rad), y: Math.sin(rad) };
      const q = { x: v.x * 0.5, y: v.y * 0.5 };
      const directional = this.mode === 'hsa';
      const scores = KEYS.map((k) => directional ? -busemann(v, k) : -distance(q, k));
      const weights = softmax(scores);
      const winner = weights.indexOf(Math.max(...weights));
      const winnerKey = KEYS[winner];
      const qp = project(q);
      const vp = project(v);
      const setAttributes = (id, values) => {
        const element = root.getElementById(id);
        Object.entries(values).forEach(([key, value]) => element.setAttribute(key, String(value)));
      };
      setAttributes('query', { cx: qp.x, cy: qp.y });
      setAttributes('query-label', { x: qp.x - 18, y: qp.y - 10 });
      setAttributes('ray', { x2: vp.x, y2: vp.y });
      setAttributes('boundary', { cx: vp.x, cy: vp.y });
      setAttributes('boundary-label', { x: vp.x + v.x * 13 - 3, y: vp.y - v.y * 13 + 4 });
      root.getElementById('angle-value').textContent = `${this.angle}°`;
      root.getElementById('query-angle').setAttribute('aria-valuetext', `${this.angle} degrees`);
      root.querySelectorAll('[data-mode]').forEach((button) => {
        button.setAttribute('aria-pressed', String(button.dataset.mode === this.mode));
      });
      root.getElementById('formula').textContent = directional ? 's = −Bᵥ(k)' : 's = −d(q, k)';
      root.getElementById('diagram-title').textContent = directional
        ? 'Horospherical attention in the Poincaré disk' : 'Distance attention in the Poincaré disk';

      root.getElementById('contours').innerHTML = KEYS.slice(0, 2).map((k) => {
        const circle = directional ? horocircle(v, busemann(v, k)) : distanceCircle(q, distance(q, k));
        const center = project(circle);
        return `<circle cx="${center.x}" cy="${center.y}" r="${circle.r * 116}" stroke="${k.color}" stroke-opacity=".55"/>`;
      }).join('');
      root.getElementById('key-points').innerHTML = KEYS.map((k, index) => {
        const p = project(k);
        const labelX = p.x + (index === 2 ? -23 : 10);
        const labelY = p.y + (index === 0 ? 17 : -7);
        return `<circle cx="${p.x}" cy="${p.y}" r="${index === winner ? 5.5 : 4.2}" fill="${k.color}" stroke="#fff" stroke-width="1.5"/><text x="${labelX}" y="${labelY}" fill="${k.color}" font-size="14" font-weight="650">${k.label}</text>`;
      }).join('');

      KEYS.forEach((k, index) => {
        const percentage = `${(weights[index] * 100).toFixed(1)}%`;
        root.getElementById(`bar-${k.id}`).style.width = percentage;
        root.getElementById(`weight-${k.id}`).textContent = percentage;
      });
      root.getElementById('explanation').innerHTML = `<strong>${winnerKey.label} receives the most weight.</strong> ${directional
        ? 'HSA scores keys toward the shared boundary direction v, instead of by their distance to q.'
        : 'Distance attention favors the key nearest to q in the hyperbolic metric.'}`;
      root.getElementById('contour-caption').textContent = directional
        ? 'Curves: equal Busemann score through k₁ and k₂.'
        : 'Curves: equal distance from q, through k₁ and k₂.';
      const description = `${directional ? 'HSA' : 'Distance'} scoring at ${this.angle} degrees. ${KEYS.map((k, i) => `${k.label}: ${(weights[i] * 100).toFixed(1)} percent`).join('; ')}. ${winnerKey.label} has the highest weight. ${directional ? 'The two horocircles touch the boundary at v.' : 'The two contours are hyperbolic circles centered at q.'}`;
      root.getElementById('diagram-description').textContent = description;
      if (announce) root.getElementById('announcement').textContent = description;
    }
  }

  customElements.define('hsa-explorer', HsaExplorer);
})();
