// Animation check: no car moves backwards, final on-screen order equals the classification, no page errors.
// Usage: node viewer/check_page.js
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1320, height: 900 } });
  const errs = []; p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); }); p.on('pageerror', e => errs.push('PAGEERROR ' + e.message));
  await p.goto('file://' + require('path').resolve(__dirname, '../site/index.html')); await p.waitForTimeout(800);
  const out = await p.evaluate(() => {
    const res = [];
    D.scenarios.forEach((s, k) => {
      loadScenario(k);
      const flags = []; let last = '';
      let maxJump = 0, prev = null, back = 0;
      for (let t = 0; t <= TEND; t += 2) {
        const f = flagAt(t)[0]; if (f !== last) { flags.push([Math.round(t), f]); last = f; }
        const st = CARS.map(c => carState(c, t));
        if (prev) st.forEach((x, i) => { if (!x.out && !x.done && !prev[i].out && !prev[i].done) { const d = x.prog - prev[i].prog; if (d < -1e-6) back++; maxJump = Math.max(maxJump, d); } });
        prev = st;
      }
      // final order from the animation must equal the classification
      const end = ranking(TEND).map(e => e.c.i);
      res.push({ id: s.id, flags, backwards: back, maxStepLaps: +maxJump.toFixed(4), orderOK: JSON.stringify(end) === JSON.stringify(s.order) });
    });
    return res;
  });
  console.log(JSON.stringify(out, null, 0)); console.log(JSON.stringify(errs));
  await b.close();
})();
