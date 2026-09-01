const D = window.__DATA__;
const NS = "http://www.w3.org/2000/svg";
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const el = (t, a = {}) => { const n = document.createElementNS(NS, t);
  for (const k in a) n.setAttribute(k, a[k]); return n; };
const fmt = n => n.toLocaleString("en-US");
const pct = n => Number(n).toFixed(1) + "%";
const tip = document.getElementById("tip");

function showTip(evt, html) {
  tip.innerHTML = html; tip.classList.add("on");
  const r = tip.getBoundingClientRect();
  let x = evt.clientX + 14, y = evt.clientY - r.height - 12;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - 14;
  if (y < 8) y = evt.clientY + 18;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => tip.classList.remove("on");

/* Shared frame: axes, grid, labels. Grid and axes stay recessive so the data
   reads first. */
function frame(mount, { w = 860, h = 340, ml = 52, mr = 22, mt = 14, mb = 40 } = {}) {
  const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h,
    role: "img", style: "min-width:560px" });
  mount.innerHTML = ""; mount.appendChild(svg);
  return { svg, w, h, ml, mr, mt, mb, iw: w - ml - mr, ih: h - mt - mb };
}
function yAxis(f, min, max, ticks, fmtT = v => v) {
  const { svg, ml, mt, ih, iw } = f;
  for (const t of ticks) {
    const y = mt + ih - (t - min) / (max - min) * ih;
    svg.appendChild(el("line", { x1: ml, x2: ml + iw, y1: y, y2: y,
      stroke: css("--rule"), "stroke-width": 1 }));
    const tx = el("text", { x: ml - 10, y: y + 4, "text-anchor": "end",
      fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
    tx.textContent = fmtT(t); svg.appendChild(tx);
  }
}
function xLabels(f, items, xOf) {
  const { svg, mt, ih } = f;
  items.forEach((it, i) => {
    const tx = el("text", { x: xOf(i), y: mt + ih + 22, "text-anchor": "middle",
      fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
    tx.textContent = it; svg.appendChild(tx);
  });
}
const path = (pts, close) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1)
  + " " + p[1].toFixed(1)).join(" ") + (close || "");

/* ---------- 1. pass rate vs contract size ---------- */
function chartSize() {
  const f = frame(document.getElementById("c-size"), { h: 360, mb: 46 });
  const S = D.size_sweep, oosMap = Object.fromEntries(D.oos_size.map(o => [o.n, o]));
  const max = 50, min = 0, ticks = [0, 10, 20, 30, 40, 50];
  yAxis(f, min, max, ticks, v => v + "%");
  const xOf = i => f.ml + (S.length === 1 ? f.iw / 2 : i * f.iw / (S.length - 1));
  const yOf = v => f.mt + f.ih - (v - min) / (max - min) * f.ih;
  xLabels(f, S.map(s => s.n), xOf);
  const xl = el("text", { x: f.ml + f.iw / 2, y: f.h - 4, "text-anchor": "middle",
    fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
  xl.textContent = "MNQ 手数"; f.svg.appendChild(xl);

  // in-sample area + line
  const isPts = S.map((s, i) => [xOf(i), yOf(s.pass)]);
  f.svg.appendChild(el("path", { d: path(isPts) + ` L ${xOf(S.length - 1)} ${yOf(0)} L ${xOf(0)} ${yOf(0)} Z`,
    fill: css("--s1-soft"), stroke: "none" }));
  f.svg.appendChild(el("path", { d: path(isPts), fill: "none", stroke: css("--s1"),
    "stroke-width": 2, "stroke-linejoin": "round" }));
  // null (dashed)
  const nullPts = S.map((s, i) => {
    const o = oosMap[s.n]; return o ? [xOf(i), yOf(o.null)] : null; }).filter(Boolean);
  const nullIdx = S.map((s, i) => oosMap[s.n] ? i : -1).filter(i => i >= 0);
  f.svg.appendChild(el("path", { d: path(nullIdx.map((i, k) => [xOf(i), yOf(D.oos_size[k].null)])),
    fill: "none", stroke: css("--s4"), "stroke-width": 2, "stroke-dasharray": "5 4" }));
  // OOS line
  f.svg.appendChild(el("path", { d: path(nullIdx.map((i, k) => [xOf(i), yOf(D.oos_size[k].pass)])),
    fill: "none", stroke: css("--s3"), "stroke-width": 2, "stroke-linejoin": "round" }));

  S.forEach((s, i) => {
    const o = oosMap[s.n];
    f.svg.appendChild(el("circle", { cx: xOf(i), cy: yOf(s.pass), r: 4.5,
      fill: css("--s1"), stroke: css("--surface"), "stroke-width": 2 }));
    if (o) {
      f.svg.appendChild(el("circle", { cx: xOf(i), cy: yOf(o.pass), r: 4.5,
        fill: css("--s3"), stroke: css("--surface"), "stroke-width": 2 }));
    }
    const hit = el("rect", { x: xOf(i) - 22, y: f.mt, width: 44, height: f.ih,
      fill: "transparent", style: "cursor:pointer" });
    hit.addEventListener("mousemove", e => showTip(e,
      `<b>${s.n} 手 MNQ</b><br>样本内 ${s.pass}%　中位 ${s.days} 天` +
      (o ? `<br>样本外 ${o.pass}%　对照 ${o.null}%` : "") +
      `<br>爆仓 ${s.mll}%　超时 ${s.timeout}%`));
    hit.addEventListener("mouseleave", hideTip);
    f.svg.appendChild(hit);
  });
  // peak marker
  const pk = S.reduce((a, b, i) => b.pass > S[a].pass ? i : a, 0);
  const lab = el("text", { x: xOf(pk), y: yOf(S[pk].pass) - 14, "text-anchor": "middle",
    fill: css("--ink"), "font-size": 12.5, "font-weight": 600,
    "font-family": css("--mono") });
  lab.textContent = S[pk].pass + "%"; f.svg.appendChild(lab);
}

/* ---------- 2. search width -> OOS pass rate ---------- */
function chartSearch() {
  const rows = D.search_width;
  const f = frame(document.getElementById("c-search"),
    { h: 216, ml: 210, mr: 66, mt: 10, mb: 34 });
  const max = 45;
  const bh = 30, gap = (f.ih - rows.length * bh) / (rows.length - 1 || 1);
  rows.forEach((r, i) => {
    const y = f.mt + i * (bh + gap);
    const wpx = r.oos / max * f.iw;
    const isBest = r.k === 7;
    const g = el("g");
    g.appendChild(el("rect", { x: f.ml, y, width: Math.max(wpx, 2), height: bh,
      rx: 4, fill: isBest ? css("--s1") : css("--s2") }));
    const t1 = el("text", { x: f.ml - 14, y: y + bh / 2 + 1, "text-anchor": "end",
      fill: css("--ink"), "font-size": 13 });
    t1.textContent = r.label; g.appendChild(t1);
    const t2 = el("text", { x: f.ml - 14, y: y + bh / 2 + 15, "text-anchor": "end",
      fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
    t2.textContent = r.k + " 组候选"; g.appendChild(t2);
    const v = el("text", { x: f.ml + wpx + 10, y: y + bh / 2 + 5,
      fill: css("--ink"), "font-size": 13.5, "font-weight": 600,
      "font-family": css("--mono") });
    v.textContent = r.oos + "%"; g.appendChild(v);
    g.addEventListener("mousemove", e => showTip(e,
      `<b>${r.k} 组候选</b><br>样本外通过率 ${r.oos}%`));
    g.addEventListener("mouseleave", hideTip);
    f.svg.appendChild(g);
  });
  const base = el("line", { x1: f.ml, x2: f.ml, y1: f.mt, y2: f.mt + f.ih,
    stroke: css("--rule-2"), "stroke-width": 1 });
  f.svg.appendChild(base);
}

/* ---------- 3. equity curves ---------- */
function chartEquity() {
  const f = frame(document.getElementById("c-eq"), { h: 330, ml: 62, mb: 38 });
  const A = D.is_curve, B = D.oos_curve;
  const t = s => new Date(s + "T00:00:00Z").getTime();
  const t0 = Math.min(t(A[0].d), t(B[0].d)), t1 = Math.max(t(A.at(-1).d), t(B.at(-1).d));
  const lo = Math.min(0, ...A.map(p => p.e), ...B.map(p => p.e));
  const hi = Math.max(...A.map(p => p.e), ...B.map(p => p.e));
  const pad = (hi - lo) * 0.08;
  const yMin = lo - pad, yMax = hi + pad;
  const step = 5000, ticks = [];
  for (let v = Math.ceil(yMin / step) * step; v <= yMax; v += step) ticks.push(v);
  yAxis(f, yMin, yMax, ticks, v => "$" + (v / 1000) + "k");
  const xOf = d => f.ml + (t(d) - t0) / (t1 - t0) * f.iw;
  const yOf = v => f.mt + f.ih - (v - yMin) / (yMax - yMin) * f.ih;
  // zero line
  f.svg.appendChild(el("line", { x1: f.ml, x2: f.ml + f.iw, y1: yOf(0), y2: yOf(0),
    stroke: css("--rule-2"), "stroke-width": 1 }));
  const years = [2016, 2018, 2020, 2022, 2024, 2026];
  years.forEach(y => {
    const x = xOf(y + "-01-01");
    if (x < f.ml - 2 || x > f.ml + f.iw + 2) return;
    const tx = el("text", { x, y: f.mt + f.ih + 22, "text-anchor": "middle",
      fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
    tx.textContent = y; f.svg.appendChild(tx);
  });
  const draw = (pts, color, wdt) => f.svg.appendChild(el("path", {
    d: path(pts.map(p => [xOf(p.d), yOf(p.e)])), fill: "none", stroke: color,
    "stroke-width": wdt, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  draw(A, css("--s1"), 2);
  draw(B, css("--s3"), 2);
  [[A, "--s1", "样本内"], [B, "--s3", "样本外"]].forEach(([arr, c, nm]) => {
    const last = arr.at(-1);
    f.svg.appendChild(el("circle", { cx: xOf(last.d), cy: yOf(last.e), r: 4.5,
      fill: css(c), stroke: css("--surface"), "stroke-width": 2 }));
    const tx = el("text", { x: xOf(last.d) - 8, y: yOf(last.e) - 12,
      "text-anchor": "end", fill: css("--ink"), "font-size": 12.5,
      "font-weight": 600, "font-family": css("--mono") });
    tx.textContent = "$" + fmt(last.e); f.svg.appendChild(tx);
  });
  const hit = el("rect", { x: f.ml, y: f.mt, width: f.iw, height: f.ih, fill: "transparent" });
  const cross = el("line", { y1: f.mt, y2: f.mt + f.ih, stroke: css("--rule-2"),
    "stroke-width": 1, opacity: 0 });
  f.svg.appendChild(cross); f.svg.appendChild(hit);
  hit.addEventListener("mousemove", e => {
    const r = f.svg.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width * f.w;
    const frac = (px - f.ml) / f.iw;
    const ts = t0 + frac * (t1 - t0);
    const near = arr => arr.reduce((a, b) => Math.abs(t(b.d) - ts) < Math.abs(t(a.d) - ts) ? b : a);
    const a = near(A), b = near(B);
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("opacity", 1);
    showTip(e, `<b>${a.d.slice(0, 7)}</b><br>样本内 $${fmt(a.e)}<br>样本外 $${fmt(b.e)}`);
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("opacity", 0); });
}

/* ---------- 4. profit concentration ---------- */
function chartConc() {
  const f = frame(document.getElementById("c-conc"), { h: 280, mb: 42 });
  const C = D.concentration, st = D.conc_stats;
  yAxis(f, 0, 1, [0, .25, .5, .75, 1], v => Math.round(v * 100) + "%");
  const xOf = k => f.ml + (k - 1) / (C.length - 1) * f.iw;
  const yOf = v => f.mt + f.ih - v * f.ih;
  const pts = C.map(c => [xOf(c.k), yOf(c.share)]);
  f.svg.appendChild(el("path", { d: path(pts) +
    ` L ${xOf(C.at(-1).k)} ${yOf(0)} L ${xOf(1)} ${yOf(0)} Z`,
    fill: css("--s2-soft"), stroke: "none" }));
  f.svg.appendChild(el("path", { d: path(pts), fill: "none", stroke: css("--s2"),
    "stroke-width": 2 }));
  // half-of-gross-wins reference
  const half = C.find(c => c.share >= .5);
  f.svg.appendChild(el("line", { x1: f.ml, x2: xOf(half.k), y1: yOf(.5), y2: yOf(.5),
    stroke: css("--ink-3"), "stroke-width": 1, "stroke-dasharray": "4 4" }));
  f.svg.appendChild(el("line", { x1: xOf(half.k), x2: xOf(half.k), y1: yOf(.5),
    y2: yOf(0), stroke: css("--ink-3"), "stroke-width": 1, "stroke-dasharray": "4 4" }));
  f.svg.appendChild(el("circle", { cx: xOf(half.k), cy: yOf(.5), r: 4,
    fill: css("--s2"), stroke: css("--surface"), "stroke-width": 2 }));
  const an = el("text", { x: xOf(half.k) + 12, y: yOf(.5) - 9, fill: css("--ink"),
    "font-size": 12.5, "font-weight": 600 });
  an.textContent = `最赚的 ${half.k} 天 = 一半毛利`; f.svg.appendChild(an);
  const an2 = el("text", { x: xOf(half.k) + 12, y: yOf(.5) + 9, fill: css("--ink-3"),
    "font-size": 11.5 });
  an2.textContent = `（共 ${st.win_days} 个盈利日 / ${fmt(st.total_days)} 个交易日）`;
  f.svg.appendChild(an2);
  const marks = [1, 50, 100, 200, 300].filter(k => k <= C.length);
  xLabels(f, marks, i => xOf(marks[i]));
  const xl = el("text", { x: f.ml + f.iw / 2, y: f.h - 4, "text-anchor": "middle",
    fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
  xl.textContent = "按盈利从大到小排序的盈利日"; f.svg.appendChild(xl);
  const hit = el("rect", { x: f.ml, y: f.mt, width: f.iw, height: f.ih, fill: "transparent" });
  f.svg.appendChild(hit);
  hit.addEventListener("mousemove", e => {
    const r = f.svg.getBoundingClientRect();
    const k = Math.round(1 + ((e.clientX - r.left) / r.width * f.w - f.ml) / f.iw * (C.length - 1));
    const c = C[Math.max(0, Math.min(C.length - 1, k - 1))];
    showTip(e, `<b>最赚的 ${c.k} 个盈利日</b><br>占毛利 ${(c.share * 100).toFixed(1)}%`);
  });
  hit.addEventListener("mouseleave", hideTip);
}

/* ---------- 5. outcome composition ---------- */
function chartOutcome() {
  const S = D.size_sweep;
  const f = frame(document.getElementById("c-out"), { h: 300, mb: 46 });
  yAxis(f, 0, 100, [0, 25, 50, 75, 100], v => v + "%");
  const bw = Math.min(46, f.iw / S.length - 10);
  const xOf = i => f.ml + (i + .5) * f.iw / S.length;
  const yOf = v => f.mt + f.ih - v / 100 * f.ih;
  S.forEach((s, i) => {
    const parts = [["pass", s.pass, css("--s1")], ["mll", s.mll, css("--s2")],
                   ["to", s.timeout, css("--s4")]];
    let acc = 0;
    const g = el("g");
    parts.forEach(([, v, c]) => {
      if (v <= 0) return;
      const y = yOf(acc + v), h = Math.max(0, (v / 100 * f.ih) - 2);
      g.appendChild(el("rect", { x: xOf(i) - bw / 2, y, width: bw, height: h,
        rx: 2, fill: c }));
      acc += v;
    });
    g.addEventListener("mousemove", e => showTip(e,
      `<b>${s.n} 手</b><br>通过 ${s.pass}%<br>爆仓 ${s.mll}%<br>超时 ${s.timeout}%`));
    g.addEventListener("mouseleave", hideTip);
    f.svg.appendChild(g);
  });
  xLabels(f, S.map(s => s.n), xOf);
  const xl = el("text", { x: f.ml + f.iw / 2, y: f.h - 6, "text-anchor": "middle",
    fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
  xl.textContent = "MNQ 手数"; f.svg.appendChild(xl);
}

/* ---------- tables ---------- */
const td = (v, cls) => `<td${cls ? ` class="${cls}"` : ""}>${v}</td>`;
function tables() {
  document.getElementById("t-size").innerHTML = D.size_sweep.map(s =>
    `<tr${s.n === 2 ? ' class="hl"' : ""}>${td(s.n + " 手")}${td(pct(s.pass), "mono")}
     ${td(pct(s.mll), "mono")}${td(pct(s.timeout), "mono")}
     ${td(pct(s.blocked), "mono")}${td(s.days ?? "—", "mono")}</tr>`).join("");

  const stopLabel = v => (v === "" || v == null || !Number.isFinite(Number(v)))
    ? "不设止损" : Number(v).toFixed(2) + "×ATR";
  document.getElementById("t-folds").innerHTML = D.folds.map(r =>
    `<tr>${td(r.test_year)}${td(stopLabel(r.chosen_stop_atr), "mono")}
     ${td(r.n, "mono")}
     ${td(`<span style="color:${r.oos_total >= 0 ? "var(--pos)" : "var(--neg)"}">$${fmt(r.oos_total)}</span>`, "mono")}
     ${td("$" + fmt(r.oos_max_dd), "mono")}</tr>`).join("");

  const evRows = D.ev.filter(r => r.contracts <= 10);
  document.getElementById("t-ev").innerHTML = evRows.map(r =>
    `<tr${r.contracts === 2 ? ' class="hl"' : ""}>${td(r.contracts + " 手")}
     ${td(pct(r["pass%"]), "mono")}${td(r.medDays, "mono")}${td(r.months, "mono")}
     ${td("$" + fmt(r.Standard_cost), "mono")}
     ${td(`<span style="color:var(--pos)">$${fmt(r.Standard_EV)}</span>`, "mono")}
     ${td("$" + fmt(r["No Activation Fee_EV"]), "mono")}</tr>`).join("");

  document.getElementById("t-slip").innerHTML = D.slippage.map(s =>
    `<tr${s.ticks === 1 ? ' class="hl"' : ""}>${td(s.ticks + " tick")}
     ${td("$" + fmt(s.net), "mono")}${td(pct(s.pass), "mono")}</tr>`).join("");

  const names = { ema_open: "EMA 开盘动量（你提的）", vwap: "VWAP", orb: "ORB 开盘区间突破",
                  prior_day: "前日高低点", gap: "隔夜跳空" };
  document.getElementById("t-cross").innerHTML =
    Object.entries(D.cross_strategy).sort((a, b) => b[1] - a[1]).map(([k, v]) =>
    `<tr${k === "ema_open" ? ' class="hl"' : ""}>${td(names[k] || k)}${td(pct(v), "mono")}</tr>`).join("");

  document.getElementById("t-year").innerHTML = D.per_year.map(y =>
    `<tr>${td(y.y)}${td(y.n, "mono")}
     ${td(`<span style="color:${y.net >= 0 ? "var(--pos)" : "var(--neg)"}">$${fmt(y.net)}</span>`, "mono")}
     ${td(pct(y.win), "mono")}</tr>`).join("");
}

function renderAll() {
  chartSize(); chartSearch(); chartEquity(); chartConc(); chartOutcome();
  chartFrontier(); chartFamilies();
}
tables(); tablesWinRate(); renderAll();
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderAll, 160); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
new MutationObserver(renderAll).observe(document.documentElement,
  { attributes: true, attributeFilter: ["data-theme"] });

/* ---------- 6. exit-rule frontier: win rate vs pass rate ---------- */
function chartFrontier() {
  const mount = document.getElementById("c-frontier");
  if (!mount || !D.exit_frontier) return;
  const F = D.exit_frontier;
  const f = frame(mount, { h: 380, mb: 50, ml: 56, mr: 30 });
  yAxis(f, 0, 55, [0, 10, 20, 30, 40, 50], v => v + "%");
  const wrMin = 5, wrMax = 60;
  const xOf = wr => f.ml + (wr - wrMin) / (wrMax - wrMin) * f.iw;
  const yOf = p => f.mt + f.ih - p / 55 * f.ih;

  [10, 20, 30, 40, 50, 60].forEach(w => {
    const tx = el("text", { x: xOf(w), y: f.mt + f.ih + 22, "text-anchor": "middle",
      fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
    tx.textContent = w + "%"; f.svg.appendChild(tx);
  });
  const xl = el("text", { x: f.ml + f.iw / 2, y: f.h - 6, "text-anchor": "middle",
    fill: css("--ink-3"), "font-size": 11, "font-family": css("--mono") });
  xl.textContent = "胜率"; f.svg.appendChild(xl);

  const base = F.find(r => r.label.indexOf("基准") === 0);
  // 95% intervals first, so the markers sit on top of them
  F.forEach(r => {
    f.svg.appendChild(el("line", { x1: xOf(r.wr), x2: xOf(r.wr),
      y1: yOf(r.lo), y2: yOf(r.hi), stroke: css("--ink-3"),
      "stroke-width": 1.5, opacity: .45 }));
  });
  F.forEach(r => {
    const isBase = r === base;
    const better = base && r.lo > base.hi;
    const g = el("g");
    g.appendChild(el("circle", { cx: xOf(r.wr), cy: yOf(r.pass),
      r: isBase ? 6.5 : (better ? 6 : 4.5),
      fill: isBase ? css("--s1") : (better ? css("--s3") : css("--ink-3")),
      stroke: css("--surface"), "stroke-width": 2 }));
    g.addEventListener("mousemove", e => showTip(e,
      `<b>${r.label}</b><br>胜率 ${r.wr}%　盈亏比 ${r.payoff}:1<br>` +
      `期望 $${r.exp}　PF ${r.pf}<br>通过率 ${r.pass}% [${r.lo},${r.hi}]　对照 ${r.null}%`));
    g.addEventListener("mouseleave", hideTip);
    f.svg.appendChild(g);
  });
  // label the two ends and the baseline, nothing else
  // Label only the ends, the baseline and the winner. The leftmost sits below
  // its marker so it does not run into the cluster to its right.
  const bestPass = F.reduce((a, b) => b.pass > a.pass ? b : a);
  const notable = [
    { r: F[0], dx: 0, dy: 20, anchor: "middle" },
    { r: base, dx: 12, dy: -10, anchor: "start" },
    { r: bestPass, dx: 10, dy: -12, anchor: "start" },
    { r: F[F.length - 1], dx: -10, dy: -10, anchor: "end" },
  ];
  const drawn = new Set();
  notable.forEach(({ r, dx, dy, anchor }) => {
    if (!r || drawn.has(r.label)) return;
    drawn.add(r.label);
    const t = el("text", { x: xOf(r.wr) + dx, y: yOf(r.pass) + dy,
      "text-anchor": anchor, fill: css("--ink"), "font-size": 11.5,
      "font-weight": 600 });
    t.textContent = r.label; f.svg.appendChild(t);
  });
}

/* ---------- 7. edge by strategy family ---------- */
function chartFamilies() {
  const mount = document.getElementById("c-families");
  if (!mount || !D.families) return;
  const R = D.families;
  const f = frame(mount, { h: 40 + R.length * 34, ml: 150, mr: 70, mt: 16, mb: 34 });
  const lo = Math.min(-8, ...R.map(r => r.edge));
  const hi = Math.max(...R.map(r => r.edge)) * 1.08;
  const xOf = v => f.ml + (v - lo) / (hi - lo) * f.iw;
  const zero = xOf(0);
  const bh = 20, gap = (f.ih - R.length * bh) / Math.max(1, R.length - 1);

  R.forEach((r, i) => {
    const y = f.mt + i * (bh + gap);
    const x = xOf(Math.min(0, r.edge));
    const w = Math.abs(xOf(r.edge) - zero);
    const colour = r.edge < 0 ? css("--s2") : (r.rev ? css("--s3") : css("--s1"));
    const g = el("g");
    g.appendChild(el("rect", { x, y, width: Math.max(w, 2), height: bh, rx: 3,
      fill: colour }));
    const nm = el("text", { x: f.ml - 12, y: y + bh / 2 + 4, "text-anchor": "end",
      fill: css("--ink"), "font-size": 12.5 });
    nm.textContent = r.name; g.appendChild(nm);
    const v = el("text", { x: (r.edge < 0 ? x - 8 : xOf(r.edge) + 8),
      y: y + bh / 2 + 4, "text-anchor": r.edge < 0 ? "end" : "start",
      fill: css("--ink"), "font-size": 12, "font-weight": 600,
      "font-family": css("--mono") });
    v.textContent = (r.edge > 0 ? "+" : "") + r.edge + "pp"; g.appendChild(v);
    g.addEventListener("mousemove", e => showTip(e,
      `<b>${r.name}</b><br>胜率 ${r.wr}%　盈亏比 ${r.payoff}:1<br>` +
      `PF ${r.pf}　期望 $${r.exp}<br>通过率 ${r.pass}%　对照 ${r.null}%`));
    g.addEventListener("mouseleave", hideTip);
    f.svg.appendChild(g);
  });
  f.svg.appendChild(el("line", { x1: zero, x2: zero, y1: f.mt - 6,
    y2: f.mt + f.ih + 4, stroke: css("--rule-2"), "stroke-width": 1.5 }));
  const z = el("text", { x: zero, y: f.mt - 12, "text-anchor": "middle",
    fill: css("--ink-3"), "font-size": 11 });
  z.textContent = "零边缘"; f.svg.appendChild(z);
}

function tablesWinRate() {
  if (D.exit_frontier) {
    const base = D.exit_frontier.find(r => r.label.indexOf("基准") === 0);
    document.getElementById("t-frontier").innerHTML = D.exit_frontier.map(r => {
      const better = base && r.lo > base.hi;
      const isBase = r === base;
      return `<tr${isBase || better ? ' class="hl"' : ""}>${td(r.label)}
        ${td(pct(r.wr), "mono")}${td(r.payoff + ":1", "mono")}
        ${td("$" + r.exp.toFixed(2), "mono")}${td(r.pf.toFixed(3), "mono")}
        ${td("$" + fmt(r.dd), "mono")}
        ${td(pct(r.pass) + (better ? " ★" : ""), "mono")}${td(pct(r.null), "mono")}</tr>`;
    }).join("");
  }
  if (D.family_search && D.families) {
    const order = D.families;
    document.getElementById("t-families").innerHTML = order.map(r => {
      const s = D.family_search[r.key] || {};
      return `<tr${r.key === "ema_open" ? ' class="hl"' : ""}>
        ${td(r.name + (r.rev ? " <span style='color:var(--s3)'>· 反转</span>" : ""))}
        ${td(s.n ?? "—", "mono")}
        ${td((s.pf_gt1 ?? "—") + (s.pf_gt1 === 0 ? " ⚠" : ""), "mono")}
        ${td(s.best_pf ?? "—", "mono")}${td(pct(s.max_wr ?? 0), "mono")}
        ${td(`<span style="color:${r.edge >= 0 ? "var(--pos)" : "var(--neg)"}">${r.edge > 0 ? "+" : ""}${r.edge}pp</span>`, "mono")}</tr>`;
    }).join("");
  }
  if (D.breakeven) {
    document.getElementById("t-breakeven").innerHTML = D.breakeven.map(r =>
      `<tr${r.label.indexOf("3R") >= 0 ? ' class="hl"' : ""}>${td(r.label)}
       ${td(pct(r.wr), "mono")}${td(r.payoff ? r.payoff + ":1" : "—", "mono")}
       ${td(r.pf.toFixed(3), "mono")}${td("$" + fmt(r.dd), "mono")}
       ${td(pct(r.pass), "mono")}${td("[" + r.lo + ", " + r.hi + "]", "mono")}
       ${td(pct(r.null), "mono")}</tr>`).join("");
  }
}
