"use strict";
const D = JSON.parse(document.getElementById("trace-data").textContent),
  q = (id) => document.getElementById(id),
  F = new Map(D.frames.map((f) => [f.frame, f])),
  S = D.stats;
const fmt = (v, n = 2) => (Number.isFinite(v) ? v.toFixed(n) : "—"),
  ms = (v) => fmt(v / 1000),
  cols = ["#5ecfa9", "#66ace8", "#e6ac68", "#a19ae9", "#d58ea9", "#8dd0db"];
function colour(s) {
  let h = 0;
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return cols[h % cols.length];
}
function el(tag, txt) {
  const n = document.createElement(tag);
  n.textContent = txt;
  return n;
}
function table(id, heads, rows) {
  const root = q(id),
    t = document.createElement("table");
  root.replaceChildren(t);
  for (const [i, row] of [heads, ...rows].entries()) {
    const tr = t.insertRow();
    for (const v of row) tr.append(el(i ? "td" : "th", v ?? "—"));
  }
}
function option(node, v) {
  node.add(new Option(v, v));
}
function chart(id, h) {
  const c = q(id),
    w = Math.max(260, c.clientWidth),
    d = devicePixelRatio || 1;
  c.style.height = h + "px";
  c.width = w * d;
  c.height = h * d;
  const ctx = c.getContext("2d");
  ctx.scale(d, d);
  ctx.font = "11px system-ui";
  return [ctx, w, h];
}
const lanes = new Map(),
  byFrame = new Map();
const frameHandoffs = new Map();
for (const item of D.handoffs || []) {
  const fid = item[4];
  if (!frameHandoffs.has(fid)) frameHandoffs.set(fid, []);
  frameHandoffs.get(fid).push(item);
}
function displayLane(s) {
  const owner = s[2],
    stage = s[4],
    worker = owner.match(/^NPU worker (\d+)$/);
  if (worker && ["NPU input", "NPU run", "NPU output"].includes(stage))
    return "RKNN Context " + worker[1];
  if (worker && stage === "Postprocess") return "Postprocess W" + worker[1];
  if (stage === "RGA")
    return "RGA · " + (worker ? "W" + worker[1] : owner.split(" / ")[0]);
  if (stage === "Lock" || stage === "Buffer search")
    return stage + " · " + owner.split(" / ")[0];
  if (stage === "Ready batch / reorder") return "Ready batch / reorder";
  if (stage === "MPP submit" || stage === "MPP get frame") return "MPP API";
  return owner;
}
const tracksEnd = new Map();
for (const s of D.spans) {
  const base = displayLane(s),
    ends = tracksEnd.get(base) || [];
  let index = ends.findIndex((t) => t <= s[0]);
  if (index < 0) index = ends.length;
  ends[index] = s[1];
  tracksEnd.set(base, ends);
  const label = index ? base + " #" + (index + 1) : base;
  if (!lanes.has(label)) lanes.set(label, []);
  lanes.get(label).push(s);
  if (s[3]) {
    if (!byFrame.has(s[3])) byFrame.set(s[3], []);
    byFrame.get(s[3]).push(s);
  }
}
const captures = D.frames
  .filter((f) => f.capture !== null)
  .map((f) => [f.capture, f.capture, "Capture", f.frame, "Capture", 0])
  .sort((a, b) => a[0] - b[0]);
if (captures.length) lanes.set("Capture", captures);
function upper(a, x) {
  let l = 0,
    r = a.length;
  while (l < r) {
    const m = (l + r) >>> 1;
    if (a[m] <= x) l = m + 1;
    else r = m;
  }
  return l;
}
const indexes = new Map();
for (const [lane, items] of lanes) {
  let end = -Infinity;
  indexes.set(
    lane,
    items.map((s) => (end = Math.max(end, s[1]))),
  );
}
function visible(lane, a, b) {
  const items = lanes.get(lane),
    index = indexes.get(lane),
    out = [];
  for (
    let i = upper(index, a - 0.001);
    i < items.length && items[i][0] <= b;
    i++
  ) {
    if (items[i][1] >= a) out.push(items[i]);
  }
  return out;
}
const arrivals = D.frames
    .filter((f) => f.capture !== null)
    .sort((a, b) => a.capture - b.capture),
  arrivalTimes = arrivals.map((f) => f.capture);
const ends = D.frames
    .map((f) => f.terminal)
    .filter(Number.isFinite)
    .sort((a, b) => a - b),
  drops = D.frames
    .filter((f) => f.reasons.length && f.terminal !== null)
    .map((f) => f.terminal)
    .sort((a, b) => a - b);
const sensorSamples = D.samples.filter((row) =>
  Object.keys(row[1]).some((k) => k === "RSS MiB" || k === "NPU Hz"),
);
const sampleTimes = sensorSamples.map((s) => s[0]);
function matches(lane) {
  const v = q("view").value;
  if (v === "全部") return true;
  if (v === "队列") return lane.includes("queue");
  if (v === "缓冲池") return lane.includes("pool ");
  if (v === "Worker / Context")
    return (
      lane in D.masks ||
      lane.startsWith("RKNN Context") ||
      lane.startsWith("Postprocess W")
    );
  if (v === "内核调度和中断")
    return lane.includes("scheduler") || lane.startsWith("CPU ");
  return Object.values(D.threads).includes(lane);
}
const capture = D.frames.find((f) => f.capture !== null),
  limit = Math.max(1, D.duration);
let selected = capture?.frame ?? 0,
  start = Math.max(0, (capture?.capture || 0) - 3000),
  width = Math.min(240000, limit),
  cursor = capture?.capture || 0,
  tracks = [],
  margin = 140,
  hits = [],
  drag = null;
q("run").textContent = D.label;
q("meta").textContent = [D.model, D.source, D.kernel].join("　/　");
for (const [label, value] of [
  ["输入 FPS", fmt(S.input_fps)],
  ["检测 FPS", fmt(S.detection_fps)],
  ["输出 FPS", fmt(S.output_fps)],
  ["检测 P99", fmt(S.detection_ms.p99) + " ms"],
  ["输出 P99", fmt(S.output_ms.p99) + " ms"],
  ["CPU / 进程", fmt(S.cpu_percent, 1) + " %"],
  ["NPU / Core 0", fmt(S.hardware_samples?.["NPU 0 %"]?.mean, 1) + " %"],
  ["Trace 丢失", S.trace_lost],
]) {
  const n = el("div", label);
  n.className = "metric";
  n.append(el("strong", value));
  q("stats").append(n);
}
q("coverage").textContent =
  "稳态有效输入 " +
  S.valid +
  " · 真实检测 " +
  S.detection +
  " · 画面输出 " +
  S.output +
  " · 检测 / 画面缺帧率 " +
  [S.detection_coverage, S.output_coverage]
    .map((v) => (Number.isFinite(v) ? fmt(100 * (1 - v)) + "%" : "—"))
    .join(" / ") +
  " · 引用校正帧龄 P99 " +
  fmt(S.correction_age_ms?.p99) +
  " ms" +
  " · 检测 P50 / P95 / 最大 " +
  [S.detection_ms.p50, S.detection_ms.p95, S.detection_ms.max]
    .map((v) => fmt(v))
    .join(" / ") +
  " ms" +
  " · 输出 P50 / P95 / 最大 " +
  [S.output_ms.p50, S.output_ms.p95, S.output_ms.max]
    .map((v) => fmt(v))
    .join(" / ") +
  " ms";
q("warnings").textContent = D.diagnostics.join(" · ");
for (const v of ["全部", ...lanes.keys()]) option(q("lane"), v);
function timeline() {
  width = Math.min(limit, Math.max(2, width));
  start = Math.max(0, Math.min(limit - width, start));
  tracks = [...lanes.keys()].filter(
    (v) => matches(v) && (q("lane").value === "全部" || v === q("lane").value),
  );
  const [c, w] = chart("time", 32 + tracks.length * 25);
  margin = w < 600 ? 95 : 145;
  const x = (t) => margin + ((t - start) * (w - margin)) / width;
  hits = [];
  const scale = Math.pow(10, Math.floor(Math.log10(width / 5))),
    tick = (width / scale > 30 ? 10 : width / scale > 12 ? 5 : 2) * scale;
  for (let t = Math.ceil(start / tick) * tick; t <= start + width; t += tick) {
    c.fillStyle = "#97a7b8";
    c.fillText(width < 4000 ? fmt(t, 0) + " µs" : ms(t) + " ms", x(t) + 3, 13);
    c.fillStyle = "#28313a";
    c.fillRect(x(t), 19, 1, tracks.length * 25);
  }
  tracks.forEach((lane, i) => {
    const y = 25 + i * 25;
    c.fillStyle = "#c4cfdd";
    c.fillText(lane.slice(0, 22), 5, y + 12);
    let lastPixel = -1;
    for (const s of visible(lane, start, start + width)) {
      const a = Math.max(margin, x(s[0])),
        b = Math.min(w, x(s[1])),
        active = s[3] === selected;
      // At full-run scale, subpixel intervals share the same physical pixel.
      // Preserve the selected frame and intervals that extend into another pixel.
      const pixel = Math.floor(a);
      if (!active && pixel === lastPixel && b < pixel + 1) continue;
      lastPixel = pixel;
      c.fillStyle = colour(s[4]);
      c.globalAlpha = active ? 1 : 0.55;
      c.fillRect(a, y, Math.max(1, b - a), 15);
      c.globalAlpha = 1;
      if (active) {
        c.strokeStyle = "#fff";
        c.strokeRect(a, y, b - a, 15);
      }
      if (b - a > 42) {
        c.save();
        c.beginPath();
        c.rect(a, y, b - a, 15);
        c.clip();
        c.fillStyle = "#071218";
        c.fillText(
          (s[3] ? "F" + s[3] + " " : "") +
            s[4] +
            " " +
            fmt(s[1] - s[0], 0) +
            " µs",
          a + 3,
          y + 11,
        );
        c.restore();
      }
      hits.push([a, b, y, s]);
    }
  });
  for (const [a, b, source, destination] of frameHandoffs.get(selected) || []) {
    if (!tracks.includes(source) || !tracks.includes(destination)) continue;
    c.beginPath();
    c.strokeStyle = "#f5e4ab";
    c.moveTo(x(a), 32 + 25 * tracks.indexOf(source));
    c.lineTo(x(b), 32 + 25 * tracks.indexOf(destination));
    c.stroke();
  }
  c.fillStyle = "#ffd77b";
  c.fillRect(x(cursor), 0, 2, 25 + tracks.length * 25);
  q("cursor").value = Math.round(cursor);
}
function state() {
  const active = [...lanes.keys()]
    .flatMap((l) => visible(l, cursor, cursor))
    .filter((s) => s[1] > cursor);
  const captured = upper(arrivalTimes, cursor),
    ended = upper(ends, cursor),
    lost = upper(drops, cursor);
  const lines = [
    "时间 " +
      ms(cursor) +
      " ms · 已采集 " +
      captured +
      " · 最近帧 " +
      (arrivals[captured - 1]?.frame ?? "—") +
      " · 完成 " +
      (ended - lost) +
      " · 有丢弃 " +
      lost +
      " · 在途 " +
      (captured - ended),
  ];
  for (const [name, mask] of Object.entries(D.masks)) {
    const s = active.find((s) => s[2] === name && s[4] === "Worker task"),
      wait = active.some((s) => s[2] === name && s[4] === "Worker wait");
    lines.push(
      name +
        " / Context " +
        name.slice(-1) +
        " / mask " +
        mask +
        "　" +
        (s
          ? "F" + s[3] + " · 已执行 " + ms(cursor - s[0]) + " ms"
          : wait
            ? "Idle / 等待任务"
            : "Unknown"),
    );
  }
  for (const n of [
    "Packet queue",
    "Inference queue",
    "Output queue",
    "Result queue",
  ]) {
    const a = active.filter((s) => s[4] === n);
    lines.push(n + "　" + a.length + "　" + a.map((s) => "F" + s[3]).join(" "));
  }
  for (const [n, cap] of Object.entries(D.capacities)) {
    const busy = active.filter((s) => s[4] === n).length;
    lines.push(n + "　占用 " + busy + " / " + cap + "　可用 " + (cap - busy));
  }
  const rg = active.filter(
    (s) =>
      s[4] === "RGA" ||
      s[4] === "Decode" ||
      ["Running", "Runnable", "Sleeping"].includes(s[4]),
  );
  lines.push(...rg.map((s) => s[2] + "　" + s[4] + (s[3] ? " F" + s[3] : "")));
  if (
    D.lost ||
    D.diagnostics.includes("Trace disabled") ||
    D.diagnostics.some(
      (s) =>
        s.includes("recording") ||
        s.includes("outcome") ||
        s.includes("open spans"),
    )
  ) {
    lines.splice(
      0,
      lines.length,
      "Unknown · 事件序列有缺口，无法重建此时刻的精确计数和资源状态。",
    );
  }
  const sample = sensorSamples[upper(sampleTimes, cursor) - 1];
  if (sample)
    lines.push(
      "最新硬件样本 " +
        ms(sample[0]) +
        " ms · 样本年龄 " +
        ms(cursor - sample[0]) +
        " ms　" +
        Object.entries(sample[1])
          .filter(([n]) => n === "cpu %" || n.startsWith("NPU "))
          .map(([n, v]) => n + " " + fmt(v, 0))
          .join(" / "),
    );
  if (D.diagnostics.length)
    lines.unshift("Unknown · 此记录存在完整性缺口，以下为可见事件计数。");
  q("snap").replaceChildren(el("pre", lines.join("\n")));
}
function inspect(id, center) {
  const f = F.get(+id);
  if (!f) {
    q("finfo").textContent = "未找到此 Frame ID";
    return;
  }
  selected = f.frame;
  q("frame").value = selected;
  const stages = byFrame.get(selected) || [];
  const bounds = [
    ...stages.flatMap((s) => [s[0], s[1]]),
    f.capture,
    f.terminal,
  ].filter(Number.isFinite);
  const low = Math.min(...bounds),
    high = Math.max(low + 1, ...bounds);
  if (center) {
    start = low - 2000;
    width = (high - low) * 1.2 + 4000;
    cursor = f.capture ?? low;
  }
  q("finfo").textContent =
    "源序号 " +
    f.sequence +
    " · 时钟 " +
    (f.source_domain || "Unknown") +
    " · 设备时间戳 " +
    (f.SourceTime ?? "—") +
    " ns · flags " +
    (f.SourceFlags ?? "—") +
    " · 检测 " +
    fmt(f.detection_ms) +
    " ms · 输出 " +
    fmt(f.output_ms) +
    " ms · 校正来源 " +
    (f.snapshot ? "F" + f.snapshot : "—") +
    " · " +
    (f.reasons.join(" / ") || "无已记录丢弃") +
    " · 区间并集 " +
    fmt(f.span_union_ms) +
    " ms · 超过阶段 P99 " +
    (f.above_stage_p99?.join(", ") || "—") +
    " · NPU API 内调度 " +
    (Object.entries(f.run_scheduler_ms || {})
      .map(([k, v]) => k + " " + fmt(v) + " ms")
      .join(" / ") || "Unknown");
  const [c, w] = chart("water", Math.max(40, stages.length * 17 + 8)),
    left = 110;
  stages.forEach((s, i) => {
    const y = 5 + i * 17;
    c.fillStyle = "#cbd7df";
    c.fillText(s[4], 4, y + 10);
    c.fillStyle = colour(s[4]);
    c.fillRect(
      left + ((s[0] - low) / (high - low)) * (w - left),
      y,
      Math.max(1, ((s[1] - s[0]) / (high - low)) * (w - left)),
      11,
    );
  });
  table(
    "table",
    ["阶段", "执行资源", "起点 µs", "终点 µs", "时长 µs"],
    stages.map((s) => [
      s[4],
      s[2],
      fmt(s[0] - low, 0),
      fmt(s[1] - low, 0),
      fmt(s[1] - s[0], 0),
    ]),
  );
  timeline();
  state();
}
function xTime(px) {
  return start + ((px - margin) * width) / (q("time").clientWidth - margin);
}
q("time").onpointerdown = (e) => {
  q("time").setPointerCapture(e.pointerId);
  drag = {
    x: e.offsetX,
    start,
    shift: e.shiftKey,
    cursor:
      Math.abs(xTime(e.offsetX) - cursor) <
      (6 * width) / (q("time").clientWidth - margin),
  };
};
q("time").onpointermove = (e) => {
  if (!drag) return;
  if (drag.cursor) {
    cursor = Math.max(0, Math.min(limit, xTime(e.offsetX)));
    timeline();
    state();
  } else if (!drag.shift) {
    start =
      drag.start -
      ((e.offsetX - drag.x) * width) / (q("time").clientWidth - margin);
    timeline();
  }
};
q("time").onpointerup = (e) => {
  if (!drag) return;
  const delta = Math.abs(e.offsetX - drag.x);
  if (drag.shift && delta > 3) {
    const a = xTime(drag.x),
      b = xTime(e.offsetX);
    start = Math.min(a, b);
    width = Math.abs(a - b);
  } else if (delta < 4) {
    cursor = Math.max(0, Math.min(limit, xTime(e.offsetX)));
    const hit = hits
      .slice()
      .reverse()
      .find(
        (h) =>
          e.offsetX >= h[0] &&
          e.offsetX <= h[1] &&
          e.offsetY >= h[2] &&
          e.offsetY <= h[2] + 15,
      );
    if (hit && hit[3][3]) inspect(hit[3][3], false);
  }
  drag = null;
  timeline();
  state();
};
q("time").onwheel = (e) => {
  e.preventDefault();
  const t = xTime(e.offsetX),
    ratio = e.deltaY < 0 ? 0.7 : 1.43;
  start = t - (t - start) * ratio;
  width *= ratio;
  timeline();
};
q("zin").onclick = () => {
  width /= 2;
  timeline();
};
q("zout").onclick = () => {
  width *= 2;
  timeline();
};
q("fit").onclick = () => {
  start = 0;
  width = limit;
  timeline();
};
q("left").onclick = () => {
  start -= width / 2;
  timeline();
};
q("right").onclick = () => {
  start += width / 2;
  timeline();
};
q("view").onchange = () => {
  q("lane").value = "全部";
  timeline();
};
q("lane").onchange = timeline;
q("cursor").onchange = () => {
  cursor = Math.max(0, Math.min(limit, +q("cursor").value));
  if (cursor < start || cursor > start + width) start = cursor - width / 2;
  timeline();
  state();
};
q("inspect").onclick = () => inspect(q("frame").value, true);
q("frame").onkeydown = (e) => {
  if (e.key === "Enter") q("inspect").click();
};
const series = new Map();
function point(k, t, v) {
  if (v == null) return;
  if (!series.has(k)) series.set(k, []);
  series.get(k).push([t, v]);
}
for (const [t, k, v] of D.counters) point(k, t, v);
for (const [t, vs] of D.samples)
  for (const [k, v] of Object.entries(vs)) point(k, t, v);
for (const k of series.keys()) option(q("gauge"), k);
function curve() {
  const [c, w, h] = chart("curve", 145),
    a = series.get(q("gauge").value) || [];
  let max = 1;
  for (const p of a) max = Math.max(max, p[1]);
  c.strokeStyle = "#66d9b1";
  c.beginPath();
  a.forEach(([t, v], i) => {
    const x = (t / limit) * (w - 40) + 35,
      y = h - 20 - (v / max) * (h - 40);
    if (i) c.lineTo(x, y);
    else c.moveTo(x, y);
  });
  c.stroke();
  c.fillStyle = "#c4d4e1";
  c.fillText(fmt(max, 0), 3, 16);
  c.fillText("0 ms", 35, h - 3);
  c.fillText(ms(limit) + " ms", w - 85, h - 3);
  q("sample").textContent = a.length + " 个事件或采样点 · 总览时间轴";
}
q("gauge").onchange = curve;
function hist() {
  const k = q("branch").value,
    low = (arrivalTimes[0] || 0) + (D.benchmark?.warmup || 0) * 1e6,
    high = low + (D.benchmark?.seconds ?? Infinity) * 1e6,
    fs = arrivals
      .filter((f) => f.valid && low <= f.capture && f.capture < high)
      .filter((f) => Number.isFinite(f[k]))
      .sort((a, b) => a[k] - b[k]),
    [c, w, h] = chart("hist", 145),
    max = fs.at(-1)?.[k] || 1,
    b = Array(30).fill(0);
  for (const f of fs) b[Math.min(29, Math.floor((f[k] / max) * 30))]++;
  let sum = 0;
  c.beginPath();
  b.forEach((v, i) => {
    const x = (i * w) / 30,
      y = (v / Math.max(1, ...b)) * (h - 24);
    c.fillStyle = "#537fa5";
    c.fillRect(x, h - 15 - y, w / 30 - 1, y);
    sum += v;
    const cy = h - 15 - (sum / Math.max(1, fs.length)) * (h - 25);
    if (i) c.lineTo(x, cy);
    else c.moveTo(x, cy);
  });
  c.strokeStyle = "#ffcc80";
  c.stroke();
  c.fillStyle = "#b9c6d2";
  c.fillText("0", 4, h - 2);
  c.fillText(fmt(max) + " ms", w - 70, h - 2);
  const p = S[k] || {};
  q("percentiles").textContent =
    "P50 " +
    fmt(p.p50) +
    " · P95 " +
    fmt(p.p95) +
    " · P99 " +
    fmt(p.p99) +
    " ms　蓝色为频数，金线为 CDF";
  q("slow").replaceChildren(el("small", "最慢帧　"));
  for (const f of fs.slice(-5).reverse()) {
    const btn = el("button", "F" + f.frame);
    btn.onclick = () => {
      inspect(f.frame, true);
      q("inspector").scrollIntoView();
    };
    q("slow").append(btn);
  }
}
q("branch").onchange = hist;
q("evidence").replaceChildren(...D.evidence.map((e) => el("p", e)));
table(
  "dist",
  ["阶段", "次数", "P50 ms", "P95 ms", "P99 ms"],
  Object.entries(D.distributions).map(([k, p]) => [
    k,
    p.count,
    fmt(p.p50),
    fmt(p.p95),
    fmt(p.p99),
  ]),
);
const comparisons = [[D.label, S]];
function compare() {
  table(
    "comparisons",
    [
      "实验",
      "有效输入",
      "检测 FPS",
      "输出 FPS",
      "检测 P99 ms",
      "输出 P99 ms",
      "检测 / 输出缺帧",
      "CPU %",
      "NPU Core 0 %",
      "丢事件",
    ],
    comparisons.map(([n, s]) => [
      n,
      s.valid,
      fmt(s.detection_fps),
      fmt(s.output_fps),
      fmt(s.detection_ms?.p99),
      fmt(s.output_ms?.p99),
      [s.valid - s.detection, s.valid - s.output].join(" / "),
      fmt(s.cpu_percent),
      fmt(s.hardware_samples?.["NPU 0 %"]?.mean),
      s.trace_lost,
    ]),
  );
  const byName = new Map(comparisons);
  const paired = [];
  for (const [name, on] of byName) {
    const m = /^(paced|unlimited)-baseline-(\d+)$/.exec(name);
    if (!m) continue;
    const off = byName.get(m[1] + "-trace-off-" + m[2]);
    if (!off) continue;
    paired.push(
      m[1] +
        " 第 " +
        m[2] +
        " 轮，Trace ON 减 OFF：检测 / 输出 FPS " +
        fmt(on.detection_fps - off.detection_fps) +
        " / " +
        fmt(on.output_fps - off.output_fps) +
        "，检测 / 输出 P99 " +
        fmt(on.detection_ms.p99 - off.detection_ms.p99) +
        " / " +
        fmt(on.output_ms.p99 - off.output_ms.p99) +
        " ms，进程 CPU " +
        fmt(on.cpu_percent - off.cpu_percent) +
        " 个百分点。",
    );
  }
  q("overhead").textContent = paired.join(" ");
}
q("compare").onchange = async (e) => {
  for (const f of e.target.files) {
    try {
      const s = JSON.parse(await f.text());
      if (!s || !Number.isFinite(s.valid) || !s.detection_ms || !s.output_ms)
        throw Error("invalid summary");
      comparisons.push([s.experiment || f.name, s]);
    } catch {
      q("warnings").textContent = "无法读取 " + f.name;
    }
  }
  compare();
};
function draw() {
  if (selected) inspect(selected, false);
  else {
    timeline();
    state();
  }
  curve();
  hist();
}
compare();
draw();
let resize;
window.onresize = () => {
  clearTimeout(resize);
  resize = setTimeout(draw, 80);
};
