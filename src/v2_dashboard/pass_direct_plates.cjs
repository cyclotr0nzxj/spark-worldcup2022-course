// Three standalone figures. Layout uses logical 1600 × 900 units. All measurements come from the run.
const assert = require("node:assert/strict");
const { geometry } = require("./trends.cjs");
const {
  width: W,
  paper: P,
  colors: [R],
} = geometry;
const K = "#211B26",
  T = "#675F69",
  B = "#006C65",
  D = "#B4073B",
  M = "#DCD8DA";
const GRAY = "#ADA6AE";
const L = 70,
  U = W - L;
const esc = (s) => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const n = (v, d = 0) =>
  Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pc = (v, d = 2) => n(v * 100, d) + "%";
const sum = (a) => a.reduce((x, y) => x + y, 0);
const rect = (x, y, w, h, c, more = "") =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" ${more}/>`;
const poly = (pts, c, w = 2, more = "") =>
  `<polyline points="${pts.map((a) => a.join(",")).join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" ${more}/>`;
const rule = (x, y, u, v, c = M, w = 1.5, more = "") =>
  poly(
    [
      [x, y],
      [u, v],
    ],
    c,
    w,
    more,
  );
const dot = (x, y, r, c, more = "") => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${more}/>`;
const text = (x, y, str, size = 27, c = K, wt = 500, a = "start", cl = "", more = "") =>
  `<text x="${x}" y="${y}" dominant-baseline="central" text-anchor="${a}" font-weight="${wt}" font-size="${size}" fill="${c}" class="${cl}" ${more}>${esc(str)}</text>`;
const num = (x, y, s, size, c = K, a = "start", wt = 730) => text(x, y, s, size, c, wt, a, "num");

const stroke = (c, w = 2) => `stroke="${c}" stroke-width="${w}"`;
const white = "#ffffff",
  field = "#ECF3F0",
  inkLine = "#AFC3BB",
  label = "#807782";
const mid = (x, y, s, h, c = K, wt = 600) => text(x, y, s, h, c, wt, "middle");
const end = (x, y, s, h, c = K, wt = 600) => text(x, y, s, h, c, wt, "end");
const group = (x, y, content, scale = 1) =>
  `<g transform="translate(${x} ${y}) scale(${scale})">${content}</g>`;
const heading = (x, y, w, s, c = B) => text(x, y, s, 32, c, 700) + rule(x, y + 44, x + w, y + 44, c, 2.7);
const dash = 'stroke-dasharray="8,8"';
function arrow(x, y, u, v, c = label, w = 3, r = 13) {
  const a = Math.atan2(v - y, u - x);
  const h = (p) => [u - Math.cos(a + p) * r, v - Math.sin(a + p) * r];
  return rule(x, y, u, v, c, w) + poly([h(-0.56), [u, v], h(0.56)], c, w, 'stroke-linecap="round"');
}
function svg(content, title, w = W, h = 900, paper = P) {
  return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}"><style>svg{font-family:"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;text-rendering:geometricPrecision;font-variant-numeric:tabular-nums}.num{font-family:"Helvetica Neue",Arial,"PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums;letter-spacing:-.015em}.serif{font-family:"Songti SC","Noto Serif CJK SC","SimSun",serif}</style>${rect(0, 0, w, h, paper)}${content}</svg>`;
}
const groups = [
  { name: "空间位置", count: 3, color: "#008377", list: "与出球人的距离、向前距离、是否门将" },
  { name: "防守压力", count: 3, color: "#4C6C91", list: "接球空间、拦截情况、相对防线位置" },
  {
    name: "球员移动",
    count: 4,
    color: "#C8335A",
    list: "出球人移动方向、队友速度、接近或远离、接球空间变化",
  },
  { name: "来球方向", count: 1, color: "#B87B14", list: "来球方向与预计接应方向的一致程度" },
];

function pitchStack(frames) {
  // Three actual time points in a ten-frame history, drawn as stacked field planes.
  let s = "";
  const w = 209,
    h = 136;
  for (const [i, frame] of frames.entries()) {
    const x = 114,
      y = 114 + (2 - i) * 37,
      strong = i === 2;
    const color = strong ? "#589389" : "#94B9B1";
    let card =
      rect(0, 0, w, h, strong ? "#E7F3EC" : "#F1F6F2", stroke(color, 1.8)) +
      rule(w / 2, 0, w / 2, h, color, 1.1) +
      dot(w / 2, h / 2, 18.3, "none", stroke(color, 1.1)) +
      dot(w / 2, h / 2, 1.6, color);
    for (const face of [0, 1]) {
      card +=
        rect(face ? w - 33 : 0, 27.7, 33, 80.6, "none", stroke(color, 1.15)) +
        rect(face ? w - 11 : 0, 49.7, 11, 36.6, "none", stroke(color, 1.15));
    }
    for (const [k, [u, v]] of frame.players.entries()) {
      card += dot(w / 2 + u * 2, h / 2 - v * 2, 3.55, k < 11 ? R : B, stroke(white, 0.85));
    }
    card += dot(w / 2 + frame.ball[0] * 2, h / 2 - frame.ball[1] * 2, 3.3, "#FFB823", stroke(K, 1));
    s += `<g transform="matrix(1 0 -.32 .78 ${x} ${y})" opacity="${strong ? 1 : 0.68}">${card}</g>`;
  }
  return s;
}

function featureMatrix(decision) {
  let s = "";
  const x0 = 418,
    y0 = 160;
  let col = 0;
  for (const [g, r] of groups.entries()) {
    const x = x0 + col * 22 + g * 6;
    const width = r.count * 22 - 3;
    s += rule(x, y0 - 8, x + width, y0 - 8, r.color, 3.4);
    for (let j = 0; j < r.count; j++) {
      for (let k = 0; k < 10; k++) {
        const value = decision.matrix[k][col + j];
        const opacity = 0.15 + (0.83 * (Math.max(-2, Math.min(2, value)) + 2)) / 4;
        s += rect(x + j * 22, y0 + k * 15.9, 19, 13, r.color, `opacity="${opacity}"`);
      }
    }
    col += r.count;
  }
  assert.equal(col, 11);
  for (let i = 0; i < 11; i++) {
    const alpha = 0.18 + (0.8 * (Math.max(-2, Math.min(2, decision.scene[i])) + 2)) / 4;
    s += rect(x0 + i * 23.65, 428, 20.5, 21, "#65596B", `opacity="${alpha}"`);
  }
  return s;
}
function graphNode(x, y, r, fill, c) {
  return dot(x, y, r, fill, stroke(c, 1.8));
}
function classifier() {
  let s = "";
  const incoming = (x, y, count, dy) =>
    Array.from({ length: count }, (_, i) => [x, y + (i - (count - 1) / 2) * dy]);
  const top = 184,
    bottom = 410;
  const linear = incoming(806, top, 11, 11.7),
    inputs = incoming(806, bottom, 11, 13),
    hidden = incoming(973, bottom, 16, 10.8),
    outputs = incoming(1137, bottom, 2, 63);
  const edge = (p, q, c, w) => rule(...p, ...q, c, w);
  // A single affine score followed by sigmoid.
  for (const p of linear) s += edge(p, [918, top], "#A8BEB8", 1.65);
  for (const p of linear) s += graphNode(...p, 4.6, "#C8E8DE", B);
  s +=
    graphNode(918, top, 26, field, B) +
    mid(918, top - 1, "Σ", 29, B, 580) +
    arrow(950, top, 995, top, B, 2.7, 10);
  const x0 = 1015,
    x1 = 1112;
  s += rule(x0, top - 46, x0, top + 42, T, 1.8) + rule(x0, top + 42, x1 + 1, top + 42, T, 1.8);
  const sigmoid = Array.from({ length: 63 }, (_, i) => [
    x0 + (95 * i) / 62,
    top + 39 - 78 / (1 + Math.exp(-11 * (i / 62 - 0.5))),
  ]);
  s += poly(sigmoid, B, 4.2, 'stroke-linecap="round"') + arrow(1124, top, 1157, top, B, 2.5, 10);
  s += graphNode(1172, top, 9, B, B);
  // Draw the actual fully connected 11 → 16 → 2 network.
  for (const p of inputs) for (const q of hidden) s += edge(p, q, "#638D92", 0.9);
  for (const p of hidden) for (const q of outputs) s += edge(p, q, "#BB8B9A", 1.35);
  for (const p of inputs) s += graphNode(...p, 5, "#C8E8DE", B);
  for (const p of hidden) s += graphNode(...p, 4.3, white, B);
  for (const p of outputs) s += graphNode(...p, 8.5, "#F2B5C5", D);
  s +=
    rule(1148, bottom - 31.5, 1173, bottom - 31.5, D, 2) +
    rule(1173, bottom - 31.5, 1173, bottom + 31.5, D, 2) +
    rule(1148, bottom + 31.5, 1173, bottom + 31.5, D, 2);
  s +=
    mid(986, 111, "逻辑回归", 25, K, 700) +
    mid(986, 287, "单隐层神经网络", 25, K, 700) +
    rule(809, 262, 1175, 262, M, 1.6, dash) +
    mid(806, 526, "11 项输入", 20, T, 530) +
    mid(973, 526, "16 个隐藏单元", 20, T, 550) +
    mid(1137, 526, "2 个输出", 20, T, 540);
  return s;
}
function flow(a) {
  const pool = a.cohorts.at(-1),
    pass = a.final[3];
  const loss = pass.parts[4],
    risk = pc(loss, 1),
    kept = pc(1 - loss, 1);
  let s = "";
  const header = (x, w, label) => text(x, 29, label, 30, B, 715) + rule(x, 65, x + w, 65, B, 2.6);
  s +=
    header(70, 260, "64 场追踪数据") +
    header(393, 302, "特征矩阵") +
    header(772, 423, "Spark MLlib") +
    header(1264, 266, "概率合成");
  s += end(1195, 29, "两项任务分别建模", 21, T, 530);
  s += pitchStack(a.candidate.panels);
  s +=
    mid(200, 335, "22 名球员和球", 24, K, 640) +
    mid(200, 377, "同场同半场，按帧拼接去重", 21, T, 520) +
    mid(200, 416, "各半场前 45 分钟的普通传球", 20, T, 520) +
    mid(200, 455, "出球前 0.2 秒止，取 10 帧", 21, T, 520) +
    mid(200, 505, n(pool.input) + " 脚传球", 29, K, 720);
  s += featureMatrix(a.candidate);
  s +=
    mid(544, 111, "10 名队友 × 11 项", 24, K, 685) +
    mid(544, 346, n(pool.receiver) + " 脚可确定接球人", 22, T, 540) +
    mid(544, 398, "出球局面 × 11 项", 24, K, 685) +
    mid(544, 497, n(pool.observed) + " 脚可确定结果", 22, T, 540);
  s +=
    poly(
      [
        [323, 255],
        [363, 255],
        [363, 437],
      ],
      label,
      2.7,
    ) +
    arrow(363, 437, 404, 437, label, 2.7, 11) +
    poly(
      [
        [363, 255],
        [363, 237],
      ],
      label,
      2.7,
    ) +
    arrow(363, 237, 404, 237, label, 2.7, 11);
  s +=
    rule(693, 237, 720, 237, label, 2.6) +
    rule(693, 437, 720, 437, label, 2.6) +
    rule(720, 237, 720, 437, label, 2.6) +
    arrow(720, 312, 768, 312, label, 2.8, 11) +
    rule(772, 184, 772, 410, label, 2.6) +
    arrow(772, 184, 795, 184, label, 2.6, 9) +
    arrow(772, 410, 795, 410, label, 2.6, 9);
  s += classifier();
  s +=
    poly(
      [
        [1183, 184],
        [1214, 184],
        [1214, 410],
        [1173, 410],
      ],
      label,
      2.6,
    ) + arrow(1214, 301, 1252, 301, label, 2.7, 11);
  s +=
    text(1264, 115, "本方接到", 24, K, 655) +
    num(1530, 115, kept, 30, B, "end") +
    text(1264, 170, "传丢", 24, K, 655) +
    num(1530, 170, risk, 30, D, "end");
  s += rect(1264, 212, 266 * (1 - loss), 17, B) + rect(1264 + 266 * (1 - loss), 212, 266 * loss, 17, R);
  s += text(1264, 277, "各号码接球概率", 24, K, 655);
  const order = pass.joint.map((q, i) => [q, pass.mates[i]]).sort((a, b) => b[0] - a[0]);
  for (const [i, [p, shirt]] of order.entries()) {
    const x = 1266 + i * 26.9;
    s +=
      rect(x, 415 - p * 386, 18.8, p * 386, i < 3 ? B : "#90C8BF") +
      num(x + 9.4, 439, shirt, 17, T, "middle", 560);
  }
  s += rule(1264, 415, 1530, 415, B, 1.6) + mid(1397, 494, "神经网络 · 决赛第 4 脚", 20, T, 520);
  // Feature definitions line up with the column groups in the example matrix.
  s +=
    text(70, 583, "接球人排序", 27, B, 720) +
    rule(70, 613, 914, 613, B, 2.1) +
    text(956, 583, "传丢风险", 27, B, 720) +
    rule(956, 613, 1530, 613, B, 2.1);
  const risks = [
    "出球人纵深、距中路距离、最近队友距离",
    "15 米内队友数、最近防守距离、向前空位数",
    "防线纵深、出球人速度、人球距离",
    "球高、球速",
  ];
  for (const [i, g] of groups.entries()) {
    const y = 652 + i * 52;
    s +=
      rect(70, y - 11, 8, 22, g.color) +
      text(96, y, g.name, 23.5, K, 690) +
      text(243, y, g.list, 23.2, K, 505) +
      text(956, y, risks[i], 23.2, K, 505);
  }

  s +=
    rule(70, 844, 1530, 844, M, 1.6) +
    text(70, 873, "整场划分　训练 44 场　校准 9 场　测试 10 场　决赛单独演示", 22, T, 530) +
    end(1530, 873, "队友接球概率 = 本方接到的概率 × 该队友的条件概率", 22, T, 530);
  return {
    id: "01_传球预测模型",
    figure: svg(
      group(0, 7, s),
      "Spark MLlib 出球前预测流程。接球人排序与传丢风险分别估计，再合成各结果的概率。",
    ),
  };
}

function keyLine(x, y, name, c, solid = true) {
  let s = rule(x, y, x + 58, y, c, 4.1, solid ? "" : dash);
  s += solid ? dot(x + 29, y, 9.4, c, stroke(white, 2)) : dot(x + 29, y, 8.8, P, stroke(c, 3.3));
  return s + text(x + 76, y, name, 25, K, 580);
}

function ablation(a) {
  const rows = a.ablation,
    m = a.metrics.mlp;
  assert.equal(rows.length, 4);
  let s =
    text(L, 54, "逐组加入特征后的命中率", 38, K, 730) +
    keyLine(792, 54, "单隐层神经网络", K) +
    keyLine(1087, 54, "逻辑回归", K, false) +
    rule(1305, 35, 1305, 74, M, 2) +
    end(U, 54, n(m.n) + " 脚", 26, T, 585);
  const x = (i) => 195 + i * 341,
    y = (v) => 549 - (v - 0.2) * 681;
  for (let f = 20; f <= 80; f += 10) {
    const yy = y(f / 100);
    s +=
      rule(
        145,
        yy,
        1276,
        yy,
        f === 20 ? GRAY : M,
        f === 20 ? 1.8 : 1.4,
        f === 20 ? "" : 'stroke-dasharray="6 6"',
      ) + num(121, yy, f + "%", 23, T, "end", 500);
  }
  for (const [col, c, faded, label] of [
    ["top1", B, "#46857D", "首选命中率"],
    ["top2", R, "#B55471", "前二命中率"],
  ]) {
    for (const kind of ["lr", "mlp"]) {
      const neural = kind === "mlp";
      const coords = rows.map((r, i) => [x(i), y(r[kind + "_" + col])]);
      s += poly(coords, neural ? c : faded, neural ? 5.5 : 3.8, neural ? "" : 'stroke-dasharray="13 9"');
      for (const [i, [u, v]] of coords.entries()) {
        s += dot(u, v, neural ? 10.8 : 8.7, neural ? c : P, stroke(neural ? P : faded, neural ? 2.5 : 3.2));
        s += text(
          u,
          v + (neural ? -34 : 34),
          pc(rows[i][kind + "_" + col]),
          neural ? 29 : 25,
          neural ? c : faded,
          neural ? 730 : 580,
          "middle",
          "num",
          'paint-order="stroke" ' + stroke(P, 6),
        );
      }
    }
    const yy = y((rows[3]["mlp_" + col] + rows[3]["lr_" + col]) / 2);
    s +=
      text(1305, yy - 11, label, 29, c, 710) +
      text(1305, yy + 34, col === "top2" ? "实际接球人排前二" : "实际接球人排第一", 22, T, 540);
  }
  for (const [i, g] of groups.entries()) {
    s += mid(x(i), 600, (i === 0 ? "" : "＋") + g.name, 27, K, 620);
    s += mid(x(i), 647, (i === 0 ? "" : "累计 ") + rows[i].features + " 项", 23, T, 500);
  }
  const loss = a.alerts.mlp.validation_f1;
  assert.equal(loss.actual, m.failure.positives);
  s += rule(L, 702, U, 702, B, 2.75);
  s +=
    text(L, 762, "神经网络的传丢预测", 30, B, 715) +
    text(L, 833, n(loss.n) + " 脚传球　判定阈值 " + pc(loss.threshold, 0), 24, T, 555);
  s += rule(480, 740, 480, 861, M, 1.8) + rule(1030, 740, 1030, 861, M, 1.8);
  s +=
    text(522, 762, "传丢精确率", 28.5, K, 650) +
    num(982, 762, pc(loss.precision), 39, B, "end") +
    text(522, 833, "预测传丢 " + n(loss.flagged) + " 脚，其中 " + n(loss.tp) + " 脚确实传丢", 23.5, T, 530);
  s +=
    text(1071, 762, "传丢召回率", 28.5, K, 650) +
    num(U, 762, pc(loss.recall), 39, B, "end") +
    text(1071, 833, "实际传丢 " + n(loss.actual) + " 脚，其中 " + n(loss.tp) + " 脚被识别", 23.5, T, 530);
  return {
    id: "02_接球人加法消融与传丢预测",
    figure: svg(s, "接球人首选命中率与前二命中率的加法消融。下方另列传丢精确率和传丢召回率。"),
  };
}

function example(a) {
  const play = a.final[3],
    { options, points } = a.candidate;
  const look = (shirt) => options.find((z) => z.shirt === shirt);
  assert.equal(sum(play.tenths), 1000);
  assert.ok(a.example.percent_point_gap > 0 && a.example.percent_point_gap < 1);
  assert.equal(play.passer, 9);
  assert.equal(play.receiver, 20);
  const scale = 28,
    top = 121,
    bottom = 800,
    left = 70,
    right = 817;
  const project = (x, y) => [461 + scale * x, top + scale * (-y - 6.1)];
  const pos = (p) => project(p.x, p.y);
  const person = (shirt) => points.find((p) => p.id === shirt);
  const actor = pos(person(9));
  let s = text(L, 60, "决赛第二球的第 4 脚传球", 39, K, 730) + end(U, 60, "9 号出球前 0.2 秒", 28, T, 555);
  s += rect(left, top, right - left, bottom - top, field);
  const [xc, yc] = project(0, 0),
    radius = 9.15 * scale;
  const span = Math.sqrt(radius ** 2 - (top - yc) ** 2);
  s +=
    rule(xc, top, xc, bottom, inkLine, 2) +
    `<path d="M ${xc - span} ${top} A ${radius} ${radius} 0 0 0 ${xc + span} ${top}" fill="none" stroke="${inkLine}" stroke-width="2"/>`;
  s +=
    text(101, 168, "阿根廷", 25, D, 690) +
    arrow(201, 168, 265, 168, R, 3.6) +
    end(right - 29, 168, "法国", 24, B, 670);

  for (const shirt of [10, 20]) {
    const p = person(shirt),
      t = look(shirt);
    const minDistance = Math.min(
      ...points.filter((r) => r.id < 0).map((r) => Math.hypot(r.x - p.x, r.y - p.y)),
    );
    assert.ok(Math.abs(minDistance - t.space) < 0.001);
    const radius = scale * t.space;
    s += dot(...pos(p), radius, "#48AD99", 'fill-opacity=".12" stroke="#288B79" stroke-width="2.6"');
  }
  for (const shirt of [10, 20]) {
    const p = person(shirt),
      t = look(shirt);
    const [x, y] = pos(p);
    s += arrow(x, y, ...project(p.x + p.vx, p.y + p.vy), R, 5.5, 16);
    const labelX = shirt === 10 ? 96 : 610;
    const labelY = shirt === 10 ? 445 : 333;
    s +=
      text(labelX, labelY, "接球空间 " + n(t.space, 2) + " 米", 22.6, B, 660) +
      text(labelX, labelY + 39, "速度 " + n(t.run, 2) + " 米/秒", 22.6, D, 660);
  }
  for (const p of points) {
    const [x, y] = pos(p),
      big = p.id > 0;
    s +=
      dot(x, y, big ? 26 : 22, big ? R : B, stroke(white, 2.6)) +
      num(x, y, Math.abs(p.id), big ? 25 : 21, white, "middle", 675);
  }
  s += dot(...actor, 33, "none", stroke(D, 2.8));
  const ball = project(...a.candidate.ball);
  s += dot(ball[0] + 29, ball[1] - 17, 7.6, "#FFBE30", stroke(K, 1.5));
  s +=
    rule(114, 752, 254, 752, T, 2.4) +
    rule(114, 745, 114, 759, T, 2.4) +
    rule(254, 745, 254, 759, T, 2.4) +
    text(267, 752, "5 米", 21, T, 520);
  s +=
    dot(89, 847, 15, "#E0F1EB", stroke("#288B79", 2.6)) +
    text(123, 847, "圆的半径表示到最近对手的距离", 22.3, T, 540) +
    arrow(539, 847, 595, 847, R, 4, 13) +
    text(615, 847, "速度与方向", 23, T, 550);
  const origin = 885,
    axis = 1063,
    length = 330;
  s += heading(origin, 152, 645, "接球与传丢概率", K) + end(U, 152, "合计 100%", 23, T, 540);
  const names = [...play.shirts.map((x) => x + " 号"), "其余 7 人", "传丢"];
  for (const [i, v] of play.parts.entries()) {
    const yy = 269 + i * 111 + (i === 4 ? 29 : 0);
    const actual = play.shirts[i] === play.receiver,
      c = actual ? R : i === 4 ? B : i === 3 ? GRAY : "#433B49";
    if (i === 4) s += rule(origin, yy - 72, U, yy - 72, M, 1.6);
    s += text(origin, yy, names[i], 28, actual ? D : i === 4 ? B : K, 660);
    if (actual) s += text(origin + 77, yy, "实际接球", 20.6, D, 650);
    s +=
      rect(axis, yy - 14, length, 28, "#EEEBEA") +
      rect(axis, yy - 14, (v * length) / 0.3, 28, c) +
      num(U, yy, n(play.tenths[i] / 10, 1) + "%", 34, actual ? D : i === 4 ? B : K, "end");
  }
  s += rule(origin, 798, U, 798, M, 1.7) + text(origin, 847, "10 号与 20 号相差 0.85 个百分点", 27, K, 630);
  return {
    id: "03_决赛第4脚传球选择",
    figure: svg(s, "决赛第二球。10 号接球空间更大，20 号向前跑动更快。实际由 20 号接球。"),
  };
}
function build(a) {
  return [flow(a), ablation(a), example(a)];
}
module.exports = { build };
