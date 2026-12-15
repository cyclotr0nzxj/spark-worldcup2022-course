// Two print plates from exported, regulation-time aggregates. No network or web app.
const INK = '#211B26',
  SUB = '#675F69',
  PAPER = '#FDFCF9',
  LIGHT = '#DEDADD'
const TEAM = ['#DA0041', '#009D90'],
  LABEL = ['#B4073B', '#006C65']
const PRESS = ['#EA1835', '#A6A5AE']
const safe = (s) => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
const text = (x, y, str, n = 20, c = INK, wt = 500, a = 'start', cls = '', extra = '') =>
  `<text x="${x}" y="${y}" fill="${c}" font-size="${n}" font-weight="${wt}" text-anchor="${a}" dominant-baseline="central" class="${cls}" ${extra}>${safe(str)}</text>`
const rect = (x, y, w, h, c, attrs = '') =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" ${attrs}/>`
const rule = (x, y, x1, y1, c = LIGHT, w = 1, attrs = '') =>
  `<line x1="${x}" y1="${y}" x2="${x1}" y2="${y1}" stroke="${c}" stroke-width="${w}" ${attrs}/>`
const path = (d, c, w = 0, extra = '') =>
  `<path d="${d}" ${w ? `fill="none" stroke="${c}" stroke-width="${w}"` : `fill="${c}"`} ${extra}/>`
const circle = (x, y, r, c, attrs = '') => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" ${attrs}/>`
const rangeName = (index, unit) => `${index * unit}′–${(index + 1) * unit}′`

function marker(x, y, code, n = 1, colour = PRESS[code % 2]) {
  if (code < 0) return ''
  const count = code < 2 ? 2 : 1
  let s = ''
  for (let i = 0; i < count; i++) {
    const left = x + (i - (count - 1) / 2) * 13 * n - 5 * n
    s += path(`M${left} ${y - 10 * n} l${9.5 * n} ${10 * n} l${-9.5 * n} ${10 * n}`, colour, 5.3 * n)
  }
  return s
}

// Both figures use identical scales. A downward bar is the other team's
// positive value. Never turn retreat into the opponent's progress.
const width = 1600,
  height = 1200,
  left = 230,
  right = 1550
const step = (right - left) / 30
const metrics = [
  { label: '推进速度', unit: '米 / 秒', y: 323, max: 3.5, ticks: [1, 2, 3] },
  { label: '压迫强度', unit: '次 / 分钟', y: 775, max: 30, ticks: [10, 20, 30] },
]
const amplitude = 191,
  clockY = 549,
  phaseY = 1016
const styles = ['快推进，高压迫', '快推进，低压迫', '慢推进，高压迫', '慢推进，低压迫']

function heading({ sides, scores }, final) {
  const mid = width / 2
  let art = text(40, 64, final ? '2022 世界杯决赛' : '2022 世界杯半决赛', 26, INK, 680)
  art += text(mid - 125, 60, sides[0].team, 50, LABEL[0], 780, 'end')
  art += text(mid + 125, 60, sides[1].team, 50, LABEL[1], 780)
  if (!scores) return art + text(40, 104, 'Spark 历史流回放', 19, SUB, 500)
  art += text(mid, 58, scores['4'].join(' : '), 71, INK, 900, 'middle', 'score')
  if (final) {
    art += text(mid, 124, '加时后', 19, SUB, 500, 'middle')
    art += text(right, 64, '90′　' + scores['2'].join(' : '), 24, SUB, 570, 'end', 'num')
  }
  return art
}

function bars(sides, field) {
  const { y, max, label, unit, ticks } = metrics[field],
    barWidth = step * 0.9375
  let art = text(39, y - 19, label, 30, INK, 735) + text(40, y + 23, unit, 22, SUB, 500)
  for (const sign of [-1, 1]) {
    for (const value of ticks) {
      const tick = y + (sign * value * amplitude) / max
      art += rule(left - 7, tick, left, tick, '#BDB7BD', 1.5)
      art += text(left - 16, tick, value.toFixed(1), 20, SUB, 480, 'end', 'num scale-label')
    }
  }
  art += rule(left, y, right, y, '#BDB7BD', 1.4)
  for (const [side, team] of sides.entries()) {
    if (team.bars.length !== 30) throw Error('Expected 30 fixed bins')
    for (const [index, row] of team.bars.entries()) {
      const value = row[field]
      if (value === null) continue
      if (!(value > 0 && value <= max)) throw Error('Out of scale ' + value)
      const x = left + step * (index + 0.5)
      const length = (amplitude * value) / max
      art += rect(
        x - barWidth / 2,
        side === 0 ? y - length : y,
        barWidth,
        length,
        TEAM[side],
        `class="value-bar" data-side="${side}" data-bin="${index}" data-field="${field}"`,
      )
    }
  }
  return art
}

// Use an outlined football as a vector. Its centre stays on
// the precise event time even when two minute captions need opposite anchors.
function football(x, y, color) {
  let icon = circle(0, 0, 9.65, PAPER, `stroke="${color}" stroke-width="1.65"`)
  icon += path('M0 -4.7 L4.47 -1.45 L2.76 3.8 L-2.76 3.8 L-4.47 -1.45 Z', color)
  for (let i = 0; i < 5; i++) {
    icon += `<g transform="rotate(${i * 72})">${path('M0 -4.3 L0 -8', color, 1.1)}${path('M-3.45 -8.55 Q0 -10.2 3.45 -8.55 L0 -6.65 Z', color)}</g>`
  }
  return `<g transform="translate(${x} ${y})" class="goal-icon">${icon}</g>`
}

function goals(sides) {
  let art = ''
  for (const [side, team] of sides.entries()) {
    const y = clockY + (side === 0 ? -31 : 31),
      color = LABEL[side]
    const points = team.goals.map((ms) => left + ((right - left) * ms) / 5400000)
    for (const [i, x] of points.entries()) {
      const before = points[i + 1] - x < 57 || x > right - 48
      const minute = Math.floor(team.goals[i] / 60000) + 1
      const caption = text(
        x + (before ? -17 : 17),
        y,
        minute + '′',
        20,
        color,
        690,
        before ? 'end' : 'start',
        'num goal-minute',
      )
      const description = safe(team.team + ' ' + minute + '′ 进球')
      art += `<g class="goal" data-side="${side}" data-time="${team.goals[i]}" aria-label="${description}">${football(x, y, color)}${caption}</g>`
    }
  }
  return art
}

function clock() {
  let art = text(40, clockY, '每柱 3 分钟', 21, SUB, 520)
  for (let m = 0; m <= 90; m += 15) {
    art += text(left + (step * m) / 3, clockY, m + '′', 25, INK, 700, 'middle', 'num time-label')
  }
  return art
}

function phases(sides) {
  let art = ''
  for (const [side, { team, phases }] of sides.entries()) {
    const y = phaseY + 66 * side
    art += text(40, y, team, 26, LABEL[side], 680)
    if (phases.length !== 6) throw Error('Expected six 15-minute phases')
    for (const [i, code] of phases.entries()) {
      const x = left + 5 * step * (i + 0.5),
        label = rangeName(i, 15)
      const title = team + ' ' + label + ' ' + (styles[code] || '样本不足')
      art += `<g class="stage" data-code="${code}" data-phase="${i}" data-side="${side}" aria-label="${safe(title)}">${marker(x, y, code, 1.38)}</g>`
    }
  }
  return art
}

function legend() {
  const y = 1156
  let art = rule(40, 1120, right, 1120, LIGHT, 1.25)
  art += text(40, y, '战术阶段', 22, INK, 680)
  art += marker(left + 8, y, 2, 0.92, INK) + text(left + 31, y, '慢推进', 22, INK, 580)
  art += marker(left + 155, y, 0, 0.92, INK) + text(left + 185, y, '快推进', 22, INK, 580)
  art += circle(left + 312, y, 9, PRESS[0]) + text(left + 335, y, '高压迫', 22, INK, 580)
  art += circle(left + 509, y, 9, PRESS[1]) + text(left + 532, y, '低压迫', 22, INK, 580)
  art += text(right, y, '按对手可观测控球时间折算压迫强度。样本不足或非正值留白。', 19, SUB, 460, 'end')
  return art
}

function graphic(match, final) {
  const desc =
    match.sides.map((s) => s.team).join('对') +
    '。前 90 分钟，每柱 3 分钟，每段 15 分钟。足球标注进球，双箭头快推进，单箭头慢推进，红色高压迫，灰色低压迫。'
  const art =
    heading(match, final) +
    bars(match.sides, 0) +
    clock() +
    goals(match.sides) +
    bars(match.sides, 1) +
    phases(match.sides) +
    legend()
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="${safe(desc)}">
    <style>
      svg{display:block;font-family:"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
      .num{font-family:"Helvetica Neue",Arial,sans-serif;font-variant-numeric:tabular-nums}
      .score{font-family:"Arial Black","Helvetica Neue",Arial,sans-serif;letter-spacing:-3px}
    </style>
    ${rect(0, 0, width, height, PAPER)}${art}</svg>`
}
function cleanPlate(match, final) {
  const sides = match.sides.map(({ team }) => ({
    team,
    goals: [],
    bars: Array.from({ length: 30 }, () => [null, null]),
    phases: Array(6).fill(-1),
  }))
  return graphic({ sides }, final)
}

// Rasterise the same type, phase and score glyphs once at double resolution.
// No future score, symbol or action is drawn in a live frame.
function motionSheet(match, snapshots) {
  const blank = cleanPlate(match, false)
  let art = ''
  for (let a = 0; a < 4; a++)
    for (let b = 0; b < 4; b++) {
      art += text(140 + b * 280, 60 + a * 120, a + ' : ' + b, 71, INK, 900, 'middle', 'score')
    }
  for (let code = 0; code < 4; code++) art += marker(1190 + code * 88, 62, code, 1.38)
  for (const [index, clock] of snapshots.entries()) {
    const x = 500 * (index % 3),
      y = 524 + Math.floor(index / 3) * 62
    const minute = clock.closed ? (clock.minute === 45 ? '中场' : '90′') : clock.minute + '′'
    art += text(x + 85, y, minute, 30, INK, 720, 'end', 'num')
    art += text(x + 131, y, '新增', 21, SUB, 500)
    art += text(x + 233, y, String(clock.added), 24, INK, 720, 'end', 'num')
    art += text(x + 244, y, '段', 21, SUB, 500)
    art += text(x + 302, y, '累计', 21, SUB, 500)
    art += text(x + 427, y, String(clock.seen), 24, INK, 720, 'end', 'num')
    art += text(x + 438, y, '段', 21, SUB, 500)
  }
  return blank.slice(0, blank.indexOf('</style>') + 8) + rect(0, 0, width, height, PAPER) + art + '</svg>'
}
module.exports = {
  graphic,
  cleanPlate,
  motionSheet,
  geometry: {
    width,
    height,
    left,
    right,
    step,
    metrics,
    amplitude,
    clockY,
    phaseY,
    colors: TEAM,
    paper: PAPER,
  },
}

// Downweight extreme values visually without discarding any measured stage.
// Label offsets are fixed for these 32 teams. Points always use linear, unrounded
// coordinates. Each value places the flag centre and sets the name's side.
const callouts = {
  52: [36, 0],
  368: [36, 0],
  58: [36, 0],
  50: [36, 0],
  382: [-36, 0, -1],
  367: [36, 0],
  375: [-6, -96, -1],
  381: [-54, -80, -1],
  362: [-39, 0, -1],
  380: [9, -32],
  371: [-25, -117, -1],
  51: [-15, -99, -1],
  369: [37, 0],
  370: [22, -46],
  384: [-40, -7, -1],
  361: [21, -34],
  363: [-37, 24, -1],
  364: [-36, 20, -1],
  383: [62, 51],
  366: [30, 95, -1],
  378: [-32, -40, -1],
  379: [23, -40],
  360: [24, 61],
  372: [-103, 46, -1],
  365: [-35, 5, -1],
  386: [-39, 4, -1],
  373: [36, 0],
  57: [-36, 0, -1],
  377: [14, 52],
  385: [-36, 0, -1],
  374: [36, 0],
  376: [36, 0],
}
function teamQuadrants(data, flags) {
  const x0 = 106,
    x1 = 1530,
    top = 172,
    bottom = 1072
  const x = (v) => x0 + ((x1 - x0) * (v - 0.45)) / 0.75,
    y = (v) => top + ((bottom - top) * (18.4 - v)) / 11.2
  const mx = x(data.medians.speed),
    my = y(data.medians.intensity)
  let art = rect(0, 0, 1600, 1200, PAPER)
  art += text(48, 50, '2022 世界杯球队战术分类', 43, INK, 780)
  art += text(1540, 52, '32 队　64 场　常规时间', 25, SUB, 540, 'end')
  art += text(49, 111, '压迫强度（次 / 分钟）', 24, SUB, 580)
  art += text(
    1540,
    111,
    `球队中位数　推进速度 ${data.medians.speed.toFixed(1)} 米 / 秒　压迫强度 ${data.medians.intensity.toFixed(1)} 次 / 分钟`,
    23,
    SUB,
    540,
    'end',
  )
  for (let i = 5; i <= 12; i++) {
    const v = i / 10
    art += rule(x(v), top, x(v), bottom, '#E8E5E3', 1)
    art += text(x(v), bottom + 30, v.toFixed(1), 21, SUB, 520, 'middle', 'num x-tick')
  }
  for (let i = 8; i <= 18; i += 2) {
    art += rule(x0, y(i), x1, y(i), '#E8E5E3', 1)
    art += text(x0 - 18, y(i), i.toFixed(1), 21, SUB, 520, 'end', 'num y-tick')
  }
  art += rule(mx, top, mx, bottom, '#8E878B', 1.75) + rule(x0, my, x1, my, '#8E878B', 1.75)
  for (const code of [0, 1, 2, 3]) {
    const xLabel = code < 2 ? (x1 + mx) / 2 : (x0 + mx) / 2,
      yLabel = code % 2 === 0 ? 157 : 1152
    const label = styles[code].replace('，', ' · ') + '　' + data.counts[code] + ' 队'
    art += text(xLabel, yLabel, label, 26, code % 2 === 0 ? '#972641' : '#066C66', 720, 'middle')
  }
  art += text(mx, 1152, '推进速度（米 / 秒）', 25, INK, 620, 'middle')
  let dots = '',
    labels = ''
  for (const row of data.teams) {
    const { team_id: id, name, speed, intensity, code } = row
    const xx = x(speed),
      yy = y(intensity)
    if (xx < x0 || xx > x1 || yy < top || yy > bottom) throw Error('Adjust plot range for ' + name)
    const [dx, dy, sign = 1] = callouts[id]
    const fx = xx + dx,
      fy = yy + dy
    const title = `${name}（${row.matches} 场）　${speed.toFixed(1)} 米/秒　${intensity.toFixed(1)} 次/分钟　${styles[code]}`
    const length = Math.hypot(dx, dy)
    art += rule(xx, yy, fx - (22 * dx) / length, fy - (22 * dy) / length, '#827C83', 1.6)
    dots += circle(
      xx,
      yy,
      ['378', '379'].includes(id) ? 3.3 : 5.4,
      code % 2 === 0 ? '#AA1542' : '#007E75',
      `class="team-point" data-id="${id}" stroke="${PAPER}" stroke-width="1.1"`,
    )
    labels += `<g class="country" data-team="${id}" data-code="${code}"><title>${safe(title)}</title>`
    labels += rect(fx - 20.5, fy - 15.5, 41, 31, '#C8C4C2')
    labels += `<image x="${fx - 20}" y="${fy - 15}" width="40" height="30" href="${flags[id]}"/>`
    labels += text(
      fx + sign * 27,
      fy,
      name,
      23,
      INK,
      620,
      sign === 1 ? 'start' : 'end',
      'team-name',
      'paint-order="stroke" stroke="#FDFCF9" stroke-width="5" stroke-linejoin="round"',
    )
    labels += '</g>'
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1200" width="1600" height="1200" role="img" aria-label="32 队战术分类。圆点按推进速度与压迫强度的实测值定位，国旗与队名为标注。"><style>svg{display:block;font-family:"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}.num{font-family:"Helvetica Neue",Arial,sans-serif;font-variant-numeric:tabular-nums}</style>${art}${dots}${labels}</svg>`
}
module.exports.teamQuadrants = teamQuadrants

// The diagram follows real file boundaries. The replay starts from clip evidence.
function architecture() {
  const teal = '#006C65',
    wine = '#AE003C'
  const heading = (a, b, label) => rule(a, 95, b, 95, teal, 3) + text(a, 51, label, 36, teal, 750)
  const flow = (a, y, b) =>
    rule(a, y, b, y, '#837E82', 2.8) +
    path(`M${b - 12} ${y - 8}L${b} ${y}L${b - 12} ${y + 8}`, '#837E82', 3)
  const block = (x, y, a, b, c = INK) => text(x, y, a, 29, c, 720) + text(x, y + 47, b, 23, SUB, 510)
  let art = rect(0, 0, 1600, 508, PAPER)
  art += heading(42, 389, '湖仓') + heading(454, 1147, '计算引擎') + heading(1203, 1555, '看板')
  art += block(42, 202, '片段紧凑张量表', '一行保留一段完整轨迹')
  art += text(42, 329, '87,939 行', 37, INK, 750) + text(42, 383, '每行最多 144 帧', 24, SUB, 520)
  art += flow(334, 262, 412)
  art += block(454, 205, '片段内特征提取', 'Arrow 批次与数组计算')
  art += text(454, 322, '86,634 段', 32, INK, 700) + text(454, 377, '此步零 Shuffle', 24, teal, 660)
  art += rule(695, 260, 764, 260, '#837E82', 2.8) + rule(764, 182, 764, 342, '#837E82', 2.8)
  art += flow(764, 182, 805) + flow(764, 342, 805)
  art +=
    block(832, 164, '批处理', '半场去重与区间汇总', teal) +
    block(832, 324, '历史回放', '去重，按比赛和半场更新', wine)
  art += flow(1108, 182, 1172) + flow(1108, 342, 1172)
  art +=
    block(1203, 164, '静态结果', '球队四象限与两场走势') + block(1203, 324, '动态结果', '更新 64 场，展示两场')
  art += rule(42, 425, 1555, 425, LIGHT, 1.6)
  art +=
    text(42, 467, '共同计算规则', 24, teal, 720) +
    text(
      250,
      467,
      '按源帧拼接，汇总位移、可观测时长和施压次数，再计算 3 分钟走势与 15 分钟阶段。',
      24,
      INK,
      530,
    )
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 508" width="1600" height="508" role="img" aria-label="湖仓保留完整片段。计算引擎提取状态，分别做批处理和分批回放。看板读取表和快照。"><style>svg{display:block;font-family:"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}</style>${art}</svg>`
}
module.exports.architecture = architecture
