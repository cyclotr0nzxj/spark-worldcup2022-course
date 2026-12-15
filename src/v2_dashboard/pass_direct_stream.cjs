// The display's entire per-match state is the roster, two sets of MLlib weights and ten recent packets.
// No browser dependencies, video input, pass schedule, Spark calls or future observations.
const { fround: F, hypot, min, max } = Math;
const clip = (x, a, b) => Math.min(b, Math.max(a, x));
const norm32 = (x, y) => F(Math.sqrt(F(F(x * x) + F(y * y))));

function scorer({ scale, models }) {
  const {
    mean,
    scale: sd,
    layers: [input, width, out],
  } = models[0];
  if (input !== 11 || width !== 16 || out !== 2) throw Error("Unexpected MLlib model");
  // Flatten seed-specific first layers once. Average their output logits.
  const weights = models.map(({ weights: w }) => {
    const columns = Array.from({ length: input }, (_, i) => w.slice(i * width, (i + 1) * width));
    const bias = w.slice(input * width, (input + 1) * width);
    const next = Array.from(
      { length: width },
      (_, j) => w[(input + 1) * width + 2 * j + 1] - w[(input + 1) * width + 2 * j],
    );
    return { columns, bias, next, offset: w.at(-1) - w.at(-2) };
  });
  const x = new Float64Array(input);
  return (values) => {
    for (let j = 0; j < input; j++) x[j] = clip((F(values[j]) - mean[j]) / sd[j], -8, 8);
    let total = 0;
    for (const { columns, bias, next, offset } of weights) {
      total += offset;
      for (let j = 0; j < width; j++) {
        let h = bias[j];
        for (let i = 0; i < input; i++) h += x[i] * columns[i][j];
        total += next[j] / (1 + Math.exp(-h));
      }
    }
    return (total * scale) / weights.length;
  };
}

function contact(now, past) {
  if (now.ball_xyz[2] > 2.4) return "high";
  const factor = 200.2 / (now.video_ms - past.video_ms);
  let first = Infinity,
    second = Infinity,
    actor = -1;
  for (let i = 0; i < 22; i++) {
    const x = now.positions[i][0] - now.ball_xyz[0],
      y = now.positions[i][1] - now.ball_xyz[1];
    const u = past.positions[i][0] - past.ball_xyz[0],
      v = past.positions[i][1] - past.ball_xyz[1];
    const gap = hypot(x + (x - u) * factor, y + (y - v) * factor);
    if (gap < first) {
      second = first;
      first = gap;
      actor = i;
    } else second = min(gap, second);
  }
  return first > 1.8 ? "far" : second - first < 0.35 ? "crowded" : actor;
}

function features(p, q, slot, sign) {
  const home = slot < 11;
  const start = home ? 0 : 11;
  const dt = (q.video_ms - p.video_ms) / 1000;
  const x = q.positions[slot][0] * sign,
    y = q.positions[slot][1] * sign;
  const vx = (x - sign * p.positions[slot][0]) / dt,
    vy = (y - sign * p.positions[slot][1]) / dt;
  const speed = hypot(vx, vy);
  const bx = sign * q.ball_xyz[0],
    by = sign * q.ball_xyz[1];
  const ux = bx - sign * p.ball_xyz[0],
    uy = by - sign * p.ball_xyz[1];
  const ax = F(F(ux) / F(dt)),
    ay = F(F(uy) / F(dt));
  const opponents = [],
    options = [],
    numbers = [];
  let end = -Infinity,
    line = -Infinity,
    pressure = Infinity;
  let nearest = Infinity,
    nearby = 0,
    open = 0;
  for (let j = 0; j < 22; j++) {
    const a = q.positions[j],
      b = p.positions[j];
    if (hypot(a[0] - b[0], a[1] - b[1]) > 12 * dt) return null;
    if (j >= start && j < start + 11) continue;
    const X = a[0] * sign,
      Y = a[1] * sign;
    if (X > end) {
      line = end;
      end = X;
    } else line = max(line, X);
    pressure = min(pressure, hypot(X - x, Y - y));
    opponents.push([X, Y, b[0] * sign, b[1] * sign]);
  }
  for (let j = start; j < start + 11; j++) {
    if (j === slot) continue;
    const X = q.positions[j][0] * sign,
      Y = q.positions[j][1] * sign;
    const X0 = p.positions[j][0] * sign,
      Y0 = p.positions[j][1] * sign;
    const dx = X - x,
      dy = Y - y,
      d = max(0.01, hypot(dx, dy)),
      ex = dx / d,
      ey = dy / d;
    const mx = (X - X0) / dt,
      my = (Y - Y0) / dt;
    let space = Infinity,
      before = Infinity,
      lane = 10;
    for (const [u, v, u0, v0] of opponents) {
      space = min(space, hypot(X - u, Y - v));
      before = min(before, hypot(X0 - u0, Y0 - v0));
      const along = (u - x) * ex + (v - y) * ey;
      if (along > 0.5 && along < d - 0.5) lane = min(lane, Math.abs(ex * (v - y) - ey * (u - x)));
    }
    nearest = min(nearest, d);
    nearby += Number(d <= 15);
    open += Number(space >= 3 && lane >= 1.5 && ex >= 0.5);
    const ahead = (a, b, c) => F(F(a + F(F(F(a - b) / F(dt)) * 0.5)) - c);
    const tx = ahead(X, X0, x),
      ty = ahead(Y, Y0, y);
    const distance = max(norm32(tx, ty), 0.01);
    const align = F(F(F(ax * F(tx / distance)) + F(ay * F(ty / distance))) / max(2, norm32(ax, ay)));
    options.push([
      d,
      min(12, space),
      lane,
      clip(mx * ex + my * ey, -10, 10),
      clip((space - before) / dt, -10, 10),
      (ex * vx + ey * vy) / max(speed, 2),
      clip(F(X - line), -15, 10),
      dx,
      min(10, hypot(mx, my)),
      Number(q.roles[j] === 2),
      align,
    ]);
    numbers.push(j);
  }
  const context = [
    x,
    Math.abs(y),
    nearest,
    nearby,
    min(15, pressure),
    open,
    line - x,
    speed,
    min(20, hypot(bx - x, by - y)),
    min(5, q.ball_xyz[2]),
    min(40, hypot(ux, uy) / dt),
  ];
  return { options, context, numbers };
}

function forecast(spec) {
  const risk = scorer(spec.failure),
    choice = scorer(spec.receiver);
  return (options, context) => {
    const scores = options.map(choice);
    const highest = max(...scores);
    const mass = scores.map((v) => Math.exp(v - highest));
    const loss = 1 / (1 + Math.exp(-risk(context)));
    const share = (1 - loss) / mass.reduce((a, b) => a + b, 0);
    return { joint: mass.map((v) => v * share), loss };
  };
}

function stream(spec, shirts, homeDirection = 1) {
  const predict = forecast(spec);
  const window = [];
  return (p) => {
    const old = window.at(-1),
      frame = p.frame_num;
    if (
      old &&
      (old.frame_num + 1 !== frame ||
        p.period_slots !== old.period_slots ||
        p.video_ms - old.video_ms < 15 ||
        p.video_ms - old.video_ms > 60 ||
        p.ball_source !== old.ball_source ||
        p.sources.some((n, i) => n !== old.sources[i]))
    )
      window.length = 0;
    if (
      !p.ball_source ||
      p.positions.length !== 22 ||
      p.ball_xyz.some((v) => !Number.isFinite(v)) ||
      p.positions.some(
        ([x, y], i) => !p.visibility[i] || !p.sources[i] || !Number.isFinite(x) || !Number.isFinite(y),
      )
    ) {
      window.length = 0;
      return { frame, status: "missing" };
    }
    window.push(p);
    if (window.length > 10) window.shift();
    if (window.length < 10) return { frame, status: "warmup" };
    const slot = contact(p, window[3]);
    if (typeof slot !== "number") return { frame, status: slot };
    const input = features(window[0], p, slot, slot < 11 ? homeDirection : -homeDirection);
    if (!input) return { frame, status: "jump" };
    return {
      frame,
      status: "scored",
      passer: shirts[slot],
      mates: input.numbers.map((i) => Math.abs(shirts[i])),
      ...predict(input.options, input.context),
    };
  };
}
module.exports = { stream, forecast };
