// Same scorer for a live packet stream and for the historical paced benchmark.
// Only this test harness sees reference results. The scoring module takes one packet at a time.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { performance } = require("node:perf_hooks");
const { stream, forecast } = require("../src/v2_dashboard/pass_direct_stream.cjs");

function read(name) {
  return JSON.parse(fs.readFileSync(name, "utf8"));
}
function validateTick(actual, expected) {
  const { loss, joint, ...state } = actual;
  const { loss: y, joint: z, ...ref } = expected;
  assert.deepEqual(state, ref);
  if (state.status !== "scored") return 0;
  assert.equal(joint.length, 10);
  assert.ok(Math.abs(joint.reduce((s, v) => s + v, loss) - 1) < 1e-12);
  const err = Math.max(Math.abs(y - loss), ...z.map((v, i) => Math.abs(v - joint[i])));
  assert.ok(err < 1e-6, "different prediction at " + state.frame + " by " + err);
  return err;
}

function validateScorer(file, spec) {
  const bytes = fs.readFileSync(file);
  const values = new Float64Array(bytes.buffer, bytes.byteOffset, bytes.length / 8);
  const predict = forecast(spec);
  const width = 11 * 12;
  assert.equal(values.length % width, 0);
  let error = 0;
  for (let start = 0; start < values.length; start += width) {
    const field = (i) => values.subarray(start + 11 * i, start + 11 * (i + 1));
    const { joint, loss } = predict(
      Array.from({ length: 10 }, (_, i) => field(i)),
      field(10),
    );
    error = Math.max(error, ...[...joint, loss].map((v, i) => Math.abs(v - field(11)[i])));
  }
  assert.ok(error < 1e-10);
  return { n: values.length / width, max_error: error };
}

function quantiles(rows, key, budget) {
  const a = rows.map((r) => r[key]).sort((x, y) => x - y);
  function at(p) {
    const t = p * (a.length - 1),
      i = Math.floor(t);
    return a[i] + (a[Math.ceil(t)] - a[i]) * (t - i);
  }
  return {
    n: a.length,
    median: at(0.5),
    p95: at(0.95),
    p99: at(0.99),
    maximum: a.at(-1),
    over_frame: a.filter((x) => x > budget).length,
  };
}

function bench(root, trials) {
  const location = (...args) => path.join(root, ...args);
  const spec = read(location("models", "inference.json"));
  const { shirts, expected, fps, max_error_at_five_cuts } = read(location("private", "benchmark.json"));
  const parity = validateScorer(location("private", "port.bin"), spec);
  const messages = fs.readFileSync(location("private", "ticks.jsonl"), "utf8").trimEnd().split("\n");
  const budget = 1000 / fps;
  const status = {};
  assert.equal(messages.length, expected.length);
  const warm = stream(spec, shirts);
  let err = 0;
  for (const [i, s] of messages.entries()) {
    const tick = warm(JSON.parse(s));
    status[tick.status] = (status[tick.status] || 0) + 1;
    err = Math.max(err, validateTick(tick, expected[i]));
  }
  console.log({ parity, status, err });
  if (!trials) return;
  const timer = new Int32Array(new SharedArrayBuffer(4));
  const rows = [],
    seconds = [];
  for (let trial = 1; trial <= trials; trial++) {
    const processFrame = stream(spec, shirts);
    const responses = [];
    const start = performance.now();
    for (let i = 0; i < messages.length; i++) {
      const due = start + i * budget;
      const wait = due - performance.now();
      if (wait > 0) Atomics.wait(timer, 0, 0, wait);
      const before = performance.now();
      const tick = processFrame(JSON.parse(messages[i]));
      const response = JSON.stringify(tick);
      const end = performance.now();
      rows.push({
        trial,
        frame: tick.frame,
        status: tick.status,
        wake_ms: before - due,
        compute_ms: end - before,
        finish_ms: end - due,
      });
      responses.push(response);
    }
    seconds.push((performance.now() - start) / 1000);
    for (const [i, response] of responses.entries())
      err = Math.max(err, validateTick(JSON.parse(response), expected[i]));
  }
  const scored = rows.filter((r) => r.status === "scored");
  const summary = {
    trials,
    frames: messages.length,
    status,
    fps,
    frame_ms: budget,
    seconds,
    n: rows.length,
    all_compute_ms: quantiles(rows, "compute_ms", budget),
    scored_compute_ms: quantiles(scored, "compute_ms", budget),
    all_finish_ms: quantiles(rows, "finish_ms", budget),
    scored_finish_ms: quantiles(scored, "finish_ms", budget),
    model_parity: parity,
    max_stream_error: err,
    max_error_at_five_cuts,
    runtime: [process.version, process.platform, process.arch].join(" "),
    scope:
      "Warm, single-process historical replay. Due-to-JSON includes scheduler wait overrun, decoding a resident JSON packet, 10-frame state, contact check, conditional scores and serialization. No network, disk, video decoding, rendering or Spark scheduling on this path.",
  };
  const csv = [Object.keys(rows[0]), ...rows.map((r) => Object.values(r))].map((r) => r.join(",")).join("\n");
  fs.writeFileSync(location("derived", "latency_frames.csv"), "\uFEFF" + csv + "\n");
  fs.writeFileSync(location("checks", "timing.json"), JSON.stringify(summary, null, 2) + "\n");
  console.log(summary);
}

if (process.argv[2] === "--stdin") {
  const model = read(process.argv[3]);
  const { shirts, homeDirection = 1 } = read(process.argv[4]);
  const update = stream(model, shirts, homeDirection);
  const input = require("node:readline").createInterface({ input: process.stdin, crlfDelay: Infinity });
  input.on("line", (line) => process.stdout.write(JSON.stringify(update(JSON.parse(line))) + "\n"));
} else {
  const trials = Number(process.argv[2] ?? 3);
  assert.ok(Number.isInteger(trials) && trials >= 0);
  bench(process.env.ADD, trials);
}
