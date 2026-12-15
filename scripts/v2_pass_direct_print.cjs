// Offline static rendering. Usage: node scripts/v2_pass_direct_print.cjs figure_data.json OUT_DIR
const { chromium } = require("playwright-core");
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const { build } = require("../src/v2_dashboard/pass_direct_plates.cjs");
const input = path.resolve(process.argv[2] || path.join(process.env.ADD, "derived", "figure_data.json"));
const target = path.resolve(process.argv[3] || process.env.KIT);
const stage = path.resolve(process.env.PROOF || path.join(process.env.ADD || target, "figures", "previews"));
const charts = path.join(target, "02_静态图"),
  vectors = path.join(target, "05_代码", "矢量图");
for (const dir of [stage, charts, vectors]) fs.mkdirSync(dir, { recursive: true });
const data = JSON.parse(fs.readFileSync(input, "utf8"));
const selection = process.argv.slice(4);
const chosen = (k) => selection.length === 0 || selection.some((s) => k.startsWith(s));

async function inspect(page, w, h) {
  return page.evaluate(
    async ([width, height]) => {
      await document.fonts.ready;
      for (const el of document.querySelectorAll("svg image")) {
        const img = new Image();
        img.src = el.getAttribute("xlink:href") || el.getAttribute("href");
        await img.decode();
      }
      const boxes = Array.from(document.querySelectorAll("svg text"), (el) => {
        const { left, right, top, bottom } = el.getBoundingClientRect();
        return { left, right, top, bottom, t: el.textContent };
      });
      const out = boxes.filter(
        (b) =>
          b.left < 0 ||
          b.top < 0 ||
          b.right > width ||
          b.bottom > height ||
          /undefined|NaN|Infinity|\bnull\b/.test(b.t),
      );
      const clashes = [];
      for (const [i, a] of boxes.entries())
        for (const b of boxes.slice(i + 1)) {
          const dx = Math.min(a.right, b.right) - Math.max(a.left, b.left);
          const dy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
          if (dx > 1.5 && dy > 4) clashes.push([a.t, b.t, Math.round(dx), Math.round(dy)]);
        }
      return { text: boxes.length, images: document.querySelectorAll("svg image").length, clashes, out };
    },
    [w, h],
  );
}

async function render() {
  const items = build(data).map((entry) => [charts, entry.id, entry.figure, 1600, 900, "F"]);
  assert.equal(items.length, 3);
  const browser = await chromium.launch({
    ...(process.env.CHROME_EXE ? { executablePath: process.env.CHROME_EXE } : { channel: "chrome" }),
    headless: true,
    args: [
      "--disable-background-networking",
      "--disable-sync",
      "--no-first-run",
      "--disable-component-update",
      "--disable-gpu",
      "--renderer-process-limit=2",
    ],
    timeout: 180000,
  });
  const results = [],
    errors = [];
  try {
    const page = await browser.newPage({
      offline: true,
      deviceScaleFactor: 2,
      viewport: { width: 1600, height: 900 },
    });
    page.setDefaultTimeout(120000);
    page.on("pageerror", (e) => errors.push(e.message));
    for (const [dir, id, art, w, h, mode] of items) {
      const key = mode + id.slice(0, 2);
      if (!chosen(key)) continue;
      const file = path.join(dir, id);
      fs.writeFileSync(path.join(vectors, id + ".svg"), art);
      await page.setViewportSize({ width: w, height: h });
      await page.setContent(
        '<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><style>*{margin:0}svg{display:block}</style><body>' +
          art +
          "</body></html>",
      );
      const check = await inspect(page, w, h);
      results.push({ key, id, ...check });
      console.log(key, JSON.stringify(check));
      await page.screenshot({ path: file + ".png", type: "png", timeout: 120000 });
      const width = 1080,
        height = Math.round((h * width) / w);
      await page.setViewportSize({ width, height });
      await page.evaluate(
        ([width, height]) => {
          const s = document.querySelector("svg");
          s.setAttribute("width", width);
          s.setAttribute("height", height);
        },
        [width, height],
      );
      await page.screenshot({
        path: path.join(stage, key + ".jpg"),
        type: "jpeg",
        quality: 95,
        scale: "css",
        timeout: 120000,
      });
    }
    if (!selection.length)
      fs.writeFileSync(
        path.join(stage, "geometry.json"),
        JSON.stringify({ results, errors }, null, 2) + "\n",
      );
    assert.ok(
      !results.some((r) => r.clashes.length || r.out.length) && !errors.length,
      "Inspect text collisions and overflow",
    );
  } finally {
    await browser.close();
  }
}
render().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
