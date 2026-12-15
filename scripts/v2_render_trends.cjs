// Render the architecture and three high-resolution PNGs and preserve their standalone SVG sources offline.
const fs = require('node:fs')
const path = require('node:path')
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const root = path.resolve(process.env.WORK_DIR || 'work', 'runs', process.env.RUN_ID)
const file = (name) => path.join(root, name)
const {
  graphic,
  cleanPlate,
  motionSheet,
  geometry,
  teamQuadrants,
  architecture,
} = require('../src/v2_dashboard/trends.cjs')
const matches = JSON.parse(fs.readFileSync(file('derived/figures.json'), 'utf8'))
// The only external assets are locally installed, MIT-licensed SVGs from flag-icons.
const regions = {
  364: 'AR',
  363: 'FR',
  371: 'HR',
  374: 'MA',
  361: 'BR',
  50: 'gb-eng',
  366: 'NL',
  365: 'PT',
  52: 'ES',
  57: 'JP',
  377: 'KR',
  370: 'CH',
  51: 'US',
  372: 'SN',
  386: 'AU',
  376: 'PL',
  368: 'DE',
  362: 'BE',
  367: 'DK',
  369: 'UY',
  58: 'MX',
  381: 'EC',
  378: 'TN',
  379: 'CM',
  383: 'GH',
  382: 'SA',
  373: 'IR',
  375: 'RS',
  384: 'gb-wls',
  385: 'CR',
  380: 'CA',
  360: 'QA',
}
function drawFlags() {
  const library = process.env.FLAG_ICONS_DIR || path.dirname(require.resolve('flag-icons/package.json'))
  const flags = {}
  for (const [key, region] of Object.entries(regions)) {
    const source = fs.readFileSync(path.join(library, 'flags', '4x3', region.toLowerCase() + '.svg'))
    flags[key] = 'data:image/svg+xml;base64,' + source.toString('base64')
  }
  assert.equal(
    new Set(Object.values(flags)).size,
    32,
    'Need 32 different flags, including England and Wales',
  )
  fs.copyFileSync(path.join(library, 'LICENSE'), file('images/flag-icons-LICENSE.txt'))
  return flags
}
async function render() {
  for (const folder of ['scratch', 'checks', 'images']) fs.mkdirSync(file(folder), { recursive: true })
  const browser = await chromium.launch({
    ...(process.env.CHROME_EXE ? { executablePath: process.env.CHROME_EXE } : { channel: 'chrome' }),
    headless: true,
    args: [
      '--disable-background-networking',
      '--disable-sync',
      '--disable-component-update',
      '--no-first-run',
      '--disable-gpu',
      '--renderer-process-limit=2',
    ],
    timeout: 120000,
  })
  try {
    const log = {}
    const page = await browser.newPage({
      offline: true,
      viewport: { width: 1600, height: 1700 },
      deviceScaleFactor: 2,
    })
    page.on('pageerror', (e) => console.error('script error', String(e)))
    const animate = process.argv.includes('--motion')
    if (animate) fs.writeFileSync(file('scratch/geometry.json'), JSON.stringify(geometry))
    for (const key of animate ? ['semi', 'final'] : ['semi', 'final', 'team_quadrants', 'architecture']) {
      const match = matches[key]
      if (animate) {
        const series = JSON.parse(fs.readFileSync(file('derived/' + key + '_ticks.json'), 'utf8'))
        assert.equal(series.length, 32)
        const clocks = [{ minute: 0, added: 0, seen: 0 }, ...series]
        for (const [name, svg] of [
          ['base', cleanPlate(match, key === 'final')],
          ['sheet', motionSheet(match, clocks)],
        ]) {
          await page.setContent(
            '<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><body style="margin:0">' +
              svg +
              '</body></html>',
          )
          await page.evaluate(() => document.fonts.ready)
          await page
            .locator('body > svg')
            .screenshot({ path: file('scratch/' + key + '_' + name + '.png'), timeout: 90000 })
        }
        continue
      }
      const svg =
        key === 'architecture'
          ? architecture()
          : key === 'team_quadrants'
            ? teamQuadrants(
                JSON.parse(fs.readFileSync(file('derived/team_quadrants.json'), 'utf8')),
                drawFlags(),
              )
            : graphic(match, key === 'final')
      await page.setContent(
        '<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><body style="margin:0">' +
          svg +
          '</body></html>',
      )
      await page.evaluate(() => document.fonts.ready)
      const status = await page.evaluate(() => {
        const el = document.querySelector('svg'),
          v = el.viewBox.baseVal,
          labels = [...el.querySelectorAll('text')].map((t) => {
            const b = t.getBBox(),
              matrix = el.getScreenCTM().inverse().multiply(t.getScreenCTM())
            const loc = new DOMPoint(b.x, b.y).matrixTransform(matrix)
            return {
              t: t.textContent,
              b: { x: loc.x, y: loc.y, width: b.width * matrix.a, height: b.height * matrix.d },
            }
          })
        const errors = labels.filter(
          ({ b }) => b.x < 0 || b.y < 0 || b.x + b.width > v.width || b.y + b.height > v.height,
        )
        const overlap = []
        const flags = [...el.querySelectorAll('.country image')].map((t) => ({
          t: t.parentNode.dataset.team,
          b: t.getBBox(),
        }))
        labels.push(...flags)
        for (const dot of el.querySelectorAll('.team-point')) {
          const b = dot.getBBox()
          for (const other of labels) {
            const r = other.b
            if (b.x < r.x + r.width && b.x + b.width > r.x && b.y < r.y + r.height && b.y + b.height > r.y)
              overlap.push(['point ' + dot.dataset.id, other.t])
          }
        }
        labels.forEach(({ t, b }, i) =>
          labels.slice(i + 1).forEach(({ t: u, b: r }) => {
            const dx = Math.min(b.x + b.width, r.x + r.width) - Math.max(b.x, r.x)
            const dy = Math.min(b.y + b.height, r.y + r.height) - Math.max(b.y, r.y)
            if (dx > 0 && dy > 2) overlap.push([t, u, dx, dy])
          }),
        )
        return {
          labels: labels.length,
          flags: el.querySelectorAll('.country image').length,
          ticks: [...el.querySelectorAll('.x-tick,.y-tick')].map((t) => t.textContent),
          dots: el.querySelectorAll('.team-point').length,
          time: [...el.querySelectorAll('.time-label')].map((el) => el.textContent),
          codes: [...el.querySelectorAll('.stage')].map((el) => Number(el.dataset.code)),
          goals: [...el.querySelectorAll('.goal')].map((g) => [
            Number(g.dataset.side),
            Number(g.dataset.time),
          ]),
          bars: el.querySelectorAll('.value-bar').length,
          phases: el.querySelectorAll('.stage').length,
          errors,
          overlap,
          bad: /NaN|undefined|Infinity|\[object Object\]/.test(
            el.outerHTML.replace(/data:image\/png;base64,[^"]+/g, 'pixel'),
          ),
        }
      })
      log[key] = status
      console.log(key, JSON.stringify(status).slice(0, 450))
      assert(!status.bad && !status.errors.length && !status.overlap.length, key)
      if (key === 'architecture') {
        assert(status.labels > 15)
      } else if (key === 'team_quadrants') {
        assert.equal(status.flags, 32)
        assert.equal(status.dots, 32)
        assert.equal(status.ticks.length, 14)
        assert(status.ticks.every((x) => /^\d+\.\d$/.test(x)))
      } else {
        assert.deepEqual(
          status.time,
          Array.from({ length: 7 }, (_, i) => i * 15 + '′'),
        )
        assert.deepEqual(
          status.codes,
          match.sides.flatMap((s) => s.phases),
        )
        assert.deepEqual(
          status.goals,
          match.sides.flatMap((team, side) => team.goals.map((ms) => [side, ms])),
        )
        assert.equal(
          status.bars,
          match.sides
            .flatMap((s) => s.bars)
            .flat()
            .filter((v) => v !== null).length,
        )
      }
      fs.writeFileSync(file('images/' + key + '.svg'), svg)
      // Keep a common 3200-pixel width for the larger report figure and a scale-free vector source.
      await page.locator('body > svg').evaluate((el) => {
        const ratio = 1600 / el.viewBox.baseVal.width
        el.setAttribute('width', '1600')
        el.setAttribute('height', String(Math.round(el.viewBox.baseVal.height * ratio)))
      })
      await page.locator('body > svg').screenshot({ path: file('images/' + key + '.png'), timeout: 90000 })
      await page
        .locator('body > svg')
        .screenshot({ path: file('scratch/' + key + '.png'), scale: 'css', timeout: 90000 })
    }
    if (!animate) fs.writeFileSync(file('checks/graphics.json'), JSON.stringify(log, null, 2))
  } finally {
    await browser.close()
  }
}
render().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
