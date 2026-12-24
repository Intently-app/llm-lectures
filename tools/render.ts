/**
 * Render lectures without opening the app.
 *
 *   npm run render -- softmax                     every step as its own 4K clip
 *   npm run render -- softmax --step 3,5          some steps
 *   npm run render -- softmax --whole             the whole lecture in one file
 *   npm run render -- softmax --stills            one PNG of each finished step (quick visual check)
 *   npm run render -- attention softmax heads     several lectures, one after the other
 *   options: --mid (also a still halfway through each step)  --at 0.4,0.7 (only stills at these shares of the step)  --width 1920  --fps 30  --no-text  --out <folder>
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { readdir, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import puppeteer from 'puppeteer-core';
import { createServer } from 'vite';

const { values: o, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    step: { type: 'string' }, whole: { type: 'boolean' }, stills: { type: 'boolean' }, mid: { type: 'boolean' }, at: { type: 'string' },
    width: { type: 'string' }, fps: { type: 'string', default: '60' }, 'no-text': { type: 'boolean' }, out: { type: 'string', default: 'out' },
  },
});
const lessons = positionals;
if (!lessons.length) { console.error('Which lecture? For example: npm run render -- softmax'); process.exit(1); }
const width = Number(o.width ?? (o.stills ? 1280 : 3840)), fps = Number(o.fps);
const out = resolve(o.out!);
mkdirSync(out, { recursive: true });

const server = await createServer({ server: { port: 0, hmr: false }, logLevel: 'error' });
await server.listen();
const browser = await puppeteer.launch({
  channel: 'chrome', headless: true, protocolTimeout: 3_600_000,
  downloadBehavior: { policy: 'allow', downloadPath: out },
  args: ['--use-angle=metal', '--enable-gpu', '--hide-scrollbars'],
});
let failed = false;
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => { failed = true; console.error('page error:', (e as Error).message); });
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warn') console.error(`page ${m.type()}:`, m.text()); });
  for (const lesson of lessons) {
  await page.goto(`${server.resolvedUrls!.local[0]}?lesson=${lesson}&clean`);
  await page.waitForFunction(() => window.lectures, { timeout: 30_000 });
  const steps = await page.evaluate(() => window.lectures!.steps());
  console.log(`${lesson}: ${steps.length} steps, GPU: ${await page.evaluate(() => window.lectures!.gpu())}`);
  const chosen = o.step ? o.step.split(',').map((n) => steps[Number(n) - 1]) : steps;

  if (o.stills) {
    for (const s of chosen) {
      for (const [suffix, t] of (o.at ? o.at.split(',').map((a) => [`-at${a}`, s.start + (s.settled - s.start) * Number(a)]) : o.mid ? [['-mid', (s.start + s.settled) / 2], ['', s.settled]] : [['', s.settled]]) as Array<[string, number]>) {
        const png = await page.evaluate((time, w) => window.lectures!.still(time, w), t, width);
        writeFileSync(join(out, `${s.file}${suffix}.png`), Buffer.from(png.split(',')[1], 'base64'));
      }
    }
    console.log(`${chosen.length} steps → ${out}`);
  } else {
    const jobs = o.whole
      ? [{ from: 0, to: await page.evaluate(() => window.lectures!.duration()), file: await page.evaluate(() => window.lectures!.name()) }]
      : chosen.map((s) => ({ from: s.start, to: s.end, file: s.file }));
    for (const j of jobs) {
      const t0 = Date.now();
      await page.evaluate((job, opts) => window.lectures!.save(job, job.file, opts), j, { width, fps, hud: !o['no-text'] });
      const path = join(out, `${j.file}.mp4`);
      while ((await readdir(out)).some((f) => f.endsWith('.crdownload')) || !(await stat(path).catch(() => null))?.size) await new Promise((r) => setTimeout(r, 100));
      console.log(`${j.file}.mp4  ${(j.to - j.from).toFixed(1)} s of video in ${((Date.now() - t0) / 1000).toFixed(1)} s, ${((await stat(path)).size / 1e6).toFixed(1)} MB`);
    }
  }
  }
} finally {
  await browser.close();
  await server.close();
}
process.exit(failed ? 1 : 0);
