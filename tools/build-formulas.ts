/** TeX → SVG at build time, so the web page ships no maths library and formulas can go in the video. */
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';
import { theme } from '../src/engine/theme.ts';

/** \cq{…} colours its argument like the query blocks, and so on for every theme colour. */
const hues = ['x', 'w', 'q', 'k', 'v', 's', 'z', 'p', 'bad', 'mute'] as const;
const colours = hues.map((h) => `\\definecolor{${h}}{RGB}{${[1, 3, 5].map((i) => parseInt(theme[h].slice(i, i + 2), 16)).join(',')}}`).join('');
const macros = Object.fromEntries(hues.map((h) => [`c${h}`, [`{\\color{${h}}{#1}}`, 1]]));

export function buildFormulas(formulas: Record<string, string>) {
  const adaptor = liteAdaptor();
  RegisterHTMLHandler(adaptor);
  const doc = mathjax.document('', {
    InputJax: new TeX({ packages: AllPackages, macros, formatError: (_: unknown, e: Error) => { throw e; } }),
    OutputJax: new SVG({ fontCache: 'none' }),
  });
  const out: Record<string, { svg: string; w: number; h: number }> = {};
  for (const [id, tex] of Object.entries(formulas)) {
    let svg: string;
    try { svg = adaptor.innerHTML(doc.convert(colours + tex, { display: true })); }
    catch (e) { throw new Error(`Formula "${id}": ${(e as Error).message}`); }
    const size = svg.match(/width="([\d.]+)ex" height="([\d.]+)ex"/);
    if (!size) throw new Error(`Formula "${id}" has no size`);
    out[id] = { svg: svg.replaceAll('currentColor', theme.ink), w: Number(size[1]), h: Number(size[2]) };
  }
  const dir = new URL('../src/generated/', import.meta.url);
  mkdirSync(dir, { recursive: true });
  writeFileSync(new URL('formulas.json', dir), JSON.stringify(out));
  return Object.keys(out).length;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { formulas } = await import('../src/lessons/formulas.ts');
  console.log(`${buildFormulas(formulas)} formulas → src/generated/formulas.json`);
}
