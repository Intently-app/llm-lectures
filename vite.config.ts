import { defineConfig, type Plugin } from 'vite';
import { buildFormulas } from './tools/build-formulas.ts';

/** Rebuilds the formula images when src/lessons/formulas.ts changes. */
function formulas(): Plugin {
  const run = async (bust = '') => buildFormulas((await import(new URL(`./src/lessons/formulas.ts${bust}`, import.meta.url).href)).formulas);
  return {
    name: 'formulas',
    async buildStart() { await run(); },
    async handleHotUpdate({ file }) { if (file.endsWith('lessons/formulas.ts')) await run(`?${Date.now()}`); },
  };
}

export default defineConfig({
  base: './',
  plugins: [formulas()],
  build: { target: 'es2023', chunkSizeWarningLimit: 900 },
});
