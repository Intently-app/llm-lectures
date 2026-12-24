import { execFileSync } from 'node:child_process';
import { defineConfig, type Plugin } from 'vite';

/** Rebuilds the formula images at the start and whenever a lecture's formulas.ts changes. */
function formulas(): Plugin {
  const run = () => { execFileSync(process.execPath, ['tools/build-formulas.ts'], { cwd: import.meta.dirname, stdio: 'inherit' }); };
  return {
    name: 'formulas',
    buildStart: run,
    handleHotUpdate({ file }) { if (file.endsWith('formulas.ts')) run(); },
  };
}

export default defineConfig({
  base: './',
  plugins: [formulas()],
  build: { target: 'es2023', chunkSizeWarningLimit: 1000 },
});
