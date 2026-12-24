import './style.css';
import formulas from './generated/formulas.json';
import { download, exportMp4 } from './engine/exporter.ts';
import { Player } from './engine/player.ts';
import { Stage } from './engine/stage.ts';
import { loadFonts } from './engine/text.ts';
import { extras, lessons } from './lessons/index.ts';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>('canvas');
const params = new URLSearchParams(location.search);

const stage = new Stage(canvas);
let player: Player | undefined;
let shownStep = -1;

const fileName = (step?: number) => {
  const p = player!, n = [...lessons, ...extras].find((l) => l.id === p.lesson.id)!.n;
  return step === undefined ? `${n}-${p.lesson.id}` : `${n}-${p.lesson.id}-${String(step + 1).padStart(2, '0')}-${p.lesson.steps[step].id}`;
};

function fit() {
  const { clientWidth: w, clientHeight: h } = $('stage');
  const width = Math.max(320, Math.floor(Math.min(w, (h * 16) / 9)));
  stage.setSize(width, Math.floor((width * 9) / 16), Math.min(2, devicePixelRatio));
}

async function open(id: string, step = 0, finished = false) {
  const entry = [...lessons, ...extras].find((l) => l.id === id) ?? lessons[0];
  $('status').textContent = 'Loading…';
  const lesson = await entry.load();
  player?.dispose();
  player = await Player.create(stage, lesson, formulas);
  $<HTMLSelectElement>('lesson').value = entry.id;
  $('steps').replaceChildren(...lesson.steps.map((s, i) => {
    const b = document.createElement('button');
    b.title = `${i + 1}. ${s.title || 'The map'}`;
    b.setAttribute('aria-label', b.title);
    b.onclick = () => player!.go(i);
    return b;
  }));
  player.go(step, finished);
  shownStep = -1;
  $('status').textContent = '';
}

/** Presenter panel: notes and sliders for the current step. */
function showStep() {
  const p = player!, s = p.lesson.steps[p.step];
  if (shownStep !== p.step) {
    shownStep = p.step;
    $('step-count').textContent = `Step ${p.step + 1} of ${p.lesson.steps.length}`;
    $('step-title').textContent = s.title || 'The map';
    $('notes').textContent = s.notes;
    history.replaceState(null, '', `?lesson=${p.lesson.id}&step=${p.step + 1}`);
    const from = (id?: string) => (id ? p.lesson.steps.findIndex((x) => x.id === id) : 0);
    $('controls').replaceChildren(...(p.lesson.controls ?? []).filter((c) => p.step >= from(c.from)).map((c) => {
      const label = document.createElement('label'), out = document.createElement('output'), input = document.createElement('input');
      label.append(c.label, out, input);
      Object.assign(input, { type: 'range', min: c.min, max: c.max, step: c.step });
      input.dataset.ch = c.ch;
      input.oninput = () => { p.overrides[c.ch] = input.valueAsNumber; };
      return label;
    }));
  }
  const now = { ...p.timeline.at(p.time), ...p.overrides };
  for (const input of $('controls').querySelectorAll('input')) {
    const v = now[input.dataset.ch!];
    if (document.activeElement !== input || !(input.dataset.ch! in p.overrides)) input.value = String(v);
    (input.previousElementSibling as HTMLOutputElement).value = v.toFixed(2);
  }
  [...$('steps').children].forEach((b, i) => {
    const done = i < p.step ? 1 : i > p.step ? 0 : (p.time - p.span.start) / (p.span.settled - p.span.start);
    (b as HTMLElement).style.setProperty('--p', `${(done * 100).toFixed(1)}%`);
    b.toggleAttribute('aria-current', i === p.step);
  });
}

let last = performance.now();
function loop(now: number) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (player && !player.busy) { player.tick(dt); showStep(); }
  requestAnimationFrame(loop);
}

const clean = (on = !document.body.classList.contains('clean')) => { document.body.classList.toggle('clean', on); fit(); };

addEventListener('keydown', (e) => {
  if (!player || player.busy || $<HTMLDialogElement>('export-dialog').open || e.metaKey || e.ctrlKey) return;
  if (e.target instanceof HTMLSelectElement || (e.target instanceof HTMLInputElement && e.key.startsWith('Arrow'))) return;
  const actions: Record<string, () => void> = {
    ArrowRight: () => player!.next(), ' ': () => player!.next(), PageDown: () => player!.next(),
    ArrowLeft: () => player!.previous(), PageUp: () => player!.previous(),
    r: () => player!.go(player!.step), h: () => clean(), t: () => { player!.hudVisible = !player!.hudVisible; },
    c: () => { player!.view = { az: 0, el: 0, zoom: 0, panX: 0, panY: 0 }; },
    f: () => { void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()); },
  };
  const act = actions[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (act) { e.preventDefault(); act(); }
});

canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', (e) => {
  if (!player || !e.buttons) return;
  const v = player.view, h = canvas.clientHeight;
  if (e.buttons === 2 || e.shiftKey) { v.panX -= (e.movementX / h) * 0.46; v.panY += (e.movementY / h) * 0.46; }
  else { v.az -= (e.movementX / h) * 160; v.el += (e.movementY / h) * 160; }
});
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('wheel', (e) => { e.preventDefault(); if (player) player.view.zoom = Math.max(-1.6, Math.min(1.2, player.view.zoom + e.deltaY * 0.0012)); }, { passive: false });

$('prev').onclick = () => player?.previous();
$('next').onclick = () => player?.next();
$('hide').onclick = () => clean(true);
$<HTMLSelectElement>('lesson').append(...lessons.map((l) => new Option(`${l.n}. ${l.title}`, l.id)));
$<HTMLSelectElement>('lesson').onchange = (e) => { const s = e.target as HTMLSelectElement; s.blur(); void open(s.value); };

async function save(range: { from: number; to: number }, name: string, o: { width: number; fps: number; hud: boolean }) {
  const p = player!;
  try {
    download(await exportMp4(p, { ...range, ...o, onProgress: (x) => { $('status').textContent = `Exporting ${name}: ${Math.round(x * 100)}%`; } }), `${name}.mp4`);
    $('status').textContent = '';
  } catch (e) {
    $('status').textContent = `Export failed: ${(e as Error).message}`;
    throw e;
  } finally { fit(); }
}
const dialog = $<HTMLDialogElement>('export-dialog');
$('export').onclick = () => { dialog.returnValue = ''; dialog.showModal(); };
dialog.onclose = () => {
  if (dialog.returnValue !== 'go' || !player) return;
  const f = new FormData(dialog.querySelector('form')!), p = player;
  const whole = f.get('what') === 'all';
  void save(whole ? { from: 0, to: p.timeline.duration } : { from: p.span.start, to: p.span.end }, whole ? fileName() : fileName(p.step),
    { width: Number(f.get('size')), fps: Number(f.get('fps')), hud: f.has('hud') });
};

/** Used by tools/render.ts. */
const api = {
  steps: () => player!.lesson.steps.map((s, i) => ({ id: s.id, file: fileName(i), ...player!.timeline.spans[i] })),
  duration: () => player!.timeline.duration,
  name: () => fileName(),
  gpu: () => { const gl = stage.renderer.getContext(); const x = gl.getExtension('WEBGL_debug_renderer_info'); return x ? String(gl.getParameter(x.UNMASKED_RENDERER_WEBGL)) : 'unknown'; },
  still(t: number, width: number, overrides: Record<string, number> = {}) {
    player!.busy = true;
    stage.setSize(width, (width * 9) / 16, 1, false);
    player!.renderAt(t, overrides);
    return canvas.toDataURL('image/png');
  },
  calls: () => stage.renderer.info.render.calls,
  save,
};
declare global { interface Window { lectures?: typeof api } }

new ResizeObserver(fit).observe($('stage'));
await loadFonts();
await open(params.get('lesson') ?? lessons[0].id, Number(params.get('step') ?? 1) - 1, params.has('step'));
if (params.has('clean')) clean(true);
window.lectures = api;
requestAnimationFrame(loop);
