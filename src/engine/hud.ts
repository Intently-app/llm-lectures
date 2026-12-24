import * as THREE from 'three';
import type { Lesson } from './lesson.ts';
import { canvasTexture, textCanvas } from './text.ts';
import { theme } from './theme.ts';
import { smooth, type Timeline } from './timeline.ts';

export interface FormulaSvg { svg: string; /** in ex units */ w: number; h: number }
const SCALE = 2; // textures are drawn for 4K

/** Step titles and formulas, drawn on the canvas so exports contain them. */
export class Hud {
  private readonly items: Array<{ mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>; from: number; to: number; delay: number }> = [];
  private readonly timeline: Timeline;
  private readonly group = new THREE.Group();

  private constructor(scene: THREE.Scene, timeline: Timeline) {
    this.timeline = timeline;
    scene.clear();
    scene.add(this.group);
  }

  static async create(scene: THREE.Scene, lesson: Lesson, timeline: Timeline, formulas: Record<string, FormulaSvg>) {
    const hud = new Hud(scene, timeline);
    const { steps } = lesson;
    hud.add(textCanvas([{ text: lesson.title, color: theme.mute, weight: 500 }], 26 * SCALE), 0, steps.length, 'left', 456);
    steps.forEach((s, i) => s.title && hud.add(textCanvas([{ text: s.title }], 46 * SCALE), i, i + 1, 'left', 402));
    steps.forEach((s, i) => s.detail && hud.add(textCanvas(s.detail.runs, 31 * SCALE), i, i + 1, s.detail.side ?? 'right', -432, s.detail.at));
    // A formula shared by consecutive steps stays up instead of blinking.
    for (let i = 0; i < steps.length; i++) {
      const id = steps[i].formula;
      if (!id || steps[i - 1]?.formula === id) continue;
      let end = i + 1;
      while (steps[end]?.formula === id) end++;
      const f = formulas[id];
      if (!f) throw new Error(`Step "${steps[i].id}" uses unknown formula "${id}"`);
      // Wait until the camera has mostly arrived, so nothing sweeps behind the formula.
      const delay = steps[i].shot && i ? (steps[i].shotDur ?? 1.8) * 0.75 : 0.25;
      hud.add(await formulaCanvas(f), i, end, 'left', -432, delay);
    }
    return hud;
  }

  private add(c: HTMLCanvasElement, from: number, to: number, side: 'left' | 'right', y: number, delay = from ? 0.25 : 0) {
    const w = c.width / SCALE, h = c.height / SCALE;
    const mat = new THREE.MeshBasicMaterial({ map: canvasTexture(c), transparent: true, depthTest: false, depthWrite: false, toneMapped: false });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set((side === 'left' ? -1 : 1) * (870 - w / 2), y, 0);
    this.group.add(mesh);
    this.items.push({ mesh, from, to, delay });
  }

  update(t: number, visible: boolean) {
    this.group.visible = visible;
    const { spans } = this.timeline;
    for (const it of this.items) {
      const fadeIn = smooth((t - spans[it.from].start - it.delay) / 0.35);
      const fadeOut = it.to < spans.length ? 1 - smooth((t - spans[it.to].start) / 0.25) : 1;
      it.mesh.material.opacity = Math.min(fadeIn, fadeOut);
      it.mesh.visible = it.mesh.material.opacity > 0.003;
    }
  }
}

async function formulaCanvas(f: FormulaSvg): Promise<HTMLCanvasElement> {
  const pxPerEx = 21 * SCALE;
  const fit = Math.min(1, (1680 * SCALE) / (f.w * pxPerEx));
  const w = Math.ceil(f.w * pxPerEx * fit), h = Math.ceil(f.h * pxPerEx * fit);
  const img = new Image();
  img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(f.svg.replace(/width="[^"]*" height="[^"]*"/, `width="${w}" height="${h}"`))}`;
  await img.decode();
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  c.getContext('2d')!.drawImage(img, 0, 0, w, h);
  return c;
}
