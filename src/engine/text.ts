import * as THREE from 'three';
import { fonts, theme } from './theme.ts';

/** Text is drawn to canvas textures: it is ready in the same frame, which video export needs. */
export async function loadFonts() {
  await Promise.all([
    document.fonts.load(`500 48px ${fonts.mono}`), document.fonts.load(`600 48px ${fonts.mono}`),
    document.fonts.load(`500 48px ${fonts.title}`), document.fonts.load(`600 48px ${fonts.title}`),
  ]);
}

let measure: CanvasRenderingContext2D | undefined;

export interface TextRun { text: string; color?: string; size?: number; weight?: number; font?: string; /** Lower by this share of the size: subscripts. */ dy?: number }

export function textCanvas(runs: TextRun[], px: number, pad = 6): HTMLCanvasElement {
  const styled = runs.map((r) => ({ ...r, css: `${r.weight ?? 600} ${px * (r.size ?? 1)}px ${r.font ?? fonts.title}` }));
  const m = (measure ??= document.createElement('canvas').getContext('2d')!);
  let w = 0;
  const xs = styled.map((r) => { m.font = r.css; const x = w; w += m.measureText(r.text).width; return x; });
  const c = document.createElement('canvas');
  c.width = Math.ceil(w + pad * 2);
  c.height = Math.ceil(px * 1.4);
  const g = c.getContext('2d')!;
  g.textBaseline = 'alphabetic';
  styled.forEach((r, i) => { g.font = r.css; g.fillStyle = r.color ?? theme.ink; g.fillText(r.text, pad + xs[i], px * (1.04 + (r.dy ?? 0))); });
  return c;
}

export function canvasTexture(c: HTMLCanvasElement): THREE.CanvasTexture {
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** A label in the 3D scene that always faces the camera. */
export class Tag {
  readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  private readonly height: number;
  private key = '';

  constructor(parent: THREE.Object3D, runs: TextRun[] | string, height = 0.6, onTop = false) {
    this.height = height;
    const mat = new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, depthTest: !onTop });
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
    this.mesh.renderOrder = 5;
    this.set(runs);
    parent.add(this.mesh);
  }

  set(runs: TextRun[] | string) {
    const list = typeof runs === 'string' ? [{ text: runs }] : runs;
    const key = JSON.stringify(list);
    if (key === this.key) return;
    this.key = key;
    const c = textCanvas(list, 96);
    this.mesh.material.map?.dispose();
    this.mesh.material.map = canvasTexture(c);
    this.mesh.material.needsUpdate = true;
    this.mesh.scale.set((this.height * c.width) / c.height, this.height, 1);
  }

  place(p: THREE.Vector3, opacity: number, camera: THREE.Camera, anchor: 'center' | 'left' | 'right' = 'center', rollDeg = 0) {
    this.mesh.visible = opacity > 0.004;
    if (!this.mesh.visible) return;
    this.mesh.material.opacity = opacity;
    this.mesh.quaternion.copy(camera.quaternion);
    if (rollDeg) this.mesh.rotateZ((rollDeg * Math.PI) / 180);
    this.mesh.position.copy(p);
    if (anchor !== 'center') {
      const half = (this.mesh.scale.x / 2) * (anchor === 'left' ? 1 : -1);
      this.mesh.position.addScaledVector(new THREE.Vector3(1, 0, 0).applyQuaternion(this.mesh.quaternion), half);
    }
  }
}

/** Many short strings (cell values) in one texture and one draw call. */
export class TextAtlas {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
  private readonly g: CanvasRenderingContext2D;
  private readonly tex: THREE.CanvasTexture;
  private readonly cols: number;
  private readonly strings: string[];
  private readonly pos: Float32Array;
  private readonly col: Float32Array;
  private dirty = true;
  private readonly W: number;
  static readonly H = 104;

  /** `slot` is the width in pixels kept for one string; longer strings are squeezed into it. */
  constructor(n: number, slot = 256) {
    const W = (this.W = slot), { H } = TextAtlas;
    this.cols = Math.max(1, Math.min(Math.floor(4096 / W), Math.ceil(Math.sqrt((n * H) / W))));
    const rows = Math.ceil(n / this.cols);
    const c = document.createElement('canvas');
    c.width = this.cols * W;
    c.height = rows * H;
    this.g = c.getContext('2d')!;
    this.g.fillStyle = '#000';
    this.g.fillRect(0, 0, c.width, c.height);
    this.tex = new THREE.CanvasTexture(c);
    this.tex.anisotropy = 8;
    this.strings = new Array(n).fill('');
    this.pos = new Float32Array(n * 12);
    this.col = new Float32Array(n * 16);
    const uv = new Float32Array(n * 8);
    const index: number[] = [];
    for (let i = 0; i < n; i++) {
      const u0 = (i % this.cols) / this.cols, u1 = u0 + 1 / this.cols;
      const v1 = 1 - Math.floor(i / this.cols) / rows, v0 = v1 - 1 / rows;
      uv.set([u0, v0, u1, v0, u1, v1, u0, v1], i * 8);
      index.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(this.col, 4));
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geo.setIndex(index);
    this.mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ alphaMap: this.tex, vertexColors: true, transparent: true, depthWrite: false }));
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 4;
  }

  put(i: number, text: string, p: THREE.Vector3, right: THREE.Vector3, up: THREE.Vector3, width: number, color: THREE.Color, alpha: number) {
    const { W } = this, { H } = TextAtlas;
    const a = text ? alpha : 0;
    if (a > 0.01 && text !== this.strings[i]) {
      this.strings[i] = text;
      const x = (i % this.cols) * W, y = Math.floor(i / this.cols) * H;
      this.g.fillStyle = '#000';
      this.g.fillRect(x, y, W, H);
      this.g.fillStyle = '#fff';
      this.g.font = `500 72px ${fonts.mono}`;
      this.g.textAlign = 'center';
      this.g.textBaseline = 'middle';
      this.g.fillText(text, x + W / 2, y + H / 2 + 4, W - 12);
      this.dirty = true;
    }
    const hw = a > 0.01 ? width / 2 : 0, hh = (hw * H) / W;
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    for (let c = 0; c < 4; c++) {
      const [sx, sy] = corners[c];
      const o = i * 12 + c * 3, k = i * 16 + c * 4;
      this.pos[o] = p.x + right.x * sx * hw + up.x * sy * hh;
      this.pos[o + 1] = p.y + right.y * sx * hw + up.y * sy * hh;
      this.pos[o + 2] = p.z + right.z * sx * hw + up.z * sy * hh;
      this.col[k] = color.r; this.col[k + 1] = color.g; this.col[k + 2] = color.b; this.col[k + 3] = a;
    }
  }

  commit() {
    this.mesh.geometry.attributes.position.needsUpdate = true;
    this.mesh.geometry.attributes.color.needsUpdate = true;
    if (this.dirty) { this.tex.needsUpdate = true; this.dirty = false; }
  }
}

/** Fixed decimals, a real minus sign, and never "−0.00". */
export function fmt(v: number, digits = 2): string {
  if (v === -Infinity) return '−∞';
  if (v === Infinity) return '∞';
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? `−${s}` : s;
}

/** "W_Q" → a W with a small lowered Q. */
export const nameRuns = (name: string, color: string): TextRun[] => {
  const [main, sub] = name.split('_');
  return sub ? [{ text: main, color }, { text: sub, color, size: 0.6, dy: 0.12 }] : [{ text: main, color }];
};

/** "= a·b + c·d", each factor in the colour of the matrix it comes from. */
export function dotProductRuns(a: number[], b: number[], hueA: string, hueB: string, mute: string): TextRun[] {
  const num = (v: number, color: string, wrap: boolean) => ({ text: wrap && fmt(v).startsWith('−') ? `(${fmt(v)})` : fmt(v), color });
  const runs: TextRun[] = a.flatMap((v, i) => [...(i ? [{ text: ' + ', color: mute }] : []), num(v, hueA, i > 0), { text: '·', color: mute }, num(b[i], hueB, true)]);
  runs.push({ text: ' = ', color: mute }, { text: fmt(a.reduce((s, v, i) => s + v * b[i], 0)) });
  return runs.map((r) => ({ ...r, font: fonts.mono, weight: 500 }));
}
