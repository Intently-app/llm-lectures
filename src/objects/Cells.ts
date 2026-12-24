import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { TextAtlas } from '../engine/text.ts';
import { theme } from '../engine/theme.ts';

const BG = new THREE.Color(theme.bg);
const INK = new THREE.Color(theme.ink), DARK_INK = new THREE.Color('#10131a');

/** Many blocks in one draw call, each with its own place, size, colour and optional printed value. */
export class Cells {
  readonly mesh: THREE.InstancedMesh;
  readonly n: number;
  private readonly text?: TextAtlas;
  private readonly m = new THREE.Matrix4();
  private readonly scale = new THREE.Vector3();
  private readonly c = new THREE.Color();
  private readonly a = new THREE.Vector3();
  private readonly right = new THREE.Vector3();
  private readonly up = new THREE.Vector3();

  constructor(parent: THREE.Object3D, n: number, opts: { text?: boolean; /** Pixels kept per string, for words instead of numbers. */ slot?: number; plain?: boolean; shadow?: boolean; /** A solid from src/parts/shapes.ts instead of a block. */ shape?: THREE.BufferGeometry } = {}) {
    this.n = n;
    const geo = opts.shape ?? (opts.plain ? new THREE.BoxGeometry(1, 1, 1) : new RoundedBoxGeometry(1, 1, 1, 3, 0.07));
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0.05, vertexColors: geo.hasAttribute('color') });
    this.mesh = new THREE.InstancedMesh(geo, mat, n);
    this.mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = this.mesh.receiveShadow = opts.shadow ?? false;
    parent.add(this.mesh);
    if (opts.text) { this.text = new TextAtlas(n, opts.slot); parent.add(this.text.mesh); }
    for (let i = 0; i < n; i++) this.hide(i);
  }

  /** `dim` 0 is normal, 1 is almost gone into the background. `gain` above 1 glows. */
  put(i: number, p: THREE.Vector3, q: THREE.Quaternion, sx: number, sy: number, sz: number, color: THREE.Color, dim = 0, gain = 1) {
    // A sliver thinner than a pixel would flicker, so it is not drawn at all.
    if (Math.min(sx, sy, sz) < 0.004) this.m.makeScale(0, 0, 0);
    else this.m.compose(p, q, this.scale.set(sx, sy, sz));
    this.mesh.setMatrixAt(i, this.m);
    this.c.copy(color).multiplyScalar(gain).lerp(BG, dim * 0.86);
    this.mesh.setColorAt(i, this.c);
  }

  /** A thin bar from `from` to `to`; `grow` 0→1 draws it. */
  line(i: number, from: THREE.Vector3, to: THREE.Vector3, width: number, color: THREE.Color, grow = 1, dim = 0, gain = 1) {
    const dir = this.a.copy(to).sub(from), len = dir.length() * grow;
    if (len < 0.01) { this.hide(i); return; }
    const q = LINE_Q.setFromUnitVectors(LINE_X, dir.normalize());
    this.put(i, LINE_P.copy(from).addScaledVector(dir, len / 2), q, len, width, width, color, dim, gain);
  }

  hide(i: number) {
    this.m.makeScale(0, 0, 0);
    this.mesh.setMatrixAt(i, this.m);
    this.label(i, '', new THREE.Vector3(), IDENTITY, 0, 0);
  }

  /** Print a value on the cell's front face, `lift` in front of `p`. */
  label(i: number, text: string, p: THREE.Vector3, q: THREE.Quaternion, lift: number, alpha: number, width = 0.86, dark = false) {
    if (!this.text) return;
    this.right.set(1, 0, 0).applyQuaternion(q);
    this.up.set(0, 1, 0).applyQuaternion(q);
    this.a.set(0, 0, 1).applyQuaternion(q).multiplyScalar(lift).add(p);
    this.text.put(i, text, this.a, this.right, this.up, width, dark ? DARK_INK : INK, alpha);
  }

  commit() {
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor!.needsUpdate = true;
    this.text?.commit();
  }
}

/** How far above a bar its value must float to clear the bar's top face at this camera height. */
export const valueLift = (camera: THREE.Camera, width: number) => {
  const e = camera.matrixWorld.elements; // e[9] is how much the camera looks down
  return 0.48 + (width / 2) * Math.min(1.2, Math.max(0, e[9] / Math.max(0.2, e[5])));
};

const LINE_X = new THREE.Vector3(1, 0, 0), LINE_Q = new THREE.Quaternion(), LINE_P = new THREE.Vector3();
export const IDENTITY = new THREE.Quaternion();

/** One rule everywhere: brighter means a larger value. The printed number carries the sign. */
export function valueColor(hue: THREE.Color, v: number, max: number, out: THREE.Color, signed = true): THREE.Color {
  const share = v / (max || 1);
  const t = Math.min(1, Math.max(0, signed ? (share + 1) / 2 : share));
  return out.copy(hue).multiplyScalar(0.1 + 0.95 * t ** (signed ? 1.7 : 0.75));
}
/** Whether a cell of this value is bright enough to need dark text. */
export const needsDarkText = (v: number, max: number) => v / (max || 1) > 0.45;
