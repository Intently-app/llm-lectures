import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

/**
 * One shape per part of the model, the same in every lecture. The outline alone must say which part it is.
 * Each solid fills a 1 × 1 × 1 box, so `Cells.put` gives it its real size. Data flows along +x and faces the viewer (+z).
 */

/** A solid of revolution around x. `profile` lists [position along x, radius] from −0.5 to 0.5. */
const turned = (profile: Array<[number, number]>, segments = 64) =>
  new THREE.LatheGeometry(profile.map(([x, r]) => new THREE.Vector2(r, x)), segments).rotateZ(-Math.PI / 2);

const flatShaded = (g: THREE.BufferGeometry) => { const f = g.index ? g.toNonIndexed() : g; f.computeVertexNormals(); return f; };

/** Softmax: many scores go in at the wide end, shares of one whole come out. */
export const funnel = () => flatEnds(turned([[-0.5, 0.41], [-0.5, 0.5], [-0.4, 0.5], [0.12, 0.17], [0.5, 0.17], [0.5, 0.1], [0.12, 0.1], [-0.5, 0.41]]));

/** Lathe normals are smooth across sharp corners; recomputing them per face keeps the rim crisp but the wall round enough. */
const flatEnds = (g: THREE.BufferGeometry) => flatShaded(g);

/**
 * MLP: a small network, few numbers in, many neurons, few out. `aspect` is width over height at the size it will be
 * drawn, so the dots come out round.
 */
export const net = (aspect: number) => {
  const R = 0.12, columns = [[0.2, -0.2], [0.38, 0.127, -0.127, -0.38], [0.2, -0.2]], x = [-0.5 + R / aspect, 0, 0.5 - R / aspect];
  const parts: THREE.BufferGeometry[] = [];
  columns.forEach((ys, i) => ys.forEach((y) => {
    parts.push(new THREE.SphereGeometry(R, 12, 8).scale(1 / aspect, 1, 1).translate(x[i], y, 0).toNonIndexed());
    for (const to of columns[i + 1] ?? []) {
      const dx = (x[i + 1] - x[i]) * aspect, dy = to - y;
      parts.push(new THREE.BoxGeometry(Math.hypot(dx, dy), 0.035, 0.05).rotateZ(Math.atan2(dy, dx)).scale(1 / aspect, 1, 1).translate((x[i] + x[i + 1]) / 2, (y + to) / 2, 0).toNonIndexed());
    }
  }));
  return mergeGeometries(parts)!;
};

/** A dot facing the viewer, with room on its face for a number: one neuron, or one number going in or out. */
export const disc = () => new THREE.CylinderGeometry(0.5, 0.5, 1, 32).rotateX(Math.PI / 2);

/** Attention: each token may look at itself and at earlier ones, so its card is a staircase. Row 0 is on top. */
export const staircase = (T: number) => {
  const s = new THREE.Shape([new THREE.Vector2(-0.5, -0.5), new THREE.Vector2(-0.5, 0.5)]);
  for (let i = 0; i < T; i++) { s.lineTo(-0.5 + (i + 1) / T, 0.5 - i / T); s.lineTo(-0.5 + (i + 1) / T, 0.5 - (i + 1) / T); }
  s.closePath();
  return new THREE.ExtrudeGeometry(s, { depth: 1, bevelEnabled: false }).translate(0, 0, -0.5);
};

/** Add: a result joins the stream. A ring with a plus, facing the viewer. */
export const plusRing = () => mergeGeometries([
  new THREE.TorusGeometry(0.41, 0.09, 14, 40).toNonIndexed(),
  new THREE.BoxGeometry(0.5, 0.13, 0.12).toNonIndexed(),
  new THREE.BoxGeometry(0.13, 0.5, 0.12).toNonIndexed(),
])!;

/** Norm: a washer on the line. */
export const washer = () => flatShaded(turned([[-0.5, 0], [-0.5, 0.42], [-0.25, 0.5], [0.25, 0.5], [0.5, 0.42], [0.5, 0]], 32));

/** KV cache: a drawer with a handle. */
export const drawer = () => {
  const paint = (g: THREE.BufferGeometry, v: number) => { const n = g.attributes.position.count; g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3).fill(v), 3)); return g; };
  const body = new RoundedBoxGeometry(1, 1, 0.92, 2, 0.05).translate(0, 0, -0.04);
  return mergeGeometries([paint(body.index ? body.toNonIndexed() : body, 0.8), paint(new THREE.BoxGeometry(0.42, 0.13, 0.1).toNonIndexed().translate(0, 0.04, 0.45), 1.7)])!;
};

/** Latent (lecture 10): a short six-sided pellet, what a token's key and value are squeezed into. */
export const pellet = () => flatShaded(turned([[-0.5, 0], [-0.5, 0.3], [-0.3, 0.5], [0.3, 0.5], [0.5, 0.3], [0.5, 0]], 6));

/** Indexer (lecture 10): a comb that runs over the earlier tokens and catches a few. */
export const comb = () => mergeGeometries([
  new THREE.BoxGeometry(1, 0.24, 0.3).translate(0, 0.38, 0).toNonIndexed(),
  ...[-0.43, -0.15, 0.13, 0.41].map((x) => new THREE.BoxGeometry(0.11, 0.76, 0.3).translate(x, -0.12, 0).toNonIndexed()),
])!;

/** Recurrent cell (lecture 1): an upright barrel, the same one used again for every token. */
export const barrel = () => flatShaded(turned([[-0.5, 0], [-0.5, 0.3], [-0.22, 0.5], [0.22, 0.5], [0.5, 0.3], [0.5, 0]], 20).rotateZ(Math.PI / 2));

/** LSTM gate (lecture 1): an hourglass valve, open more or less. */
export const valve = () => flatShaded(turned([[-0.5, 0], [-0.5, 0.5], [0, 0.09], [0.5, 0.5], [0.5, 0]], 4).rotateZ(Math.PI / 2));

/** Attention with no mask (lecture 11): every token looks at every token, so the whole square is there, as a grid of windows. */
export const lattice = () => mergeGeometries([
  ...[-0.45, -0.15, 0.15, 0.45].flatMap((v) => [
    new THREE.BoxGeometry(0.1, 1, 0.3).translate(v, 0, 0).toNonIndexed(),
    new THREE.BoxGeometry(1, 0.1, 0.3).translate(0, v, 0).toNonIndexed(),
  ]),
])!;

/** Cross-attention (lecture 11): two sides, the decoder's and the encoder's, braced across to each other. */
export const bridge = () => {
  const slant = Math.atan2(0.8, 0.76), length = Math.hypot(0.8, 0.76);
  return mergeGeometries([
    ...[-0.43, 0.43].map((x) => new THREE.BoxGeometry(0.14, 1, 0.34).translate(x, 0, 0).toNonIndexed()),
    ...[slant, -slant].map((a) => new THREE.BoxGeometry(length, 0.12, 0.24).rotateZ(a).toNonIndexed()),
  ])!;
};

/** Router (lecture 12): one line in, fanning out to a few dots. It sends each token on to some experts. */
export const fork = () => {
  const parts: THREE.BufferGeometry[] = [new THREE.BoxGeometry(0.42, 0.14, 0.3).translate(-0.29, 0, 0).toNonIndexed(), new THREE.CylinderGeometry(0.17, 0.17, 0.34, 24).rotateX(Math.PI / 2).translate(-0.08, 0, 0).toNonIndexed()];
  for (const y of [-0.39, 0, 0.39]) {
    parts.push(new THREE.BoxGeometry(Math.hypot(0.44, y), 0.09, 0.24).rotateZ(Math.atan2(y, 0.44)).translate(0.14, y / 2, 0).toNonIndexed());
    parts.push(new THREE.CylinderGeometry(0.11, 0.11, 0.34, 20).rotateX(Math.PI / 2).translate(0.39, y, 0).toNonIndexed());
  }
  return mergeGeometries(parts)!;
};
