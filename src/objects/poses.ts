import * as THREE from 'three';

/** Where cell (row a, column b) of a matrix sits, and which way the matrix faces. */
export interface Pose {
  at(a: number, b: number, out: THREE.Vector3): THREE.Vector3;
  q: THREE.Quaternion;
  /** Where the matrix's name goes. */
  tag(out: THREE.Vector3): THREE.Vector3;
}

const basis = (r: THREE.Vector3Like, u: THREE.Vector3Like, n: THREE.Vector3Like) =>
  new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3().copy(r), new THREE.Vector3().copy(u), new THREE.Vector3().copy(n)));

export const FACE = {
  front: new THREE.Quaternion(),
  /** Seen from the left; columns run towards the viewer. */
  left: basis({ x: 0, y: 0, z: 1 }, { x: 0, y: 1, z: 0 }, { x: -1, y: 0, z: 0 }),
  /** Seen from above; rows run towards the viewer. */
  top: basis({ x: 1, y: 0, z: 0 }, { x: 0, y: 0, z: -1 }, { x: 0, y: 1, z: 0 }),
};

export const flat = (center: THREE.Vector3Like, rows: number, cols: number, pitch = 1): Pose => ({
  q: FACE.front,
  at: (a, b, out) => out.set(center.x + (b - (cols - 1) / 2) * pitch, center.y - (a - (rows - 1) / 2) * pitch, center.z),
  tag: (out) => out.set(center.x, center.y + (rows / 2 + 0.6) * pitch, center.z),
});

/**
 * Matrix multiplication as a box: L (I×K) is the left wall, R (K×J) the roof and the result (I×J) the
 * front. Every product L[i,k]·R[k,j] lives where its row, column and depth meet inside, and summing
 * over k means squashing the box forward onto the front. Same idea as PyTorch's `mm`.
 */
export class Box {
  readonly I: number; readonly J: number; readonly K: number;
  readonly center: THREE.Vector3;
  static readonly DEPTH = 1.3;
  static readonly GAP = 2.1;

  constructor(I: number, J: number, K: number, center: THREE.Vector3) { this.I = I; this.J = J; this.K = K; this.center = center; }

  x(j: number) { return this.center.x + j - (this.J - 1) / 2; }
  y(i: number) { return this.center.y - i + (this.I - 1) / 2; }
  z(k: number) { return this.center.z + (k - (this.K - 1) / 2) * Box.DEPTH; }
  get wallX() { return this.x(0) - Box.GAP; }
  get roofY() { return this.y(0) + Box.GAP; }
  get frontZ() { return this.z(this.K - 1) + Box.GAP; }

  readonly left: Pose = { q: FACE.left, tag: (o) => o.set(this.wallX, this.y(0) + 1.75, this.center.z), at: (i, k, o) => o.set(this.wallX, this.y(i), this.z(k)) };
  readonly top: Pose = { q: FACE.top, tag: (o) => o.set(this.center.x, this.roofY + 1.15, this.z(0) - 1), at: (k, j, o) => o.set(this.x(j), this.roofY, this.z(k)) };
  /** The roof for a matrix that still has to be transposed: its rows become the columns. */
  readonly topTransposed: Pose = { q: FACE.top, tag: (o) => this.top.tag(o), at: (j, k, o) => o.set(this.x(j), this.roofY, this.z(k)) };
  readonly front: Pose = { q: FACE.front, tag: (o) => o.set(this.center.x, this.y(0) + 1.1, this.frontZ), at: (i, j, o) => o.set(this.x(j), this.y(i), this.frontZ) };
}
