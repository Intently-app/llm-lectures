import * as THREE from 'three';
import type { Lesson, Update } from './lesson.ts';
import { Hud, type FormulaSvg } from './hud.ts';
import { Stage, type UserView } from './stage.ts';
import { Timeline, type Channels } from './timeline.ts';

const REST: UserView = { az: 0, el: 0, zoom: 0, panX: 0, panY: 0 };

/** Plays one lesson: advances a step at a time and waits for the presenter in between. */
export class Player {
  readonly stage: Stage;
  readonly lesson: Lesson;
  readonly timeline: Timeline;
  private readonly draw: Update;
  private readonly hud: Hud;
  private readonly root: THREE.Group;
  step = 0;
  time = 0;
  overrides: Channels = {};
  view: UserView = { ...REST };
  /** Degrees of drift that had not played when a step was left; fades out, so the picture never jumps. */
  private carry = 0;
  hudVisible = true;
  /** Set while exporting, so the live loop leaves the canvas alone. */
  busy = false;

  private constructor(stage: Stage, lesson: Lesson, timeline: Timeline, draw: Update, hud: Hud, root: THREE.Group) {
    this.stage = stage; this.lesson = lesson; this.timeline = timeline; this.draw = draw; this.hud = hud; this.root = root;
  }

  static async create(stage: Stage, lesson: Lesson, formulas: Record<string, FormulaSvg>) {
    const timeline = new Timeline(lesson.steps, lesson.channels, lesson.firstShot);
    const root = new THREE.Group();
    const [draw, hud] = await Promise.all([lesson.create({ stage, root, camera: stage.camera }), Hud.create(stage.hud, lesson, timeline, formulas)]);
    stage.scene.add(root);
    return new Player(stage, lesson, timeline, draw, hud, root);
  }

  get span() { return this.timeline.spans[this.step]; }
  get settled() { return this.time >= this.span.settled; }

  /** Next step; if the current one is still moving, finish it first. */
  next() {
    if (!this.settled) { this.time = this.span.settled; return; }
    if (this.step >= this.lesson.steps.length - 1) return;
    // A drifting step is left before its drift has played: keep the view where it is, and let tick() ease it back.
    const az = this.timeline.at(this.time)['cam.az'];
    this.go(this.step + 1);
    this.carry += az - this.timeline.at(this.time)['cam.az'];
  }
  previous() {
    if (this.step > 0) this.go(this.step - 1, true);
    else this.go(0);
  }
  go(step: number, finished = false) {
    this.step = Math.min(this.lesson.steps.length - 1, Math.max(0, step));
    this.time = finished ? this.span.settled : this.span.start;
    this.overrides = {};
  }

  /** Live clock: runs through the step, then waits on its finished picture. */
  tick(dt: number) {
    this.time = Math.min(this.time + dt, this.span.settled);
    if (!this.settled) {
      const k = Math.exp(-dt * 3.5); // hand the camera back while the next step plays
      for (const key of Object.keys(this.view) as Array<keyof UserView>) this.view[key] *= k;
    }
    this.carry *= Math.exp(-dt * 3.5);
    this.renderAt(this.time, this.overrides, { ...this.view, az: this.view.az + this.carry });
  }

  renderAt(t: number, overrides: Channels = {}, view?: UserView) {
    const ch = { ...this.timeline.at(t), ...overrides };
    this.stage.aim(ch, view);
    this.draw(ch);
    this.hud.update(t, this.hudVisible);
    this.stage.render();
  }

  dispose() {
    this.stage.scene.remove(this.root);
    this.root.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      o.geometry.dispose();
      for (const m of [o.material].flat() as THREE.MeshBasicMaterial[]) { m.map?.dispose(); m.alphaMap?.dispose(); m.dispose(); }
      if (o instanceof THREE.InstancedMesh) o.dispose();
    });
  }
}
