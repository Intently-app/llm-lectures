import type * as THREE from 'three';
import type { Stage } from './stage.ts';
import type { Channels, Shot, Step } from './timeline.ts';

/** A slider in the presenter panel. It overrides a channel until the next step. */
export interface Control { ch: string; label: string; min: number; max: number; step: number; /** Only offer it from this step on. */ from?: string }

export interface SceneContext { stage: Stage; root: THREE.Group; camera: THREE.PerspectiveCamera }
/** Draw the scene for these channel values. Must not depend on earlier calls. */
export type Update = (ch: Channels) => void;

export interface Lesson {
  id: string;
  title: string;
  summary: string;
  channels: Channels;
  firstShot: Shot;
  steps: Step[];
  controls?: Control[];
  create(ctx: SceneContext): Update | Promise<Update>;
}
