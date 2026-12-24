import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import type { Channels } from './timeline.ts';

/** Offsets the presenter adds by dragging; they ease back to zero on the next step. */
export interface UserView { az: number; el: number; zoom: number; panX: number; panY: number }

/** Renderer, lights and camera. Everything that must appear in a video is drawn on this one canvas. */
export class Stage {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(26, 16 / 9, 0.5, 400);
  /** Flat overlay in 1920×1080 units, origin at the centre: titles and formulas. */
  readonly hud = new THREE.Scene();
  readonly hudCamera = new THREE.OrthographicCamera(-960, 960, 540, -540, -10, 10);
  private readonly composer: EffectComposer;
  private readonly bloom: UnrealBloomPass;
  private readonly key: THREE.DirectionalLight;

  constructor(canvas: HTMLCanvasElement) {
    const r = (this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' }));
    r.toneMapping = THREE.NeutralToneMapping; // keeps hues, so objects match the formula colours
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    r.autoClear = false;

    this.scene.background = backdrop();
    const pmrem = new THREE.PMREMGenerator(r);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.45;
    pmrem.dispose();

    this.key = new THREE.DirectionalLight('#fff4e6', 2.1);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(4096, 4096);
    this.key.shadow.radius = 5;
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.03;
    const sc = this.key.shadow.camera;
    sc.left = -26; sc.right = 26; sc.top = 26; sc.bottom = -26; sc.near = 1; sc.far = 110;
    const rim = new THREE.DirectionalLight('#8fb4ff', 0.9);
    rim.position.set(-20, 14, -24);
    this.scene.add(this.key, this.key.target, rim, new THREE.HemisphereLight('#c9d6ee', '#15181f', 0.55));

    const target = new THREE.WebGLRenderTarget(16, 9, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(r, target);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(16, 9), 0.22, 0.5, 1.15);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
  }

  /** cssW × cssH is the size on the page; ratio multiplies it into real pixels. */
  setSize(cssW: number, cssH: number, ratio: number, style = true) {
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(cssW, cssH, style);
    this.composer.setPixelRatio(ratio);
    this.composer.setSize(cssW, cssH);
    this.camera.aspect = cssW / cssH;
    this.camera.updateProjectionMatrix();
  }

  aim(ch: Channels, view?: UserView) {
    const rad = Math.PI / 180;
    const az = (ch['cam.az'] + (view?.az ?? 0)) * rad;
    const el = Math.min(89, Math.max(-20, ch['cam.el'] + (view?.el ?? 0))) * rad;
    const r = ch['cam.r'] * Math.exp(view?.zoom ?? 0);
    const target = new THREE.Vector3(ch['cam.x'], ch['cam.y'], ch['cam.z']);
    this.camera.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(r).add(target);
    this.camera.lookAt(target);
    if (view && (view.panX || view.panY)) {
      const shift = new THREE.Vector3(view.panX * r, view.panY * r, 0).applyQuaternion(this.camera.quaternion);
      this.camera.position.add(shift);
      target.add(shift);
    }
    this.camera.updateMatrixWorld();
    // The key light follows the subject so shadows stay sharp wherever the camera goes.
    this.key.target.position.copy(target);
    this.key.position.copy(target).add(new THREE.Vector3(14, 34, 26));
  }

  render() {
    this.composer.render();
    this.renderer.clearDepth();
    this.renderer.render(this.hud, this.hudCamera);
  }
}

/** Dark gradient with a little noise, because video codecs turn smooth dark gradients into bands. */
function backdrop(): THREE.Texture {
  const c = document.createElement('canvas');
  c.width = 1024; c.height = 576;
  const g = c.getContext('2d')!;
  const grad = g.createRadialGradient(512, 250, 40, 512, 288, 640);
  // Brighter than the theme values: tone mapping darkens the lowest tones.
  grad.addColorStop(0, '#34373d');
  grad.addColorStop(1, '#1c1d20');
  g.fillStyle = grad;
  g.fillRect(0, 0, c.width, c.height);
  const img = g.getImageData(0, 0, c.width, c.height);
  let seed = 7;
  for (let i = 0; i < img.data.length; i += 4) {
    seed = (seed * 16807) % 2147483647; // fixed seed: the same grain in every render
    const n = (seed / 2147483647 - 0.5) * 5;
    for (let k = 0; k < 3; k++) img.data[i + k] += n;
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
