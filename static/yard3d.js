/* DyadLink companion yard — a real-time 3D scene rendered behind the app.
 *
 * Models: Kenney Nature Kit + City Kit (Suburban), both CC0
 * (see static/yard3d/KENNEY-LICENSE.txt). The companion is the same VRM
 * used in video calls. Clouds drift, the sun turns, trees sway, petals
 * fall, and Xiaoban waves hello on a loop.
 *
 * Rendering: everything draws in linear HDR into a render target and is
 * finished by a single composite pass — ACES filmic tone mapping, bloom,
 * color grade and vignette. The ground uses procedural noise albedo,
 * roughness and normal maps with baked contact shadows; foliage and skin
 * get wrap-light translucency and a fresnel rim; the pond is a true
 * planar reflection with animated underwater caustics; light shafts and
 * ground mist fake the volumetrics. An adaptive quality tier steps the
 * expensive bits (bloom, reflections, shadow resolution) down or up so
 * low-end devices stay smooth.
 */
import { THREE, GLTFLoader, VRMLoaderPlugin, VRMUtils } from "./avatar-vendor.js";

// Self-locating: this module lives inside the app static folder, so every
// asset resolves against its own URL. That keeps the paths correct both at
// the local server root and under Streamlit Community Cloud's "/~/+/"
// mount prefix, where root-absolute "/app/static" hits an auth redirect.
const BASE = new URL("yard3d/", import.meta.url).href;
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---- parent-page asset path patching ------------------------------------
// CSS and inline styles in the Streamlit document reference static assets as
// relative "app/static/..." paths. Locally those resolve fine, but Community
// Cloud mounts the app under "/~/+/" — the document lives at the root, so
// the relative references miss the mount prefix and hit an auth redirect.
// This module knows the truth: its own URL carries the correct prefix, and
// it lives directly inside the static folder. Rewrite every reference — now
// and for every future rerun render — so fonts and illustrations load.
const STATIC_BASE = new URL(".", import.meta.url).pathname;
// The needles include the opening quote/prefix context so that an already-
// patched reference ("/~/+/app/static/..." or "/app/static/...") no longer
// matches — re-running the patcher on the same node must be a no-op.
function patchStaticRefs(node) {
  if (node.nodeType !== 1) return;
  const fix = (text) =>
    text
      .split('url("app/static/').join(`url("${STATIC_BASE}`)
      .split("url('app/static/").join(`url('${STATIC_BASE}`);
  const fixStyle = (el) => {
    if (el.textContent.includes("app/static/")) el.textContent = fix(el.textContent);
  };
  const fixInline = (el) => {
    const st = el.getAttribute("style");
    if (st && st.includes("app/static/")) el.setAttribute("style", fix(st));
  };
  if (node.tagName === "STYLE") fixStyle(node);
  if (node.querySelectorAll) {
    node.querySelectorAll("style").forEach(fixStyle);
    node.querySelectorAll('[style*="app/static/"]').forEach(fixInline);
    node.querySelectorAll('img[src^="app/static/"]').forEach((img) => {
      img.src = `${STATIC_BASE}${img.getAttribute("src").slice("app/static/".length)}`;
    });
  }
  if (node.getAttribute) fixInline(node);
}
patchStaticRefs(document.documentElement);
new MutationObserver((mutations) => {
  for (const m of mutations) m.addedNodes.forEach(patchStaticRefs);
}).observe(document.documentElement, { childList: true, subtree: true });

// ---- procedural noise ----------------------------------------------------
// Small deterministic value-noise kit. Everything textured in the yard is
// generated here at boot — no downloads, no seams, exactly the palette the
// scene wants.
function makeNoise2D(seed) {
  const hash = (x, y) => {
    let h = Math.sin(x * 127.1 + y * 311.7 + seed * 17.31) * 43758.5453;
    return h - Math.floor(h);
  };
  const smooth = (t) => t * t * (3 - 2 * t);
  return (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y);
    const xf = x - xi, yf = y - yi;
    const u = smooth(xf), v = smooth(yf);
    const a = hash(xi, yi), b = hash(xi + 1, yi);
    const c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
  };
}
function fbmFactory(seed, octaves = 4) {
  const noise = makeNoise2D(seed);
  return (x, y) => {
    let sum = 0, amp = 0.5, freq = 1;
    for (let i = 0; i < octaves; i++) {
      sum += noise(x * freq, y * freq) * amp;
      freq *= 2.03;
      amp *= 0.5;
    }
    return sum; // roughly 0..1
  };
}

function canvasTexture(size, fill) {
  const cv = document.createElement("canvas");
  cv.width = cv.height = size;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(size, size);
  fill(img.data, size);
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

// Noise RGBA texture consumed by shaders (water wobble, caustics, mist).
function makeNoiseTexture() {
  const f1 = fbmFactory(11), f2 = fbmFactory(23), f3 = fbmFactory(37);
  return canvasTexture(256, (data, size) => {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        const u = (x / size) * 6, v = (y / size) * 6;
        data[i] = f1(u, v) * 255;
        data[i + 1] = f2(u + 3.1, v + 1.7) * 255;
        data[i + 2] = f3(u * 2.2, v * 2.2) * 255;
        data[i + 3] = 255;
      }
    }
  });
}

// Ground albedo: layered grass hues plus soft dark contact blobs baked at
// the world positions of trees, the house and bushes — a cheap baked AO
// that roots everything into the lawn.
function makeGroundAlbedo(aoSpots) {
  const fHue = fbmFactory(3, 4);
  const fSpeck = fbmFactory(5, 3);
  const WORLD = 68; // ground circle diameter in world units
  return canvasTexture(512, (data, size) => {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        const u = x / size, v = y / size;
        const large = fHue(u * 5, v * 5);
        const speck = fSpeck(u * 28, v * 28);
        // base grass green — large-scale hue drift plus fine speckle
        let r = 104 + large * 34 + speck * 18 - 16;
        let g = 160 + large * 40 + speck * 22 - 12;
        let b = 72 + large * 22 + speck * 10 - 10;
        // baked contact shading
        const wx = (u - 0.5) * WORLD, wz = (v - 0.5) * WORLD;
        let shade = 1;
        for (const [sx, sz, sr, strength] of aoSpots) {
          const dx = wx - sx, dz = wz - sz;
          const d2 = (dx * dx + dz * dz) / (sr * sr);
          if (d2 < 1) shade -= strength * (1 - d2) * (1 - d2);
        }
        shade = Math.max(0.45, shade);
        data[i] = Math.min(255, r * shade);
        data[i + 1] = Math.min(255, g * shade);
        data[i + 2] = Math.min(255, b * shade);
        data[i + 3] = 255;
      }
    }
  });
}

// Roughness variation: damper-looking patches are a little glossier.
function makeGroundRoughness() {
  const f = fbmFactory(7, 3);
  return canvasTexture(256, (data, size) => {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        const n = f((x / size) * 7, (y / size) * 7);
        const val = (0.82 + n * 0.18) * 255;
        data[i] = data[i + 1] = data[i + 2] = val;
        data[i + 3] = 255;
      }
    }
  });
}

// Normal map derived from a noise heightfield via Sobel — subtle, just
// enough to catch the sun on uneven turf.
function makeGroundNormal() {
  const f = fbmFactory(13, 4);
  const size = 256;
  const h = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      h[y * size + x] = f((x / size) * 9, (y / size) * 9);
    }
  }
  return canvasTexture(size, (data) => {
    const at = (x, y) => h[((y + size) % size) * size + ((x + size) % size)];
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = (y * size + x) * 4;
        const dx = (at(x + 1, y) - at(x - 1, y)) * 1.6;
        const dy = (at(x, y + 1) - at(x, y - 1)) * 1.6;
        const inv = 1 / Math.sqrt(dx * dx + dy * dy + 1);
        data[i] = (-dx * inv * 0.5 + 0.5) * 255;
        data[i + 1] = (dy * inv * 0.5 + 0.5) * 255;
        data[i + 2] = inv * 255;
        data[i + 3] = 255;
      }
    }
  });
}

// ---- stylization injection ----------------------------------------------
// One shared uniform block: the sun direction in view space, refreshed once
// per frame. Rim light and wrap translucency both key off it.
function makeStylizeUniforms() {
  return {
    uSunView: { value: new THREE.Vector3(0.4, 0.8, 0.4) },
  };
}

// Adds a fresnel rim and a cheap subsurface wrap to any Lambert/Phong/
// Standard material. The rim picks silhouettes out of the bright sky; the
// translucency term lights foliage and skin when the sun is behind them —
// the cheap-but-convincing half of subsurface scattering.
function injectStylization(material, uniforms, { rim = 0.16, rimColor = [1.0, 0.93, 0.78], sss = 0.0, sssColor = [1.0, 0.72, 0.45] } = {}) {
  if (!material || !material.isMeshStandardMaterial && !material.isMeshLambertMaterial && !material.isMeshPhongMaterial) return;
  if (material.userData.stylized) return;
  material.userData.stylized = true;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uSunView = uniforms.uSunView;
    const inject = /* glsl */`
      {
        vec3 nrm = normalize(normal);
        vec3 vdir = normalize(vViewPosition);
        float fres = pow(1.0 - clamp(dot(nrm, vdir), 0.0, 1.0), 2.6);
        gl_FragColor.rgb += vec3(${rimColor[0]}, ${rimColor[1]}, ${rimColor[2]}) * fres * ${rim.toFixed(3)};
        float back = clamp(dot(nrm, -normalize(uSunView)) * 0.5 + 0.5, 0.0, 1.0);
        float wrap = pow(back, 2.0) * ${sss.toFixed(3)};
        gl_FragColor.rgb += gl_FragColor.rgb * vec3(${sssColor[0]}, ${sssColor[1]}, ${sssColor[2]}) * wrap;
      }
      #include <tonemapping_fragment>
    `;
    if (shader.fragmentShader.includes("#include <tonemapping_fragment>")) {
      shader.fragmentShader = "uniform vec3 uSunView;\n" + shader.fragmentShader.replace("#include <tonemapping_fragment>", inject);
    }
  };
  material.needsUpdate = true;
}

// ---- fullscreen post pipeline --------------------------------------------
// Minimal hand-rolled chain: HDR scene target -> bright-pass -> two blur
// ping-pongs -> composite (bloom + ACES + grade + vignette + sRGB). No
// dependency on three/examples, sized adaptively.
const QUAD_VERT = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

function makePostPipeline(renderer) {
  const quadScene = new THREE.Scene();
  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quadGeo = new THREE.PlaneGeometry(2, 2);
  const quad = new THREE.Mesh(quadGeo, null);
  quad.frustumCulled = false;
  quadScene.add(quad);
  const run = (mat, target) => {
    quad.material = mat;
    renderer.setRenderTarget(target);
    renderer.render(quadScene, quadCam);
  };

  const brightMat = new THREE.ShaderMaterial({
    uniforms: { tInput: { value: null }, uThreshold: { value: 0.92 }, uKnee: { value: 0.35 } },
    vertexShader: QUAD_VERT,
    fragmentShader: /* glsl */`
      varying vec2 vUv;
      uniform sampler2D tInput;
      uniform float uThreshold;
      uniform float uKnee;
      void main() {
        vec3 c = texture2D(tInput, vUv).rgb;
        float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
        float soft = clamp(lum - uThreshold + uKnee, 0.0, 2.0 * uKnee);
        soft = soft * soft / (4.0 * uKnee + 1e-4);
        float w = max(soft, lum - uThreshold) / max(lum, 1e-4);
        gl_FragColor = vec4(c * w, 1.0);
      }
    `,
    depthTest: false, depthWrite: false,
  });

  const blurMat = new THREE.ShaderMaterial({
    uniforms: { tInput: { value: null }, uDir: { value: new THREE.Vector2(1, 0) }, uTexel: { value: new THREE.Vector2() } },
    vertexShader: QUAD_VERT,
    fragmentShader: /* glsl */`
      varying vec2 vUv;
      uniform sampler2D tInput;
      uniform vec2 uDir;
      uniform vec2 uTexel;
      void main() {
        vec2 stepv = uDir * uTexel;
        vec3 acc = texture2D(tInput, vUv).rgb * 0.227027;
        acc += texture2D(tInput, vUv + stepv * 1.3846).rgb * 0.316216;
        acc += texture2D(tInput, vUv - stepv * 1.3846).rgb * 0.316216;
        acc += texture2D(tInput, vUv + stepv * 3.2308).rgb * 0.070270;
        acc += texture2D(tInput, vUv - stepv * 3.2308).rgb * 0.070270;
        gl_FragColor = vec4(acc, 1.0);
      }
    `,
    depthTest: false, depthWrite: false,
  });

  const compositeMat = new THREE.ShaderMaterial({
    uniforms: {
      tScene: { value: null },
      tBloom: { value: null },
      uBloomStrength: { value: 0.55 },
      uExposure: { value: 0.95 },
      uVignette: { value: 0.30 },
    },
    vertexShader: QUAD_VERT,
    fragmentShader: /* glsl */`
      varying vec2 vUv;
      uniform sampler2D tScene;
      uniform sampler2D tBloom;
      uniform float uBloomStrength;
      uniform float uExposure;
      uniform float uVignette;

      // ACES filmic (Narkowicz fit)
      vec3 aces(vec3 x) {
        return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
      }
      vec3 toSrgb(vec3 c) {
        vec3 lo = c * 12.92;
        vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
        return mix(lo, hi, step(0.0031308, c));
      }
      void main() {
        vec3 hdr = texture2D(tScene, vUv).rgb;
        hdr += texture2D(tBloom, vUv).rgb * uBloomStrength;
        hdr *= uExposure;
        vec3 col = aces(hdr);
        // gentle filmic grade: cool shadows, warm highlights, mild saturation
        float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
        col = mix(vec3(lum), col, 1.04);
        col += vec3(0.005, 0.011, 0.02) * (1.0 - lum);   // cool lift in shadows
        col *= vec3(1.015, 1.0, 0.985);                  // warm highlights
        vec2 vc = vUv - 0.5;
        float vig = 1.0 - uVignette * smoothstep(0.28, 0.72, dot(vc, vc) * 1.6);
        gl_FragColor = vec4(toSrgb(clamp(col * vig, 0.0, 1.0)), 1.0);
      }
    `,
    depthTest: false, depthWrite: false,
  });

  return { brightMat, blurMat, compositeMat, run };
}

// ---- planar reflection water ----------------------------------------------
// Compact mirror rig: renders the scene from the reflected camera into a
// target and shades the pond with the projective texture, wobbled by the
// noise map. Fresnel mixes reflection against the pond-bed caustics.
function makePond(renderer, noiseTex, uniforms, opts) {
  const group = new THREE.Group();
  const rtSize = opts.rtSize;
  const rt = new THREE.WebGLRenderTarget(rtSize, rtSize, {
    type: THREE.HalfFloatType,
    depthBuffer: true,
  });
  const textureMatrix = new THREE.Matrix4();
  const mirrorCam = new THREE.PerspectiveCamera();
  const planeY = opts.y;

  const waterMat = new THREE.ShaderMaterial({
    uniforms: {
      tReflect: { value: rt.texture },
      tNoise: { value: noiseTex },
      uTexMatrix: { value: textureMatrix },
      uTime: { value: 0 },
      uDeep: { value: new THREE.Color(0x1d6f6e) },
      uSunView: uniforms.uSunView,
    },
    vertexShader: /* glsl */`
      varying vec4 vMirrorCoord;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vViewDir;
      uniform mat4 uTexMatrix;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vMirrorCoord = uTexMatrix * vec4(position, 1.0);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewDir = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */`
      varying vec4 vMirrorCoord;
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vViewDir;
      uniform sampler2D tReflect;
      uniform sampler2D tNoise;
      uniform float uTime;
      uniform vec3 uDeep;
      void main() {
        // ripple the reflection lookup with two scrolling noise reads
        vec2 nuv = vUv * 3.0;
        vec2 n1 = texture2D(tNoise, nuv * 0.71 + vec2(uTime * 0.012, uTime * 0.017)).rg - 0.5;
        vec2 n2 = texture2D(tNoise, nuv * 0.43 - vec2(uTime * 0.008, uTime * 0.013)).rg - 0.5;
        vec2 wobble = (n1 + n2) * 0.014;
        vec4 mc = vMirrorCoord;
        mc.xy += wobble * mc.w;
        vec3 refl = texture2DProj(tReflect, mc).rgb;
        // fresnel: glancing angles mirror the sky, steep angles show depth
        float fres = pow(1.0 - clamp(vViewDir.z, 0.0, 1.0), 2.2) * 0.68 + 0.16;
        vec3 col = mix(uDeep, refl, clamp(fres, 0.0, 1.0));
        gl_FragColor = vec4(col, 0.82);
      }
    `,
    transparent: true,
    depthWrite: false,
  });

  const water = new THREE.Mesh(new THREE.CircleGeometry(opts.radius, 40), waterMat);
  water.rotation.x = -Math.PI / 2;
  water.position.set(opts.x, planeY, opts.z);
  group.add(water);

  // pond bed with animated caustics
  const bedMat = new THREE.ShaderMaterial({
    uniforms: {
      tNoise: { value: noiseTex },
      uTime: { value: 0 },
      uSand: { value: new THREE.Color(0xa5936a) },
    },
    vertexShader: /* glsl */`
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */`
      varying vec2 vUv;
      uniform sampler2D tNoise;
      uniform float uTime;
      uniform vec3 uSand;
      void main() {
        // classic cheap caustic: multiply two drifting noise octaves and
        // sharpen — the interference peaks read as focused sunlight webs
        vec2 uv1 = vUv * 2.6 + vec2(uTime * 0.021, uTime * 0.016);
        vec2 uv2 = vUv * 2.2 - vec2(uTime * 0.017, uTime * 0.023) + 0.37;
        float a = texture2D(tNoise, uv1).b;
        float b = texture2D(tNoise, uv2).b;
        float caus = pow(clamp(a * b * 2.8, 0.0, 1.0), 2.6);
        float depthFade = smoothstep(1.0, 0.35, length(vUv - 0.5) * 2.0);
        vec3 col = uSand * (0.75 + 0.35 * texture2D(tNoise, vUv * 4.0).r);
        col += vec3(0.65, 0.85, 0.8) * caus * 2.2;
        col *= 0.55 + 0.45 * depthFade;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const bed = new THREE.Mesh(new THREE.CircleGeometry(opts.radius * 0.985, 40), bedMat);
  bed.rotation.x = -Math.PI / 2;
  bed.position.set(opts.x, planeY - 0.14, opts.z);
  group.add(bed);

  // rim ring of dark soil so the pond sits into the lawn
  const rimMesh = new THREE.Mesh(
    new THREE.RingGeometry(opts.radius * 0.96, opts.radius * 1.14, 40),
    new THREE.MeshStandardMaterial({ color: 0x5d4f36, roughness: 1.0 })
  );
  rimMesh.rotation.x = -Math.PI / 2;
  rimMesh.position.set(opts.x, planeY - 0.015, opts.z);
  rimMesh.receiveShadow = true;
  group.add(rimMesh);

  // reflection bookkeeping
  const reflectorPlane = new THREE.Plane();
  const normal = new THREE.Vector3(0, 1, 0);
  const mirrorPos = new THREE.Vector3();
  const camWorldPos = new THREE.Vector3();
  const rotMat = new THREE.Matrix4();
  const lookAt = new THREE.Vector3();
  const view = new THREE.Vector3();
  const target = new THREE.Vector3();
  const clipPlane = new THREE.Plane();
  const clipVec = new THREE.Vector4();
  const q = new THREE.Vector4();

  function renderReflection(scene, camera, rendererRef, enabled) {
    if (!enabled) return;
    camWorldPos.setFromMatrixPosition(camera.matrixWorld);
    if (camWorldPos.y < planeY) return; // camera under water — skip
    // mirror the camera across y = planeY
    mirrorPos.copy(camWorldPos);
    mirrorPos.y = 2 * planeY - camWorldPos.y;
    rotMat.extractRotation(camera.matrixWorld);
    lookAt.set(0, 0, -1).applyMatrix4(rotMat).add(camWorldPos);
    lookAt.y = 2 * planeY - lookAt.y;
    mirrorCam.position.copy(mirrorPos);
    mirrorCam.up.set(0, -1, 0);
    mirrorCam.lookAt(lookAt);
    mirrorCam.fov = camera.fov;
    mirrorCam.aspect = camera.aspect;
    mirrorCam.near = camera.near;
    mirrorCam.far = camera.far;
    mirrorCam.updateProjectionMatrix();
    mirrorCam.updateMatrixWorld();

    // projective texture matrix
    textureMatrix.set(
      0.5, 0, 0, 0.5,
      0, 0.5, 0, 0.5,
      0, 0, 0.5, 0.5,
      0, 0, 0, 1
    );
    textureMatrix.multiply(mirrorCam.projectionMatrix);
    textureMatrix.multiply(mirrorCam.matrixWorldInverse);

    // oblique near-plane clipping at the water plane, so nothing below
    // the surface leaks into the reflection
    reflectorPlane.setFromNormalAndCoplanarPoint(normal, new THREE.Vector3(opts.x, planeY, opts.z));
    reflectorPlane.applyMatrix4(mirrorCam.matrixWorldInverse);
    clipVec.set(reflectorPlane.normal.x, reflectorPlane.normal.y, reflectorPlane.normal.z, reflectorPlane.constant);
    const proj = mirrorCam.projectionMatrix;
    q.x = (Math.sign(clipVec.x) + proj.elements[8]) / proj.elements[0];
    q.y = (Math.sign(clipVec.y) + proj.elements[9]) / proj.elements[5];
    q.z = -1.0;
    q.w = (1.0 + proj.elements[10]) / proj.elements[14];
    clipVec.multiplyScalar(2.0 / clipVec.dot(q));
    proj.elements[2] = clipVec.x;
    proj.elements[6] = clipVec.y;
    proj.elements[10] = clipVec.z + 1.0 - 0.003;
    proj.elements[14] = clipVec.w;

    water.visible = false;
    bed.visible = false;
    const prevRT = rendererRef.getRenderTarget();
    rendererRef.setRenderTarget(rt);
    rendererRef.render(scene, mirrorCam);
    rendererRef.setRenderTarget(prevRT);
    water.visible = true;
    bed.visible = true;
  }

  return { group, waterMat, bedMat, renderReflection };
}

function boot() {
  if (window.__yard3dBooted) return;
  window.__yard3dBooted = true;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "low-power" });
  } catch (err) {
    return; // no WebGL — the illustrated SVG fallback stays visible
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Tone mapping happens in the composite pass — the renderer itself stays
  // linear so bloom math is correct HDR.
  renderer.toneMapping = THREE.NoToneMapping;
  const canvas = renderer.domElement;
  canvas.id = "yard3d-canvas";
  canvas.setAttribute("aria-hidden", "true");
  document.body.appendChild(canvas);

  // ---- adaptive quality ---------------------------------------------------
  const memory = navigator.deviceMemory || 8;
  const cores = navigator.hardwareConcurrency || 8;
  const smallScreen = Math.min(window.innerWidth, window.innerHeight) < 560;
  let tier = memory <= 4 || cores <= 4 ? 1 : 2; // 2 high, 1 medium, 0 low
  if (smallScreen) tier = Math.min(tier, 1);
  const tiers = {
    bloom: () => tier >= 1,
    reflections: () => tier >= 1,
    shafts: () => tier >= 2,
    shadowSize: () => (tier >= 2 ? 2048 : 1024),
  };

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x9fd4e8);
  // exponential height-feeling haze — distant hills dissolve into the sky
  scene.fog = new THREE.FogExp2(0xbfe3ec, 0.016);

  const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 120);

  const hemi = new THREE.HemisphereLight(0xfff6e8, 0x8fc57e, 0.9);
  scene.add(hemi);
  const sunLight = new THREE.DirectionalLight(0xfff0d4, 2.1);
  sunLight.position.set(7, 10, 3);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(tiers.shadowSize(), tiers.shadowSize());
  sunLight.shadow.camera.left = -12;
  sunLight.shadow.camera.right = 12;
  sunLight.shadow.camera.top = 12;
  sunLight.shadow.camera.bottom = -12;
  sunLight.shadow.camera.far = 40;
  sunLight.shadow.bias = -0.0015;
  sunLight.shadow.radius = 4;
  scene.add(sunLight);
  // faint cool fill from the opposite side so shadows never go dead-flat
  const fill = new THREE.DirectionalLight(0xbcd8ff, 0.35);
  fill.position.set(-6, 4, 6);
  scene.add(fill);

  const noiseTex = makeNoiseTexture();
  const stylizeU = makeStylizeUniforms();

  // ---- ground: soft rolling hills over a procedurally textured lawn ----
  const aoSpots = [
    [-5.8, -3.6, 3.4, 0.5],  // house
    [4.6, -4.6, 1.9, 0.42],  // big tree
    [-8.2, -7.5, 1.6, 0.4],
    [8.4, -7.8, 1.7, 0.4],
    [0.8, -9.5, 1.3, 0.38],
    [-3.4, -4.4, 1.0, 0.3],
    [-7.4, -3.6, 0.9, 0.3],
    [3.2, -3.4, 0.9, 0.3],
    [5.6, -3.2, 0.7, 0.25],
    [3.9, 1.9, 1.9, 0.22],   // pond fringe
  ];
  const groundAlbedo = makeGroundAlbedo(aoSpots);
  groundAlbedo.colorSpace = THREE.SRGBColorSpace;
  const groundMat = new THREE.MeshStandardMaterial({
    map: groundAlbedo,
    roughnessMap: makeGroundRoughness(),
    normalMap: makeGroundNormal(),
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughness: 1.0,
    metalness: 0.0,
  });
  const ground = new THREE.Mesh(new THREE.CircleGeometry(34, 48), groundMat);
  ground.rotation.x = -Math.PI / 2;
  // CircleGeometry uvs already span 0..1 across the 68-unit disc, which is
  // exactly the mapping the baked-AO texture was authored in.
  ground.receiveShadow = true;
  scene.add(ground);
  const hillMatA = new THREE.MeshStandardMaterial({ color: 0x93c47f, roughness: 0.95 });
  const hillMatB = new THREE.MeshStandardMaterial({ color: 0x6fae52, roughness: 0.95 });
  for (const [x, z, r, mat] of [
    [-13, -14, 9, hillMatA], [2, -17, 11, hillMatB], [14, -13, 8, hillMatA], [-4, -20, 12, hillMatA],
  ]) {
    const hill = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), mat);
    hill.scale.y = 0.28;
    hill.position.set(x, -r * 0.06, z);
    scene.add(hill);
    injectStylization(mat, stylizeU, { rim: 0.1, sss: 0.12 });
  }

  const loader = new GLTFLoader();
  const cache = {};
  function loadGlb(name) {
    if (!cache[name]) {
      cache[name] = loader.loadAsync(BASE + name).then((g) => {
        g.scene.traverse((node) => {
          if (node.isMesh) {
            node.castShadow = true;
            if (node.material) {
              node.material.roughness = 0.9;
              node.material.metalness = 0.0;
              // leaf-like materials (green-dominant) get a stronger sunlit
              // translucency; trunks, stone and walls get a gentle rim only
              const c = node.material.color;
              const leafy = c && c.g > c.r * 1.05 && c.g > c.b * 1.15;
              injectStylization(node.material, stylizeU, leafy
                ? { rim: 0.12, sss: 0.3, sssColor: [0.72, 1.0, 0.42] }
                : { rim: 0.12, sss: 0.05 });
            }
          }
        });
        return g.scene;
      });
    }
    return cache[name].then((src) => src.clone(true));
  }
  function place(name, x, y, z, opts = {}) {
    return loadGlb(name).then((obj) => {
      obj.position.set(x, y, z);
      if (opts.ry !== undefined) obj.rotation.y = opts.ry;
      if (opts.s !== undefined) obj.scale.setScalar(opts.s);
      if (opts.sy !== undefined) obj.scale.y = opts.sy;
      scene.add(obj);
      return obj;
    });
  }

  const swayers = [];
  const clouds = [];

  // ---- buildings and greenery (Kenney CC0) ----
  place("building-type-c.glb", -5.8, 0, -3.6, { ry: 0.5, s: 1.45 });
  place("tree_detailed.glb", 4.6, 0, -4.6, { s: 1.5 }).then((t) => swayers.push({ obj: t, amp: 0.012, speed: 0.7 }));
  place("tree_default.glb", -8.2, 0, -7.5, { s: 1.25 }).then((t) => swayers.push({ obj: t, amp: 0.01, speed: 0.55 }));
  place("tree_blocks.glb", 8.4, 0, -7.8, { s: 1.35 }).then((t) => swayers.push({ obj: t, amp: 0.011, speed: 0.62 }));
  place("tree_default.glb", 0.8, 0, -9.5, { s: 1.0 }).then((t) => swayers.push({ obj: t, amp: 0.009, speed: 0.5 }));
  place("plant_bushLarge.glb", -3.4, 0, -4.4, { s: 1.1 });
  place("plant_bush.glb", -7.4, 0, -3.6, { s: 1.2 });
  place("plant_bush.glb", 3.2, 0, -3.4, { s: 1.0 });
  place("mushroom_redGroup.glb", 5.6, 0, -3.2, { s: 1.0 });

  // picket fence marching across the right side of the yard
  for (let i = 0; i < 7; i++) {
    place("fence_simple.glb", 0.6 + i * 1.32, 0, -2.1 + i * 0.08, { ry: -0.06 });
  }

  // flowers and grass tufts scattered through the front yard
  const flowerKinds = ["flower_yellowA.glb", "flower_redA.glb", "flower_purpleA.glb"];
  const spots = [
    [-3.8, -1.2], [-2.6, 0.4], [2.2, 0.8], [3.6, -0.8], [5.4, -1.6], [-5.2, -2.2],
    [1.2, 1.6], [-1.6, 1.8], [6.6, -0.2], [-4.6, 0.8], [6.1, 0.5], [0.2, -1.6],
  ];
  spots.forEach(([x, z], i) => {
    place(flowerKinds[i % 3], x, 0, z, { ry: Math.random() * 6.28, s: 1.1 })
      .then((f) => swayers.push({ obj: f, amp: 0.05, speed: 1.1 + (i % 5) * 0.17, flower: true }));
  });
  const grassSpots = [
    [-3.0, 1.4], [1.6, 3.4], [-6.4, -0.6], [6.2, 0.9], [0.6, 0.6], [-2.0, -2.6],
    [7.4, -2.6], [-7.6, -4.4], [4.8, -2.9], [-0.8, 2.4],
  ];
  grassSpots.forEach(([x, z], i) => {
    place(i % 2 ? "grass.glb" : "grass_large.glb", x, 0, z, { ry: Math.random() * 6.28 });
  });

  // stone path from the house door toward the front
  place("path-stones-messy.glb", -4.0, 0.01, -3.4, { ry: 0.9, s: 1.0 });
  place("path-stones-short.glb", -2.9, 0.01, -2.0, { ry: 0.7, s: 1.0 });
  place("path-stones-short.glb", -2.0, 0.01, -0.6, { ry: 0.4, s: 1.0 });

  // ---- the pond: planar reflection over an animated caustic bed ----
  const pond = makePond(renderer, noiseTex, stylizeU, { x: 3.9, y: 0.02, z: 1.9, radius: 1.55, rtSize: 512 });
  scene.add(pond.group);
  // reeds at the pond edge
  place("grass_large.glb", 2.6, 0.02, 1.2, { ry: 1.2 });
  place("grass_large.glb", 5.1, 0.02, 1.4, { ry: 2.8 });
  place("grass.glb", 4.9, 0.02, 2.9, { ry: 0.4 });

  // ---- sun: HDR-bright so the bloom pass gives it a real halo ----
  const sunGroup = new THREE.Group();
  const sunMat = new THREE.MeshBasicMaterial({ color: 0xffd968 });
  sunMat.color.setRGB(3.4, 2.5, 1.35); // HDR — the bloom threshold catches this
  const sunBall = new THREE.Mesh(new THREE.IcosahedronGeometry(0.9, 1), sunMat);
  sunGroup.add(sunBall);
  loader.loadAsync(BASE + "sun.glb").then((g) => {
    const model = g.scene;
    const box = new THREE.Box3().setFromObject(model);
    const size = Math.max(box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z) || 1;
    model.scale.setScalar(2.1 / size);
    const c = box.getCenter(new THREE.Vector3()).multiplyScalar(2.1 / size);
    model.position.sub(c);
    model.traverse((n) => {
      if (n.isMesh) {
        const m = new THREE.MeshBasicMaterial({ color: 0xffd968 });
        m.color.setRGB(3.4, 2.5, 1.35);
        n.material = m;
      }
    });
    sunGroup.remove(sunBall);
    sunGroup.add(model);
  }).catch(() => {});
  const rayMat = new THREE.MeshBasicMaterial({ color: 0xffd968, transparent: true, opacity: 0.75 });
  rayMat.color.setRGB(2.6, 2.0, 1.0);
  const rays = new THREE.Group();
  for (let i = 0; i < 8; i++) {
    const ray = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.55, 5), rayMat);
    const a = (i / 8) * Math.PI * 2;
    ray.position.set(Math.cos(a) * 1.45, Math.sin(a) * 1.45, 0);
    ray.rotation.z = a - Math.PI / 2;
    rays.add(ray);
  }
  sunGroup.add(rays);
  sunGroup.position.set(4.6, 4.4, -10);
  scene.add(sunGroup);

  // ---- clouds: clustered spheres, drifting (replaced by CC0 models if present) ----
  let cloudTemplate = null;
  loader.loadAsync(BASE + "cloud_b.glb").then((g) => {
    g.scene.traverse((n) => {
      if (n.isMesh) n.material = new THREE.MeshLambertMaterial({ color: 0xfffdf3 });
    });
    cloudTemplate = g.scene;
  }).catch(() => { cloudTemplate = null; });
  function proceduralCloud() {
    if (cloudTemplate) return cloudTemplate.clone(true);
    const g = new THREE.Group();
    const mat = new THREE.MeshLambertMaterial({ color: 0xfffdf3 });
    for (const [x, y, z, r] of [[0, 0, 0, 0.62], [0.62, -0.08, 0.1, 0.44], [-0.58, -0.1, 0.05, 0.4], [0.2, 0.22, -0.1, 0.4], [-0.2, 0.12, 0.15, 0.38]]) {
      const puff = new THREE.Mesh(new THREE.IcosahedronGeometry(r, 1), mat);
      puff.position.set(x, y, z);
      g.add(puff);
    }
    return g;
  }
  function addCloud(x, y, z, s, speed) {
    const cloud = proceduralCloud();
    cloud.position.set(x, y, z);
    cloud.scale.setScalar(s);
    scene.add(cloud);
    clouds.push({ obj: cloud, speed, baseY: y });
  }
  addCloud(-6.5, 4.3, -9, 1.35, 0.14);
  addCloud(2.5, 4.7, -10.5, 1.55, 0.1);
  addCloud(8, 3.9, -8.5, 1.05, 0.18);
  addCloud(-1.6, 3.6, -7.5, 0.8, 0.22);

  // ---- volumetric feel: sun shafts plus low drifting mist ---------------
  // Not true raymarching — camera-facing additive planes with soft noise
  // alpha — but layered against the fog it reads as morning air.
  const shafts = new THREE.Group();
  const shaftMat = new THREE.ShaderMaterial({
    uniforms: { tNoise: { value: noiseTex }, uTime: { value: 0 } },
    vertexShader: /* glsl */`
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */`
      varying vec2 vUv;
      uniform sampler2D tNoise;
      uniform float uTime;
      void main() {
        float drift = texture2D(tNoise, vec2(vUv.x * 0.8 + uTime * 0.008, vUv.y * 0.15)).r;
        float beam = smoothstep(0.0, 0.35, vUv.x) * smoothstep(1.0, 0.55, vUv.x);
        float fadeY = smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.6, vUv.y);
        float a = beam * fadeY * (0.4 + drift * 0.6) * 0.16;
        gl_FragColor = vec4(vec3(1.0, 0.94, 0.78) * a, a);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  for (const [x, y, z, w, h, rz] of [
    [3.4, 2.6, -6.5, 2.6, 7.5, 0.5],
    [5.8, 2.4, -5.2, 1.7, 6.5, 0.42],
    [1.6, 2.8, -7.8, 3.2, 8.0, 0.58],
  ]) {
    const shaft = new THREE.Mesh(new THREE.PlaneGeometry(w, h), shaftMat);
    shaft.position.set(x, y, z);
    shaft.rotation.z = rz;
    shafts.add(shaft);
  }
  scene.add(shafts);

  const mistMat = new THREE.ShaderMaterial({
    uniforms: { tNoise: { value: noiseTex }, uTime: { value: 0 } },
    vertexShader: /* glsl */`
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */`
      varying vec2 vUv;
      uniform sampler2D tNoise;
      uniform float uTime;
      void main() {
        vec2 uv = vUv * vec2(2.2, 1.0) + vec2(uTime * 0.01, 0.0);
        float n = texture2D(tNoise, uv).g;
        float edge = smoothstep(0.0, 0.3, vUv.x) * smoothstep(1.0, 0.7, vUv.x)
                   * smoothstep(0.0, 0.4, vUv.y) * smoothstep(1.0, 0.6, vUv.y);
        float a = edge * n * 0.24;
        gl_FragColor = vec4(vec3(0.9, 0.97, 1.0), a);
      }
    `,
    transparent: true,
    depthWrite: false,
  });
  const mists = [];
  for (const [x, z, w] of [[-2, -5.5, 9], [5, -4, 7], [-7, -3, 6.5]]) {
    const mist = new THREE.Mesh(new THREE.PlaneGeometry(w, w * 0.24), mistMat);
    mist.position.set(x, 0.34, z);
    scene.add(mist);
    mists.push(mist);
  }

  // ---- fireflies: HDR-bright drifting sparks the bloom picks up ----------
  const fireflyCount = 14;
  const fireflyGeo = new THREE.BufferGeometry();
  const ffPos = new Float32Array(fireflyCount * 3);
  const ffSeed = [];
  for (let i = 0; i < fireflyCount; i++) {
    ffPos[i * 3] = -5 + Math.random() * 11;
    ffPos[i * 3 + 1] = 0.3 + Math.random() * 1.3;
    ffPos[i * 3 + 2] = -4.5 + Math.random() * 5.5;
    ffSeed.push(Math.random() * 20);
  }
  fireflyGeo.setAttribute("position", new THREE.BufferAttribute(ffPos, 3));
  const fireflyMat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 } },
    vertexShader: /* glsl */`
      uniform float uTime;
      varying float vPulse;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        float ph = position.x * 7.7 + position.z * 3.3;
        vPulse = 0.55 + 0.45 * sin(uTime * 1.7 + ph);
        gl_PointSize = (34.0 * vPulse + 10.0) / max(1.0, -mv.z);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */`
      varying float vPulse;
      void main() {
        vec2 d = gl_PointCoord - 0.5;
        float fall = smoothstep(0.5, 0.05, length(d));
        // HDR color — bloom turns these into soft glowing motes
        gl_FragColor = vec4(vec3(1.9, 1.65, 0.75) * fall * vPulse, fall * vPulse);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const fireflies = new THREE.Points(fireflyGeo, fireflyMat);
  scene.add(fireflies);

  // ---- petals drifting down from the big tree ----
  const petalMat = new THREE.MeshBasicMaterial({ color: 0xff9d76, side: THREE.DoubleSide });
  const petals = [];
  for (let i = 0; i < 7; i++) {
    const petal = new THREE.Mesh(new THREE.CircleGeometry(0.06, 5), petalMat);
    petal.position.set(4.6 + (Math.random() - 0.5) * 1.6, 1.6 + Math.random() * 2, -4.4 + (Math.random() - 0.5) * 1.4);
    petal.userData = { t: Math.random() * 8, spin: 1 + Math.random() * 2 };
    scene.add(petal);
    petals.push(petal);
  }

  // ---- birds: simple flapping chevrons crossing the sky ----
  const birds = [];
  const birdMat = new THREE.MeshBasicMaterial({ color: 0x5a4632 });
  for (const [y, z, speed, offset] of [[4.6, -8, 1.1, 0], [5.4, -10, 0.8, 14]]) {
    const bird = new THREE.Group();
    const wingL = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.12), birdMat);
    const wingR = wingL.clone();
    wingL.position.x = -0.15; wingR.position.x = 0.15;
    bird.add(wingL, wingR);
    bird.position.set(-16 + offset, y, z);
    bird.userData = { speed, wingL, wingR, y };
    scene.add(bird);
    birds.push(bird);
  }

  // ---- butterfly fluttering through the yard ----
  let butterfly = null;
  loader.loadAsync(BASE + "butterfly.glb").then((g) => {
    const model = g.scene;
    const box = new THREE.Box3().setFromObject(model);
    const size = Math.max(box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z) || 1;
    model.scale.setScalar(0.3 / size);
    const c = box.getCenter(new THREE.Vector3()).multiplyScalar(0.3 / size);
    model.position.sub(c);
    butterfly = new THREE.Group();
    butterfly.add(model);
    scene.add(butterfly);
  }).catch(() => { butterfly = null; });

  // ---- the companion herself ----
  let vrm = null;
  let vrmHead = 1.4;
  const vrmLoader = new GLTFLoader();
  vrmLoader.register((parser) => new VRMLoaderPlugin(parser));
  vrmLoader.loadAsync(new URL("avatar.vrm", import.meta.url).href).then((g) => {
    vrm = g.userData.vrm;
    VRMUtils.rotateVRM0(vrm);
    const box = new THREE.Box3().setFromObject(vrm.scene);
    const h = box.max.y - box.min.y;
    const target = 1.74;
    const sc = target / h;
    vrm.scene.scale.setScalar(sc);
    vrm.scene.position.set(-1.35, 0, 0.6);
    vrm.scene.rotation.y = Math.PI + 0.1 + Math.PI / 12;
    vrm.scene.traverse((n) => {
      if (n.isMesh) {
        n.castShadow = true;
        // skin reads softer with a warm wrap; cloth keeps just the rim —
        // both lift her silhouette out of the bright yard behind
        injectStylization(n.material, stylizeU, { rim: 0.11, sss: 0.14, sssColor: [1.0, 0.62, 0.5] });
      }
    });
    scene.add(vrm.scene);
    vrmHead = (box.max.y - (box.max.y - box.min.y) * 0.18) * sc;
  }).catch(() => { vrm = null; });

  const bone = (n) => (vrm ? vrm.humanoid.getNormalizedBoneNode(n) : null);
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const ease = (x) => x * x * (3 - 2 * x);

  function animateVrm(t, dt) {
    if (!vrm) return;
    const T = t % 6;
    const reset = ["leftUpperArm", "rightUpperArm", "leftLowerArm", "rightLowerArm", "rightHand", "spine", "head"];
    for (const n of reset) {
      const b = bone(n);
      if (b) b.rotation.set(0, 0, 0);
    }
    const set = (n, x, y, z) => {
      const b = bone(n);
      if (b) b.rotation.set(x, y, z);
    };
    set("leftUpperArm", 0, 0, 1.2);
    set("rightUpperArm", 0, 0, -1.2);
    set("leftLowerArm", 0, 0, 0.12);
    set("rightLowerArm", 0, 0, -0.12);
    const spine = bone("spine");
    if (spine) spine.rotation.set(0.02 * Math.sin((2 * Math.PI * T) / 3), 0, 0.03 * Math.sin((2 * Math.PI * T) / 6));
    const head = bone("head");
    if (head) head.rotation.z = 0.035 * Math.sin((2 * Math.PI * T) / 6 + 0.8);
    let w = 0;
    if (T >= 0.2 && T <= 2.0) {
      w = ease(clamp((T - 0.2) / 0.3, 0, 1)) * ease(clamp((2.0 - T) / 0.3, 0, 1));
    }
    if (w > 0) {
      const osc = Math.sin(2 * Math.PI * 2.2 * (T - 0.2));
      set("rightUpperArm", 0, 0, -1.2 + w * (0.65 + 0.12 * osc));
      set("rightLowerArm", 0, 0, -0.12 + w * (2.1 + 0.35 * osc));
      // Curl the wrist outward so the open palm faces the viewer instead of
      // edge-on; scaled by w so it blends in and out with the wave.
      set("rightHand", 1.2 * w, 0, 0);
      if (head) head.rotation.z += w * 0.1;
    }
    let blink = 0;
    for (const tb of [3.0, 5.0]) {
      const d = Math.abs(T - tb);
      if (d < 0.09) blink = Math.max(blink, 1 - d / 0.09);
    }
    if (vrm.expressionManager) {
      vrm.expressionManager.setValue("relaxed", 0.55);
      vrm.expressionManager.setValue("happy", 0.85 * w);
      vrm.expressionManager.setValue("blink", blink);
    }
    vrm.update(dt);
  }

  // ---- framing: wide screens push her to the left third, portrait centers ----
  function frame() {
    const aspect = window.innerWidth / window.innerHeight;
    camera.aspect = aspect;
    if (window.__yard3dLockCam) {
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
      resizeTargets();
      return;
    }
    if (aspect >= 1.05) {
      camera.position.set(1.9, 2.15, 7.6);
      camera.lookAt(0.6, 1.25, 0);
    } else {
      camera.position.set(-0.6, 2.0, 8.6);
      camera.lookAt(-0.9, 1.2, 0);
    }
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    resizeTargets();
  }

  // ---- HDR render targets + post chain ----
  const post = makePostPipeline(renderer);
  let sceneRT = null;
  let bloomA = null;
  let bloomB = null;
  function makeTargets(w, h) {
    if (sceneRT) { sceneRT.dispose(); bloomA.dispose(); bloomB.dispose(); }
    const rtOpts = { type: THREE.HalfFloatType, depthBuffer: true };
    sceneRT = new THREE.WebGLRenderTarget(w, h, rtOpts);
    const bw = Math.max(1, w >> 2), bh = Math.max(1, h >> 2);
    bloomA = new THREE.WebGLRenderTarget(bw, bh, { type: THREE.HalfFloatType });
    bloomB = new THREE.WebGLRenderTarget(bw, bh, { type: THREE.HalfFloatType });
  }
  function resizeTargets() {
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    makeTargets(size.x, size.y);
  }
  resizeTargets();
  frame();
  window.addEventListener("resize", frame);

  // debug hook: lets tooling inspect framing and materials in the live scene
  window.__yard3d = { scene, camera, renderer, sunLight, pond, get tier() { return tier; } };

  const clock = new THREE.Clock();
  let running = true;
  document.addEventListener("visibilitychange", () => {
    running = !document.hidden;
    if (running) clock.getDelta();
  });

  // ---- adaptive quality: fps-driven tier stepping --------------------------
  let fpsAcc = 0, fpsN = 0, fpsTimer = 0, calmTimer = 0;
  function adaptQuality(dt) {
    fpsAcc += dt; fpsN++; fpsTimer += dt;
    if (fpsTimer < 2) return;
    const avg = fpsN / fpsAcc; // frames per second
    fpsAcc = 0; fpsN = 0; fpsTimer = 0;
    if (avg < 27 && tier > 0) {
      tier--;
      calmTimer = 0;
      applyTier();
    } else if (avg > 52 && tier < 2) {
      calmTimer += 2;
      if (calmTimer >= 8) {
        tier++;
        calmTimer = 0;
        applyTier();
      }
    } else {
      calmTimer = 0;
    }
  }
  function applyTier() {
    const s = tiers.shadowSize();
    if (sunLight.shadow.mapSize.x !== s) {
      sunLight.shadow.mapSize.set(s, s);
      if (sunLight.shadow.map) {
        sunLight.shadow.map.dispose();
        sunLight.shadow.map = null;
      }
    }
  }

  const sunWorldDir = new THREE.Vector3();
  function tick() {
    requestAnimationFrame(tick);
    if (!running || document.querySelector('[data-testid="stDialog"], [role="dialog"]')) return;
    const dt = Math.min(clock.getDelta(), 0.1);
    const t = clock.elapsedTime;
    if (!REDUCED) {
      for (const c of clouds) {
        c.obj.position.x += c.speed * dt;
        if (c.obj.position.x > 18) c.obj.position.x = -18;
        c.obj.position.y = c.baseY + Math.sin(t * 0.4 + c.baseY) * 0.12;
      }
      rays.rotation.z = t * 0.08;
      const pulse = 1 + Math.sin(t * 1.4) * 0.035;
      sunGroup.scale.setScalar(pulse);
      for (const s of swayers) {
        s.obj.rotation.z = Math.sin(t * s.speed) * s.amp;
      }
      for (const petal of petals) {
        petal.userData.t += dt;
        const pt = petal.userData.t % 8;
        petal.position.y = 1.8 + 2.2 * (1 - pt / 8);
        petal.position.x += Math.sin(t * 1.3 + petal.userData.spin) * dt * 0.18;
        petal.rotation.x = t * petal.userData.spin;
        petal.rotation.y = t * petal.userData.spin * 0.7;
        petal.visible = pt < 7.4;
      }
      for (const bird of birds) {
        bird.position.x += bird.userData.speed * dt;
        if (bird.position.x > 18) bird.position.x = -18;
        const flap = Math.sin(t * 9) * 0.55;
        bird.userData.wingL.rotation.y = 0;
        bird.userData.wingL.rotation.z = flap;
        bird.userData.wingR.rotation.z = -flap;
      }
      if (butterfly) {
        const bt = (t % 22) / 22 * Math.PI * 2;
        butterfly.position.set(
          0.5 + Math.cos(bt) * 3.4,
          1.1 + Math.sin(t * 2.1) * 0.25 + Math.sin(bt * 2) * 0.5,
          -0.8 + Math.sin(bt) * 2.2
        );
        butterfly.rotation.y = -bt + Math.PI / 2;
        butterfly.rotation.z = Math.sin(t * 14) * 0.18;
      }
      animateVrm(t, dt);
    } else if (vrm) {
      vrm.update(dt);
    }

    // shared sun direction in view space — rim and translucency key off it
    sunWorldDir.copy(sunLight.position).normalize();
    stylizeU.uSunView.value.copy(sunWorldDir).transformDirection(camera.matrixWorldInverse);

    // animate the water, mist, shafts and fireflies
    pond.waterMat.uniforms.uTime.value = t;
    pond.bedMat.uniforms.uTime.value = t;
    shaftMat.uniforms.uTime.value = t;
    mistMat.uniforms.uTime.value = t;
    fireflyMat.uniforms.uTime.value = t;
    shafts.visible = tiers.shafts();
    for (const mist of mists) mist.lookAt(camera.position.x, mist.position.y, camera.position.z);

    adaptQuality(dt);

    // 1. reflection pass (mirrored camera into its own target)
    pond.renderReflection(scene, camera, renderer, tiers.reflections());

    // 2. HDR scene pass
    renderer.setRenderTarget(sceneRT);
    renderer.render(scene, camera);

    // 3. bloom chain at quarter res
    if (tiers.bloom()) {
      post.brightMat.uniforms.tInput.value = sceneRT.texture;
      post.run(post.brightMat, bloomA);
      const bw = bloomA.width, bh = bloomA.height;
      post.blurMat.uniforms.uTexel.value.set(1 / bw, 1 / bh);
      for (let i = 0; i < 2; i++) {
        post.blurMat.uniforms.tInput.value = bloomA.texture;
        post.blurMat.uniforms.uDir.value.set(1 + i, 0);
        post.run(post.blurMat, bloomB);
        post.blurMat.uniforms.tInput.value = bloomB.texture;
        post.blurMat.uniforms.uDir.value.set(0, 1 + i);
        post.run(post.blurMat, bloomA);
      }
      post.compositeMat.uniforms.tBloom.value = bloomA.texture;
      post.compositeMat.uniforms.uBloomStrength.value = 0.55;
    } else {
      post.compositeMat.uniforms.tBloom.value = bloomA.texture;
      post.compositeMat.uniforms.uBloomStrength.value = 0.0;
    }

    // 4. composite to screen: bloom + ACES + grade + vignette + sRGB
    post.compositeMat.uniforms.tScene.value = sceneRT.texture;
    post.run(post.compositeMat, null);
  }
  tick();
}

boot();
