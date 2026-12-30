/* DyadLink companion yard — a real-time 3D scene rendered behind the app.
 *
 * Models: Kenney Nature Kit + City Kit (Suburban), both CC0
 * (see static/yard3d/KENNEY-LICENSE.txt). The companion is the same VRM
 * used in video calls. Clouds drift, the sun turns, trees sway, petals
 * fall, and Xiaoban waves hello on a loop.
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


function boot() {
  if (window.__yard3dBooted) return;
  window.__yard3dBooted = true;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  } catch (err) {
    return; // no WebGL — the illustrated SVG fallback stays visible
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const canvas = renderer.domElement;
  canvas.id = "yard3d-canvas";
  canvas.setAttribute("aria-hidden", "true");
  document.body.appendChild(canvas);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xa7dcec);
  scene.fog = new THREE.Fog(0xc9ebee, 16, 46);

  const camera = new THREE.PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.1, 120);

  const hemi = new THREE.HemisphereLight(0xffffff, 0x9fd08a, 1.15);
  scene.add(hemi);
  const sunLight = new THREE.DirectionalLight(0xfff3d6, 2.0);
  sunLight.position.set(6, 10, 4);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(1024, 1024);
  sunLight.shadow.camera.left = -12;
  sunLight.shadow.camera.right = 12;
  sunLight.shadow.camera.top = 12;
  sunLight.shadow.camera.bottom = -12;
  sunLight.shadow.camera.far = 40;
  sunLight.shadow.bias = -0.002;
  scene.add(sunLight);

  // ---- ground: soft rolling hills built from displaced planes ----
  const groundMat = new THREE.MeshLambertMaterial({ color: 0x83bf62 });
  const ground = new THREE.Mesh(new THREE.CircleGeometry(34, 48), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);
  const hillMatA = new THREE.MeshLambertMaterial({ color: 0x9fd08a });
  const hillMatB = new THREE.MeshLambertMaterial({ color: 0x6bb04c });
  for (const [x, z, r, mat] of [
    [-13, -14, 9, hillMatA], [2, -17, 11, hillMatB], [14, -13, 8, hillMatA], [-4, -20, 12, hillMatA],
  ]) {
    const hill = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), mat);
    hill.scale.y = 0.28;
    hill.position.set(x, -r * 0.06, z);
    scene.add(hill);
  }

  const loader = new GLTFLoader();
  const cache = {};
  function loadGlb(name) {
    if (!cache[name]) {
      cache[name] = loader.loadAsync(BASE + name).then((g) => {
        g.scene.traverse((node) => {
          if (node.isMesh) {
            node.castShadow = true;
            if (node.material) node.material.roughness = 0.9;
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
    [1.2, 1.6], [-1.6, 1.8], [6.6, -0.2], [-4.6, 0.8], [4.4, 1.4], [0.2, -1.6],
  ];
  spots.forEach(([x, z], i) => {
    place(flowerKinds[i % 3], x, 0, z, { ry: Math.random() * 6.28, s: 1.1 })
      .then((f) => swayers.push({ obj: f, amp: 0.05, speed: 1.1 + (i % 5) * 0.17, flower: true }));
  });
  const grassSpots = [
    [-3.0, 1.4], [2.8, 1.9], [-6.4, -0.6], [6.2, 0.9], [0.6, 0.6], [-2.0, -2.6],
    [7.4, -2.6], [-7.6, -4.4], [4.8, -2.9], [-0.8, 2.4],
  ];
  grassSpots.forEach(([x, z], i) => {
    place(i % 2 ? "grass.glb" : "grass_large.glb", x, 0, z, { ry: Math.random() * 6.28 });
  });

  // stone path from the house door toward the front
  place("path-stones-messy.glb", -4.0, 0.01, -3.4, { ry: 0.9, s: 1.0 });
  place("path-stones-short.glb", -2.9, 0.01, -2.0, { ry: 0.7, s: 1.0 });
  place("path-stones-short.glb", -2.0, 0.01, -0.6, { ry: 0.4, s: 1.0 });

  // ---- sun: a warm low-poly sphere with a halo of rays ----
  const sunGroup = new THREE.Group();
  const sunBall = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.9, 1),
    new THREE.MeshBasicMaterial({ color: 0xffd968 })
  );
  sunGroup.add(sunBall);
  loader.loadAsync(BASE + "sun.glb").then((g) => {
    const model = g.scene;
    const box = new THREE.Box3().setFromObject(model);
    const size = Math.max(box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z) || 1;
    model.scale.setScalar(2.1 / size);
    const c = box.getCenter(new THREE.Vector3()).multiplyScalar(2.1 / size);
    model.position.sub(c);
    model.traverse((n) => { if (n.isMesh) n.material = new THREE.MeshBasicMaterial({ color: 0xffd968 }); });
    sunGroup.remove(sunBall);
    sunGroup.add(model);
  }).catch(() => {});
  const rayMat = new THREE.MeshBasicMaterial({ color: 0xffd968, transparent: true, opacity: 0.75 });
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
    vrm.scene.traverse((n) => { if (n.isMesh) n.castShadow = true; });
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
    if (aspect >= 1.05) {
      camera.position.set(1.9, 2.15, 7.6);
      camera.lookAt(0.6, 1.25, 0);
    } else {
      camera.position.set(-0.6, 2.0, 8.6);
      camera.lookAt(-0.9, 1.2, 0);
    }
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  }
  frame();
  window.addEventListener("resize", frame);

  const clock = new THREE.Clock();
  let running = true;
  document.addEventListener("visibilitychange", () => {
    running = !document.hidden;
    if (running) clock.getDelta();
  });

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
    renderer.render(scene, camera);
  }
  tick();
}

boot();
