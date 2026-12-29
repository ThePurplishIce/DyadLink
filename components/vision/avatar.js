// DyadLink — 3D companion avatar ("小伴").
//
// Loads a VRM character (static/avatar.vrm, VRoid "AvatarSample_E", CC0-style
// terms — see static/AVATAR_LICENSE.md) with three.js + @pixiv/three-vrm from
// a local bundle (static/avatar-vendor.js, built from components/vision/vendor).
// Nothing is fetched from a third-party CDN.
//
// It is concatenated in front of main.js by modules/vision_component.py, so
// everything here is plain function declarations (no static import/export).
//
// Behaviour is driven by the call session:
//   setState("connecting" | "idle" | "listening" | "thinking" | "speaking" | "ended")
//   setUserSpeaking(bool)  — listening avatar nods while the user talks
//   setUserSmile(0..1)     — gently mirrors the user's smile
//   setAnalyser(node)      — reply-audio analyser; drives lip-sync

// Resolve app-static asset paths against the deployment mount prefix.
// Community Cloud mounts the app under "/~/+/" and bare "app/static" paths
// miss that prefix and hit an auth redirect. The components-v2 frame is a
// srcdoc iframe, so its document.baseURI is inherited from the app document
// itself — the most reliable carrier of the mount. Locally the base is "/"
// and the prefix is empty; self-hosted baseUrlPath deployments resolve
// correctly too. Real path-mounted frames ("/component/...") are handled
// first for completeness. The inherited baseURI also carries the app
// document's query string (Community Cloud appends "?c=..." context params),
// which must be stripped or it lands in the middle of the asset path and the
// request falls back to the app HTML instead of the static file.
function dlMountPrefix() {
  const path = (window.location && window.location.pathname) || "";
  const ci = path.indexOf("/component/");
  if (ci >= 0) return path.slice(0, ci);
  const base = (document.baseURI || "").replace(/^https?:\/\/[^/]+/, "");
  return base.split(/[?#]/)[0].replace(/\/+$/, "");
}

function avatarAssetUrl(base, name) {
  return `${dlMountPrefix()}/app/static/${name}`;
}

function loadAvatarVendor(base) {
  if (!window.__dlAvatarVendorP) {
    const url = avatarAssetUrl(base, "avatar-vendor.js");
    window.__dlAvatarVendorP = import(url);
    window.__dlAvatarVendorP.catch(() => {
      window.__dlAvatarVendorP = null;
    });
  }
  return window.__dlAvatarVendorP;
}

async function createAvatar(mount, base) {
  const { THREE, GLTFLoader, VRMLoaderPlugin, VRMUtils } = await loadAvatarVendor(base);

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    powerPreference: "low-power",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  renderer.domElement.className = "dlv-avatar-canvas";

  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0xbcd6e4, 1.0));
  const key = new THREE.DirectionalLight(0xffffff, 2.4);
  key.position.set(1.0, 1.6, 2.4);
  scene.add(key);
  const camera = new THREE.PerspectiveCamera(22, 1, 0.05, 20);

  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  const modelUrl = avatarAssetUrl(base, "avatar.vrm");
  const gltf = await loader.loadAsync(modelUrl);
  const vrm = gltf.userData.vrm;
  if (!vrm) throw new Error("not_a_vrm");
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  VRMUtils.rotateVRM0(vrm);
  scene.add(vrm.scene);
  mount.appendChild(renderer.domElement);

  const H = vrm.humanoid;
  const bone = (name) => H.getNormalizedBoneNode(name);
  const bHead = bone("head");
  const bNeck = bone("neck");
  const bChest = bone("chest") || bone("spine");
  const bSpine = bone("spine");
  const armL = bone("leftUpperArm");
  const armR = bone("rightUpperArm");
  const foreL = bone("leftLowerArm");
  const foreR = bone("rightLowerArm");
  const ARM_DOWN = 1.22;
  const exp = vrm.expressionManager;
  const setExp = (name, v) => {
    if (exp && exp.getExpression(name)) exp.setValue(name, v);
  };

  // Relaxed standing pose (the model ships in a T-pose).
  const lookTarget = new THREE.Object3D();
  scene.add(lookTarget);
  if (vrm.lookAt) vrm.lookAt.target = lookTarget;

  const headPos = new THREE.Vector3();
  vrm.scene.updateMatrixWorld(true);
  bHead.getWorldPosition(headPos);

  // ----- animation state -----
  let state = "idle";
  let userSpeaking = false;
  let userSmile = 0;
  let analyser = null;
  let tbuf = null;
  let fbuf = null;
  let disposed = false;
  let raf = 0;
  let last = performance.now();
  let t = 0;
  let nextBlink = 1.5;
  let blinkT = -1;
  let nextSaccade = 1;
  let nodPhase = 0;
  const S = {
    aa: 0, ih: 0, ou: 0, ee: 0, oh: 0,
    happy: 0.1, relaxed: 0.1, surprised: 0,
    gx: 0, gy: 0, tgx: 0, tgy: 0,
    yaw: 0, pitch: 0, roll: 0,
    lean: 0,
  };

  const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  const damp = (cur, target, rate, dt) => cur + (target - cur) * (1 - Math.exp(-rate * dt));

  function audioLevel() {
    if (!analyser) return null;
    if (!tbuf || tbuf.length !== analyser.fftSize) {
      tbuf = new Uint8Array(analyser.fftSize);
      fbuf = new Uint8Array(analyser.frequencyBinCount);
    }
    analyser.getByteTimeDomainData(tbuf);
    let sum = 0;
    for (let i = 0; i < tbuf.length; i++) {
      const v = (tbuf[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / tbuf.length);
    analyser.getByteFrequencyData(fbuf);
    let num = 0;
    let den = 0;
    for (let i = 1; i < fbuf.length; i++) {
      num += i * fbuf[i];
      den += fbuf[i];
    }
    const centroid = den > 0 ? num / den / fbuf.length : 0;
    return { level: clamp((rms - 0.012) * 6, 0, 1), centroid };
  }

  function frame(now) {
    if (disposed) return;
    raf = requestAnimationFrame(frame);
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    if (document.hidden || !mount.clientWidth || !mount.clientHeight) return;
    t += dt;

    // ----- targets by state -----
    let tMouth = 0;
    let wide = 0.5; // 0 = round (ou/oh) .. 1 = wide (ih/ee)
    let tHappy = 0.12;
    let tRelaxed = 0.12;
    let tSurprised = 0;
    let tYaw = 0.07 * Math.sin(t * 0.45);
    let tPitch = 0.02 * Math.sin(t * 0.7);
    let tRoll = 0.02 * Math.sin(t * 0.33);
    let tLean = 0;

    nextSaccade -= dt;
    if (nextSaccade <= 0) {
      nextSaccade = 1.1 + Math.random() * 2.2;
      S.tgx = (Math.random() - 0.5) * 0.5;
      S.tgy = (Math.random() - 0.5) * 0.3;
    }
    let tgx = S.tgx;
    let tgy = S.tgy;

    if (state === "connecting") {
      tHappy = 0.05;
      tgx = Math.sin(t * 1.1) * 0.8;
      tgy = 0.1;
      tYaw += 0.12 * Math.sin(t * 1.1);
    } else if (state === "listening") {
      tHappy = 0.1 + userSmile * 0.6;
      tRelaxed = 0.22;
      tgx *= 0.25;
      tgy *= 0.25;
      if (userSpeaking) {
        nodPhase += dt * 3.4;
        tPitch += 0.08 * Math.max(0, Math.sin(nodPhase));
        tRoll += 0.03 * Math.sin(t * 0.9);
        tLean = 0.03;
      }
    } else if (state === "thinking") {
      tHappy = 0.05;
      tRelaxed = 0.05;
      tSurprised = 0.14;
      tgx = 0.7;
      tgy = 0.75;
      tRoll += 0.08;
      tYaw += 0.1;
    } else if (state === "speaking") {
      const a = audioLevel();
      let lvl;
      let cen = 0.18;
      if (a) {
        lvl = a.level;
        cen = a.centroid;
      } else {
        lvl = 0.3 + 0.4 * Math.abs(Math.sin(t * 9) * Math.sin(t * 3.1));
      }
      tMouth = lvl;
      wide = clamp((cen - 0.05) / 0.25, 0, 1);
      tHappy = 0.22;
      tRelaxed = 0.1;
      tgx *= 0.2;
      tgy *= 0.2;
      tPitch += 0.03 + 0.05 * lvl * Math.sin(t * 7);
      tYaw += 0.05 * Math.sin(t * 2.2);
      tRoll += 0.025 * Math.sin(t * 1.7);
    } else if (state === "ended") {
      tHappy = 0.85;
      tRelaxed = 0;
      tgx = 0;
      tgy = 0;
    } else {
      tHappy = 0.3;
      tgx *= 0.3;
      tgy *= 0.3;
    }

    // ----- visemes: vowels share the amplitude, spectrum picks the shape -----
    const attack = tMouth > S.aa;
    const rate = attack ? 38 : 16;
    const aaT = tMouth * (0.55 + 0.35 * (1 - wide));
    const ihT = tMouth * wide * 0.55;
    const eeT = tMouth * wide * 0.35;
    const ouT = tMouth * (1 - wide) * 0.5;
    const ohT = tMouth * (1 - wide) * 0.4;
    S.aa = damp(S.aa, aaT, rate, dt);
    S.ih = damp(S.ih, ihT, rate, dt);
    S.ee = damp(S.ee, eeT, rate, dt);
    S.ou = damp(S.ou, ouT, rate, dt);
    S.oh = damp(S.oh, ohT, rate, dt);
    S.happy = damp(S.happy, tHappy, 6, dt);
    S.relaxed = damp(S.relaxed, tRelaxed, 5, dt);
    S.surprised = damp(S.surprised, tSurprised, 7, dt);
    S.gx = damp(S.gx, tgx, 14, dt);
    S.gy = damp(S.gy, tgy, 14, dt);
    S.yaw = damp(S.yaw, tYaw, 5, dt);
    S.pitch = damp(S.pitch, tPitch, 8, dt);
    S.roll = damp(S.roll, tRoll, 5, dt);
    S.lean = damp(S.lean, tLean, 4, dt);

    // ----- blink -----
    nextBlink -= dt;
    if (nextBlink <= 0 && blinkT < 0) {
      blinkT = 0;
      nextBlink = 2.2 + Math.random() * 3;
    }
    let blink = 0;
    if (blinkT >= 0) {
      blinkT += dt;
      const p = blinkT / 0.18;
      blink = p >= 1 ? 0 : Math.sin(Math.PI * p);
      if (p >= 1) blinkT = -1;
    }

    // ----- expressions -----
    setExp("aa", S.aa);
    setExp("ih", S.ih);
    setExp("ee", S.ee);
    setExp("ou", S.ou);
    setExp("oh", S.oh);
    setExp("blink", blink);
    // keep smiles from fighting the open mouth
    setExp("happy", S.happy * (1 - 0.6 * clamp(S.aa * 1.6, 0, 1)));
    setExp("relaxed", S.relaxed);
    setExp("Surprised", S.surprised);
    setExp("surprised", S.surprised);

    // ----- pose -----
    const breathe = Math.sin(t * 1.7);
    bHead.rotation.set(S.pitch * 0.6, S.yaw * 0.6, S.roll * 0.6);
    bNeck.rotation.set(S.pitch * 0.4, S.yaw * 0.4, S.roll * 0.4);
    if (bChest) bChest.rotation.set(0.012 * breathe + S.lean, S.yaw * 0.15, 0);
    if (bSpine) bSpine.rotation.set(0.006 * breathe, 0, 0);
    const sway = 0.02 * Math.sin(t * 0.8);
    if (armL) armL.rotation.set(0, 0, ARM_DOWN - sway);
    if (armR) armR.rotation.set(0, 0, -ARM_DOWN + sway);
    if (foreL) foreL.rotation.set(0, 0, 0.12);
    if (foreR) foreR.rotation.set(0, 0, -0.12);

    // gaze: aim at the camera, nudged by the saccade offsets
    lookTarget.position.set(
      camera.position.x + S.gx * 0.5,
      camera.position.y + S.gy * 0.3,
      camera.position.z,
    );

    vrm.update(dt);
    renderer.render(scene, camera);
  }

  function resize() {
    const w = mount.clientWidth;
    const h = mount.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    const aspect = w / h;
    camera.aspect = aspect;
    // head-and-shoulders framing; widen the view on narrow stages
    const visH = Math.max(0.54, 0.58 / aspect);
    const dist = visH / (2 * Math.tan((camera.fov * Math.PI) / 360));
    const cy = headPos.y - 0.035;
    camera.position.set(0, cy, dist);
    camera.lookAt(0, cy, 0);
    camera.updateProjectionMatrix();
  }

  const ro = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
  if (ro) ro.observe(mount);
  resize();
  raf = requestAnimationFrame(frame);

  return {
    setState(s) {
      if (s && s !== state) {
        state = s;
        if (s !== "listening") nodPhase = 0;
      }
    },
    setUserSpeaking(on) {
      userSpeaking = !!on;
    },
    setUserSmile(v) {
      userSmile = clamp(Number(v) || 0, 0, 1);
    },
    setAnalyser(node) {
      analyser = node || null;
      tbuf = null;
    },
    resize,
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      if (ro) ro.disconnect();
      VRMUtils.deepDispose(vrm.scene);
      renderer.dispose();
      if (renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }
    },
  };
}
