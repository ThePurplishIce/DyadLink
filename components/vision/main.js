// DyadLink — multimodal observation component (Streamlit v2 bidi component).
//
// Everything runs in the browser: camera + microphone are analysed on-device
// with MediaPipe Face Landmarker. No video frames and no raw audio ever leave
// the device — only aggregate numeric features are sent to Python via
// setStateValue().
//
// Frame features follow MEGA_PLAN §7 (expanded — clinician-readable groups):
//   Fluency     visual_syllable_rate, speech_rate_proxy, pause/voiced-segment
//               stats, silence decomposition, tempo CV, loudness SD, drift
//   Psychomotor jaw_range, head euler SDs, movement energy, stillness, nods,
//               mouth asymmetry, blink duration
//   Affect      expressivity_sd, smile/frown time ratios
//   Alertness   PERCLOS, blink rate, gaze direction & shift rate
// Cross-modal (§7.2):
//   articulating/frozen silence decomposition and AV synchrony on a common
//   30 Hz time base with lag search limited to ±300 ms.

const MP_VERSION = "0.10.14";
const LIB_CDNS = [
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`,
  `https://unpkg.com/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`,
];
const WASM_CDNS = [
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`,
  `https://unpkg.com/@mediapipe/tasks-vision@${MP_VERSION}/wasm`,
];
const DEFAULT_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const TARGET_HZ = 30;
const TICK_MS = 1000 / TARGET_HZ;
// Keep the 30 Hz audio/sample clock while throttling expensive face inference.
const FACE_INFERENCE_HZ = 15;
const FACE_INFERENCE_INTERVAL_MS = 1000 / FACE_INFERENCE_HZ;
const MAX_FACE_RESULT_AGE_MS = 125;
const MIN_FACE_POSE_RATIO = 0.65;
const MIN_LIGHTING_RATIO = 0.70;
const MAX_LAG_FRAMES = 9; // ±300 ms at 30 Hz
const MIN_PAUSE_S = 0.25;
const BLINK_HIGH = 0.5;
const BLINK_LOW = 0.35;
const BLINK_ARM = 0.3;
const BLINK_MIN_GAP_MS = 150;
const MIN_SPEECH_FRAMES = 20;

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const r3 = (v) => (v == null ? null : Math.round(v * 1000) / 1000);
const r4 = (v) => (v == null ? null : Math.round(v * 10000) / 10000);

function percentile(sorted, q) {
  if (!sorted.length) return null;
  const i = (sorted.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

function median(values) {
  if (!values.length) return null;
  const s = [...values].sort((a, b) => a - b);
  return percentile(s, 0.5);
}

function stddev(values) {
  if (values.length < 2) return 0;
  const m = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((a, b) => a + (b - m) * (b - m), 0) / (values.length - 1));
}

// Linear interpolation of `values` (may contain null) onto `grid` times.
// Gaps longer than maxGap are left null.
function resample(times, values, grid, maxGap) {
  const out = new Array(grid.length).fill(null);
  let j = 0;
  for (let i = 0; i < grid.length; i++) {
    const gt = grid[i];
    while (j < times.length - 1 && times[j + 1] < gt) j++;
    const candidates = [];
    for (let k = Math.max(0, j - 1); k <= Math.min(times.length - 1, j + 1); k++) {
      candidates.push(k);
    }
    let best = -1;
    let bestDt = Infinity;
    for (const k of candidates) {
      const dt = Math.abs(times[k] - gt);
      if (dt < bestDt) {
        bestDt = dt;
        best = k;
      }
    }
    if (best >= 0 && values[best] != null && isFinite(values[best]) && bestDt <= maxGap) {
      out[i] = values[best];
    }
  }
  return out;
}

function movingAverage(x, w) {
  const out = new Array(x.length).fill(null);
  const half = Math.floor(w / 2);
  for (let i = 0; i < x.length; i++) {
    if (x[i] == null) continue;
    let sum = 0;
    let n = 0;
    for (let k = Math.max(0, i - half); k <= Math.min(x.length - 1, i + half); k++) {
      if (x[k] != null) {
        sum += x[k];
        n++;
      }
    }
    if (n) out[i] = sum / n;
  }
  return out;
}

// RBJ biquad bandpass, constant 0 dB peak gain, applied forward-only.
function bandpass(x, fs, f1, f2) {
  const f0 = Math.sqrt(f1 * f2);
  const q = f0 / (f2 - f1);
  const w0 = (2 * Math.PI * f0) / fs;
  const alpha = Math.sin(w0) / (2 * q);
  const a0 = 1 + alpha;
  const b0 = alpha / a0;
  const b1 = 0;
  const b2 = -alpha / a0;
  const a1 = (-2 * Math.cos(w0)) / a0;
  const a2 = (1 - alpha) / a0;
  const out = new Array(x.length).fill(0);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const xi = x[i] == null ? 0 : x[i];
    const yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    out[i] = yi;
    x2 = x1;
    x1 = xi;
    y2 = y1;
    y1 = yi;
  }
  return out;
}

function detectPeaks(x, minDist) {
  const peaks = [];
  const valid = x.map((v, i) => (v == null ? null : i)).filter((i) => i != null);
  if (valid.length < 3) return peaks;
  const vals = valid.map((i) => x[i]);
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const sd = stddev(vals);
  const thr = mean + 0.25 * sd;
  let last = -minDist - 1;
  for (let n = 1; n < valid.length - 1; n++) {
    const i = valid[n];
    if (x[i] == null || x[i] <= thr) continue;
    if (x[i] >= x[valid[n - 1]] && x[i] > x[valid[n + 1]] && i - last >= minDist) {
      peaks.push(i);
      last = i;
    }
  }
  return peaks;
}

function categoryScore(categories, name) {
  for (const c of categories) {
    if (c && c.categoryName === name && typeof c.score === "number") {
      return c.score;
    }
  }
  return null;
}

function eulerFromMatrix(data) {
  // MediaPipe facialTransformationMatrixes are 4x4 column-major:
  // R[row][col] = data[col * 4 + row].
  if (!data || data.length < 16) return null;
  const r20 = data[0 * 4 + 2];
  const r10 = data[0 * 4 + 1];
  const r00 = data[0 * 4 + 0];
  const r21 = data[1 * 4 + 2];
  const r22 = data[2 * 4 + 2];
  const pitch = Math.asin(clamp(-r20, -1, 1));
  const yaw = Math.atan2(r10, r00);
  const roll = Math.atan2(r21, r22);
  const d = 180 / Math.PI;
  return { pitch: pitch * d, yaw: yaw * d, roll: roll * d };
}

function pearson(a, b) {
  const n = Math.min(a.length, b.length);
  if (n < 8) return null;
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= n;
  mb /= n;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  if (da <= 0 || db <= 0) return null;
  return num / Math.sqrt(da * db);
}


// ---------------------------------------------------------------------------
// On-device vocal biomarker extraction — a faithful JavaScript port of
// modules/audio_features.py. The point is architectural, not cosmetic:
// pause behaviour and pitch variability can be computed where the audio
// is captured, so the numbers can travel without the recording.
// Runs on the exact same 16 kHz PCM16 data the server-side analyzer
// would receive, so either path yields equivalent features.
// ---------------------------------------------------------------------------
function _vocalPercentile(sortedArr, p) {
  if (!sortedArr.length) return 0;
  const pos = (sortedArr.length - 1) * (p / 100);
  const lo = Math.floor(pos);
  const hi = Math.min(sortedArr.length - 1, lo + 1);
  return sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (pos - lo);
}

function analyzeVocalPcm16(pcm16, sampleRate) {
  const FRAME_HOP = 0.010, FRAME_WIN = 0.025, MIN_PAUSE_S = 0.25;
  const F0_WIN = 0.060, F0_MIN_HZ = 75.0, F0_MAX_HZ = 400.0, F0_PEAK_MIN = 0.55;
  const MAX_SECONDS = 45.0, MAX_PITCH_FRAMES = 1500;
  if (!pcm16 || !pcm16.length || sampleRate <= 0) return null;
  const cap = Math.min(pcm16.length, Math.floor(MAX_SECONDS * sampleRate));
  if (cap < sampleRate / 2) return null;
  const x = new Float32Array(cap);
  let clipped = 0;
  for (let i = 0; i < cap; i++) {
    x[i] = pcm16[i] / 32768.0;
    if (Math.abs(x[i]) >= 0.999) clipped += 1;
  }

  // frame RMS
  const win = Math.max(Math.floor(FRAME_WIN * sampleRate), 1);
  const hop = Math.max(Math.floor(FRAME_HOP * sampleRate), 1);
  const rms = [];
  for (let start = 0; start + win <= cap; start += hop) {
    let sum = 0;
    for (let i = start; i < start + win; i++) sum += x[i] * x[i];
    rms.push(Math.sqrt(sum / win));
  }
  if (!rms.length) return null;
  const sorted = rms.slice().sort((a, b) => a - b);
  const noise = _vocalPercentile(sorted, 20);
  const peak = _vocalPercentile(sorted, 90);
  const floor = Math.max(Math.min(noise * 2.5, peak * 0.3), 0.008);
  let voicedCount = 0;
  for (const v of rms) if (v > floor) voicedCount++;
  const voicedRatio = voicedCount / rms.length;
  if (voicedRatio < 0.05) return null;

  // pauses: runs of silent frames >= MIN_PAUSE_S
  let pauses = 0, run = 0;
  const pauseLengths = [];
  for (const v of rms) {
    if (v <= floor) {
      run++;
    } else {
      if (run * FRAME_HOP >= MIN_PAUSE_S) {
        pauses++;
        pauseLengths.push(run * FRAME_HOP);
      }
      run = 0;
    }
  }
  if (run * FRAME_HOP >= MIN_PAUSE_S) {
    pauses++;
    pauseLengths.push(run * FRAME_HOP);
  }

  // f0 track: normalized autocorrelation of Hanning-windowed 60 ms frames
  const f0win = Math.floor(F0_WIN * sampleRate);
  const f0hop = Math.floor(FRAME_HOP * 4 * sampleRate);
  const lagLo = Math.max(Math.floor(sampleRate / F0_MAX_HZ), 1);
  const lagHi = Math.floor(sampleRate / F0_MIN_HZ);
  const hann = new Float32Array(f0win);
  for (let i = 0; i < f0win; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (f0win - 1)));
  }
  const f0s = [];
  const step = Math.max(1, Math.floor((cap - f0win) / (f0hop * MAX_PITCH_FRAMES)));
  const seg = new Float32Array(f0win);
  for (let start = 0; start + f0win < cap; start += f0hop * step) {
    let mean = 0;
    for (let i = 0; i < f0win; i++) mean += x[start + i];
    mean /= f0win;
    let energy = 0;
    for (let i = 0; i < f0win; i++) {
      seg[i] = (x[start + i] - mean) * hann[i];
      energy += seg[i] * seg[i];
    }
    if (energy / f0win < floor * floor) continue;
    // biased autocorrelation, normalized by lag-0 (matches numpy FFT version)
    let ac0 = 0;
    for (let i = 0; i < f0win; i++) ac0 += seg[i] * seg[i];
    if (ac0 <= 0) continue;
    let bestLag = -1, bestVal = 0;
    for (let lag = lagLo; lag <= lagHi; lag++) {
      let sum = 0;
      for (let i = 0; i + lag < f0win; i++) sum += seg[i] * seg[i + lag];
      const v = sum / ac0;
      if (v > bestVal) {
        bestVal = v;
        bestLag = lag;
      }
    }
    if (bestLag > 0 && bestVal >= F0_PEAK_MIN) f0s.push(sampleRate / bestLag);
  }

  let f0SdSt = 0;
  if (f0s.length >= 8) {
    const sortedF = f0s.slice().sort((a, b) => a - b);
    const median = _vocalPercentile(sortedF, 50);
    if (median > 0) {
      const st = f0s.map((f) => 12 * Math.log2(f / median));
      const m = st.reduce((a, b) => a + b, 0) / st.length;
      const variance = st.reduce((a, b) => a + (b - m) * (b - m), 0) / st.length;
      f0SdSt = Math.sqrt(variance);
    }
  }

  const duration = cap / sampleRate;
  const meanPause = pauseLengths.length
    ? pauseLengths.reduce((a, b) => a + b, 0) / pauseLengths.length
    : 0;
  return {
    duration_s: Math.round(duration * 100) / 100,
    voiced_ratio: Math.round(voicedRatio * 1000) / 1000,
    silence_ratio: Math.round((1 - voicedRatio) * 1000) / 1000,
    pause_count: pauses,
    pause_per_min: Math.round((pauses / (duration / 60)) * 10) / 10,
    mean_pause_s: Math.round(meanPause * 100) / 100,
    f0_sd_st: Math.round(f0SdSt * 100) / 100,
    clipping_ratio: Math.round((clipped / cap) * 100000) / 100000,
  };
}

// PCM -> 16 kHz Int16 -> WAV helpers for voice-turn upload.
function resampleTo16k(float32, srcRate) {
  if (!float32.length) return new Int16Array(0);
  if (srcRate === 16000) {
    const out = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i++) {
      out[i] = clamp(Math.round(float32[i] * 32767), -32768, 32767);
    }
    return out;
  }
  const ratio = srcRate / 16000;
  const outLen = Math.max(1, Math.floor(float32.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(float32.length - 1, Math.floor(pos));
    const i1 = Math.min(float32.length - 1, i0 + 1);
    const v = float32[i0] + (float32[i1] - float32[i0]) * (pos - i0);
    out[i] = clamp(Math.round(v * 32767), -32768, 32767);
  }
  return out;
}

function encodeWavPcm16(pcm, sampleRate) {
  const dataLen = pcm.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const v = new DataView(buf);
  const wstr = (off, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  wstr(0, "RIFF");
  v.setUint32(4, 36 + dataLen, true);
  wstr(8, "WAVE");
  wstr(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); // PCM
  v.setUint16(22, 1, true); // mono
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  wstr(36, "data");
  v.setUint32(40, dataLen, true);
  for (let i = 0; i < pcm.length; i++) {
    v.setInt16(44 + i * 2, pcm[i], true);
  }
  return new Uint8Array(buf);
}

function bytesToBase64(bytes) {
  let s = "";
  const CH = 0x8000;
  for (let i = 0; i < bytes.length; i += CH) {
    s += String.fromCharCode.apply(null, bytes.subarray(i, i + CH));
  }
  return btoa(s);
}

// One live capture session per mounted `.dlv` root. Streamlit re-invokes the
// component function whenever `data` changes; keeping session state on the
// DOM node prevents camera/listener resets and duplicate handlers.
function createSession(root, parentElement, cfg, setStateValue, setTriggerValue) {
  let L = cfg.strings || {};
  const modelUrl = cfg.modelUrl || visionAssetUrl("face_landmarker.task");
  const callMode = cfg.mode === "call";
  const videoOn = cfg.video !== false; // false = voice-only call
  let personalChangeEnabled = cfg.personalChangeEnabled === true;
  // Turn-end silence cutoff: word-finding pauses in elderly speech easily
  // cross 1s, and cutting there loses exactly the content this app exists
  // to observe. Slow-speech mode (settings) extends it further.
  const vadCutoffMs = cfg.slowSpeech ? 2400 : 1500;
  // Server-side transcription requires the user's explicit cloud-ASR
  // consent. Without it the clips must never leave the device — the turn
  // is dropped with an explanation instead of uploaded.
  const cloudAsrOk = cfg.cloudAsrConsent !== false;
  const qualityCanvas = document.createElement("canvas");
  qualityCanvas.width = 32;
  qualityCanvas.height = 24;
  const qualityCtx = qualityCanvas.getContext("2d", { willReadFrequently: true });
  let brightnessCache = null;
  let brightnessSampleAt = 0;

  const els = {};
  for (const sel of [
    ".dlv-video",
    ".dlv-status",
    ".dlv-face",
    ".dlv-caption",
    ".dlv-wave",
    ".dlv-progress-fill",
    ".dlv-start",
    ".dlv-stop",
    ".dlv-duration",
    ".dlv-note",
    ".dlv-unmute",
    ".dlv-error",
    ".dlv-done",
    ".dlv-voicepath",
    ".dlv-avatar",
    ".dlv-avatar-fallback",
    ".dlv-avatar-tile",
    ".dlv-self-tile",
    ".dlv-timer",
    ".dlv-peer-name",
    ".dlv-mic",
    ".dlv-cam",
    ".dlv-spk",
    ".dlv-mic-lbl",
    ".dlv-cam-lbl",
    ".dlv-spk-lbl",
    ".dlv-end-lbl",
    ".dlv-cam-off",
    ".dlv-mutebadge",
    ".dlv-mesh",
    ".dlv-fps",
    ".dlv-lat",
    ".dlv-vstate",
    ".dlv-pause",
    ".dlv-drawer-toggle",
  ]) {
    els[sel] = root.querySelector(sel);
  }
  if (!els[".dlv-start"]) return { cleanup: () => {}, update: () => {} };
  root.classList.toggle("call", callMode);
  root.classList.toggle("voice", !videoOn);

  // Localize baked-in English labels once per mount. Static chrome text is
  // data-lbl keyed in the HTML; voice-state labels are applied in renderHud.
  const lbl = (key, fallback) => L[key] || fallback;
  // Hoisted above the label-setup block: updateLiveChip() runs there,
  // and a `let` in its temporal dead zone throws before initialization.
  let running = false;
  const statics = [
    [".dlv-companion .dlv-panel-h span", lbl("vlbl_companion", "COMPANION")],
    [".dlv-analysis .dlv-panel-h span", lbl("vlbl_analysis", "YOUR LIVE ANALYSIS")],
    [".dlv-noface", lbl("vlbl_searching", "SEARCHING FACE…")],
    [".dlv-voice-h span", lbl("vlbl_voice", "VOICE")],
    [".dlv-drawer-toggle", lbl("vlbl_drawer", "ANALYSIS")],
  ];
  for (const [sel, text] of statics) {
    const el = root.querySelector(sel);
    if (el && text) el.textContent = text;
  }
  updateLiveChip();
  const meterLabels = {
    jaw: "vlbl_jaw", blink: "vlbl_blink", smile: "vlbl_smile", brow: "vlbl_brow",
    pitch: "vlbl_pitch", yaw: "vlbl_yaw", roll: "vlbl_roll", gaze: "vlbl_gaze",
  };
  for (const [k, sk] of Object.entries(meterLabels)) {
    const m = root.querySelector(`.dlv-m[data-k="${k}"] span`);
    if (m && L[sk]) m.textContent = L[sk];
  }
  const selfTileEl = els[".dlv-self-tile"];
  if (selfTileEl) selfTileEl.dataset.standby = lbl("vlbl_standby", "STANDBY");
  const vstateInit = els[".dlv-vstate"];
  if (vstateInit && vstateInit.textContent === "IDLE") {
    vstateInit.textContent = lbl("vlbl_idle", "IDLE");
  }

  const video = els[".dlv-video"];
  const statusEl = els[".dlv-status"];
  const faceEl = els[".dlv-face"];
  const captionEl = els[".dlv-caption"];
  const waveCanvas = els[".dlv-wave"];
  const fillEl = els[".dlv-progress-fill"];
  const startBtn = els[".dlv-start"];
  const stopBtn = els[".dlv-stop"];
  const durationSel = els[".dlv-duration"];
  const noteEl = els[".dlv-note"];
  const unmuteBtn = els[".dlv-unmute"];
  const errorEl = els[".dlv-error"];
  const doneEl = els[".dlv-done"];
  const waveCtx = waveCanvas ? waveCanvas.getContext("2d") : null;
  const WAVE_LEN = 240; // ~8 s at 30 Hz
  let waveData = new Array(WAVE_LEN).fill(0);

  const avatarEl = els[".dlv-avatar"];
  const avatarFallback = els[".dlv-avatar-fallback"];
  const avatarTile = els[".dlv-avatar-tile"];
  const selfTile = els[".dlv-self-tile"];
  const timerEl = els[".dlv-timer"];
  const micBtn = els[".dlv-mic"];
  const camBtn = els[".dlv-cam"];
  const spkBtn = els[".dlv-spk"];
  const camOffEl = els[".dlv-cam-off"];
  const muteBadge = els[".dlv-mutebadge"];
  if (!videoOn) {
    if (selfTile) selfTile.hidden = true;
    if (camBtn && camBtn.parentElement) camBtn.parentElement.hidden = true;
  } else if (
    selfTile &&
    avatarTile &&
    window.matchMedia("(max-width: 760px)").matches
  ) {
    // Phones stack the panels vertically and collapse the analysis panel
    // into a bottom drawer — the self-view would sit below the fold, so
    // the user could never check whether their face is in frame. Float it
    // as a small overlay on the companion tile instead.
    avatarTile.appendChild(selfTile);
    selfTile.classList.add("dlv-self-overlay");
  }
  let micOn = true;
  let camOn = videoOn;
  let spkOn = true;
  let avatar = null;
  let disposedSession = false;

  const text = (el, key, fallback) => {
    if (el) el.textContent = L[key] || fallback || "";
  };
  const label = (btn, str) => {
    if (!btn) return;
    btn.setAttribute("aria-label", str);
    btn.title = str;
  };
  if (callMode && durationSel) durationSel.hidden = true;
  if (errorEl) errorEl.hidden = true;

  let landmarker = null;
  let lib = null;
  let stream = null;
  let audioCtx = null;
  let analyser = null;
  let audioBuf = null;
  let timer = null;
  let autoTimer = null;
  let samples = [];
  let startTs = 0;

  // Call-mode voice-turn state: a 16 kHz PCM tap feeds a lightweight energy
  // VAD; completed utterances are encoded to WAV and uploaded for ASR.
  let pcmTap = null;
  let pcmMute = null;
  let pcmChunks = [];
  let pcmTotal = 0;
  let pcmTapOk = false;
  let replyAudio = null;
  let replyIncomplete = false;
  let lastPingTs = 0;
  let segQueue = [];
  let segPlaying = false;
  let loadedSegCount = 0;
  let spokenFallbackId = null;
  let lastReplyId = null;
  let pendingReply = null;
  let spkGain = null;
  let replyAnalyser = null;
  const vad = {
    noise: 0.012,
    inSpeech: false,
    speechTicks: 0,
    silenceTicks: 0,
    bargeTicks: 0,
    speechStartSample: 0,
    speechStartTs: 0,
    awaitingReply: false,
    awaitingSince: 0,
    rmsRing: [],
    floorT: 0,
    voicedTicks: 0,
    unvoicedTicks: 0,
    startCandidateTicks: 0,
    startCandidateVoiced: 0,
    startCandidateVoicedRun: 0,
    startCandidateSample: 0,
    startCandidateTs: 0,
    startCandidateLastTs: 0,
  };

  function setStatus(msg) {
    if (statusEl && statusEl.textContent !== (msg || "")) {
      statusEl.textContent = msg || "";
    }
  }

  function showError(msg) {
    if (errorEl) {
      errorEl.textContent = msg || "";
      errorEl.hidden = !msg;
    }
  }

  function setProgress(frac) {
    if (fillEl) fillEl.style.width = `${Math.round(clamp(frac, 0, 1) * 100)}%`;
  }

  function sampleVideoBrightness() {
    if (!videoOn || !qualityCtx || !video || video.readyState < 2) {
      brightnessCache = null;
      brightnessSampleAt = 0;
      return null;
    }
    const now = performance.now();
    if (now - brightnessSampleAt < 1000) return brightnessCache;
    brightnessSampleAt = now;
    try {
      qualityCtx.drawImage(video, 0, 0, qualityCanvas.width, qualityCanvas.height);
      const pixels = qualityCtx.getImageData(
        0,
        0,
        qualityCanvas.width,
        qualityCanvas.height,
      ).data;
      let luma = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        luma += 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2];
      }
      brightnessCache = luma / (pixels.length / 4);
      return brightnessCache;
    } catch (err) {
      brightnessCache = null;
      return null;
    }
  }


  // ---- live analysis HUD: tracking canvas, feature meters, voice state ----
  const meshCanvas = els[".dlv-mesh"];
  const meshCtx = meshCanvas ? meshCanvas.getContext("2d") : null;
  const fpsEl = els[".dlv-fps"];
  const latEl = els[".dlv-lat"];
  const vstateEl = els[".dlv-vstate"];
  const pauseEl = els[".dlv-pause"];
  const exprEl = root.querySelector(".dlv-expr");
  const meters = {};
  root.querySelectorAll(".dlv-m").forEach((m) => {
    meters[m.dataset.k] = {
      fill: m.querySelector("i"),
      val: m.querySelector("b"),
      centered: m.hasAttribute("data-c"),
    };
  });
  let faceBox = null;
  let fpsCount = 0;
  let fpsStamp = performance.now();
  let faceInferenceCount = 0;
  let faceInferenceMsSum = 0;
  let lastFaceInferenceAt = 0;
  let lastFaceResult = null;
  let replyLatencySamples = [];
  let hudStamp = 0;
  let lastVoiceT = 0;

  function setMeter(key, v, text) {
    const m = meters[key];
    if (!m || !m.fill) return;
    if (m.centered) {
      const f = clamp(v, -1, 1);
      const pct = Math.abs(f) * 50;
      m.fill.style.width = `${pct}%`;
      m.fill.style.left = f >= 0 ? "50%" : `${50 - pct}%`;
    } else {
      m.fill.style.width = `${clamp(v, 0, 1) * 100}%`;
    }
    if (m.val) m.val.textContent = text;
  }

  function strokeConns(ctx, lms, conns, X, Y, style, width) {
    if (!conns) return;
    ctx.strokeStyle = style;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (const c of conns) {
      const a = lms[c.start];
      const b = lms[c.end];
      if (!a || !b) continue;
      ctx.moveTo(X(a), Y(a));
      ctx.lineTo(X(b), Y(b));
    }
    ctx.stroke();
  }

  function renderMesh(lms, t, angles) {
    if (!meshCanvas || !meshCtx) return;
    const cw = meshCanvas.clientWidth;
    const ch = meshCanvas.clientHeight;
    if (!cw || !ch) return;
    const dpr = window.devicePixelRatio || 1;
    if (meshCanvas.width !== Math.round(cw * dpr)) {
      meshCanvas.width = Math.round(cw * dpr);
      meshCanvas.height = Math.round(ch * dpr);
    }
    const ctx = meshCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    if (!lms || !lms.length) {
      faceBox = null;
      return;
    }
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.max(cw / vw, ch / vh);
    const dw = vw * scale;
    const dh = vh * scale;
    const ox = (cw - dw) / 2;
    const oy = (ch - dh) / 2;
    const X = (p) => cw - (ox + p.x * dw); // camera preview is mirrored
    const Y = (p) => oy + p.y * dh;
    const FL = lib && lib.FaceLandmarker ? lib.FaceLandmarker : null;

    if (FL) {
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_TESSELATION, X, Y, "rgba(39,225,255,0.20)", 0.6);
      const hi = "rgba(42,245,192,0.95)";
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_FACE_OVAL, X, Y, "rgba(39,225,255,0.85)", 1.4);
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_LIPS, X, Y, hi, 1.3);
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_LEFT_EYE, X, Y, hi, 1.3);
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_RIGHT_EYE, X, Y, hi, 1.3);
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_LEFT_EYEBROW, X, Y, "rgba(143,123,255,0.95)", 1.3);
      strokeConns(ctx, lms, FL.FACE_LANDMARKS_RIGHT_EYEBROW, X, Y, "rgba(143,123,255,0.95)", 1.3);
    }

    ctx.fillStyle = "rgba(143,243,255,0.75)";
    for (let i = 0; i < lms.length; i += 3) {
      const p = lms[i];
      ctx.fillRect(X(p) - 0.7, Y(p) - 0.7, 1.4, 1.4);
    }

    let minX = 1e9;
    let minY = 1e9;
    let maxX = -1e9;
    let maxY = -1e9;
    for (let i = 0; i < lms.length; i += 2) {
      const x = X(lms[i]);
      const y = Y(lms[i]);
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const padX = (maxX - minX) * 0.12;
    const padY = (maxY - minY) * 0.14;
    const target = { x0: minX - padX, y0: minY - padY * 1.4, x1: maxX + padX, y1: maxY + padY };
    if (!faceBox) {
      faceBox = target;
    } else {
      for (const key of ["x0", "y0", "x1", "y1"]) {
        faceBox[key] += (target[key] - faceBox[key]) * 0.35;
      }
    }
    const { x0, y0, x1, y1 } = faceBox;
    const L2 = Math.min(26, (x1 - x0) * 0.2);
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "#27e1ff";
    ctx.shadowColor = "rgba(39,225,255,0.9)";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(x0, y0 + L2);
    ctx.lineTo(x0, y0);
    ctx.lineTo(x0 + L2, y0);
    ctx.moveTo(x1 - L2, y0);
    ctx.lineTo(x1, y0);
    ctx.lineTo(x1, y0 + L2);
    ctx.moveTo(x0, y1 - L2);
    ctx.lineTo(x0, y1);
    ctx.lineTo(x0 + L2, y1);
    ctx.moveTo(x1 - L2, y1);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1, y1 - L2);
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.font = "600 10px ui-monospace, Consolas, monospace";
    ctx.fillStyle = "#27e1ff";
    ctx.fillText("FACE 01 · TRACKING", x0, Math.max(11, y0 - 6));

    const pulse = 0.5 + 0.5 * Math.sin(t / 260);
    const keyPts = [
      [468, "EYE", -1],
      [473, "EYE", 1],
      [1, "NOSE", 1],
      [61, "", 0],
      [291, "", 0],
      [152, "CHIN", 1],
    ];
    for (const [idx, tag, side] of keyPts) {
      const p = lms[idx];
      if (!p) continue;
      const px = X(p);
      const py = Y(p);
      ctx.beginPath();
      ctx.arc(px, py, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = "#2af5c0";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, py, 5 + pulse * 4, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(42,245,192,${0.65 - pulse * 0.4})`;
      ctx.lineWidth = 1;
      ctx.stroke();
      if (tag) {
        ctx.fillStyle = "rgba(230,240,255,0.9)";
        ctx.font = "600 9px ui-monospace, Consolas, monospace";
        ctx.fillText(tag, side >= 0 ? px + 10 : px - 10 - ctx.measureText(tag).width, py + 3);
      }
    }

    const nose = lms[1];
    if (nose && angles && angles.yaw != null) {
      const nx = X(nose);
      const ny = Y(nose);
      const len = (x1 - x0) * 0.5;
      const vx = nx - clamp(angles.yaw / 40, -1, 1) * len * 0.55;
      const vy = ny - clamp(angles.pitch / 40, -1, 1) * len * 0.55;
      ctx.strokeStyle = "#ffb84d";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(nx, ny);
      ctx.lineTo(vx, vy);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(vx, vy, 3, 0, Math.PI * 2);
      ctx.fillStyle = "#ffb84d";
      ctx.fill();
    }
  }

  function updateHud(t, v) {
    fpsCount += 1;
    if (t - fpsStamp >= 1000) {
      const elapsed = Math.max(t - fpsStamp, 1);
      const tickHz = Math.round((fpsCount * 1000) / elapsed);
      if (fpsEl) {
        const faceHz = Math.round((faceInferenceCount * 1000) / elapsed);
        const meanInferMs = faceInferenceCount
          ? `${Math.round(faceInferenceMsSum / faceInferenceCount)}ms`
          : "--";
        const faceLabel = faceInferenceCount ? `${faceHz}Hz · ${meanInferMs}` : "--";
        fpsEl.textContent = videoOn
          ? `${tickHz}fps / ${faceLabel}`
          : `${tickHz}fps`;
        fpsEl.title = videoOn
          ? "UI tick rate / face inference rate / mean inference time"
          : "UI tick rate";
      }
      fpsCount = 0;
      faceInferenceCount = 0;
      faceInferenceMsSum = 0;
      fpsStamp = t;
    }
    if (v.rms != null && v.rms > 0.02) lastVoiceT = t;
    if (t - hudStamp < 90) return;
    hudStamp = t;
    const f2 = (x) => (x == null ? "--" : x.toFixed(2));
    const deg = (x) => (x == null ? "--" : `${x >= 0 ? "+" : ""}${x.toFixed(0)}°`);
    setMeter("jaw", v.jaw || 0, f2(v.jaw));
    setMeter("blink", v.blink || 0, f2(v.blink));
    const smile = v.smileL != null && v.smileR != null ? (v.smileL + v.smileR) / 2 : null;
    setMeter("smile", smile || 0, f2(smile));
    setMeter("brow", v.brow || 0, f2(v.brow));
    setMeter("pitch", (v.pitch || 0) / 35, deg(v.pitch));
    setMeter("yaw", (v.yaw || 0) / 35, deg(v.yaw));
    setMeter("roll", (v.roll || 0) / 35, deg(v.roll));
    const gx = (v.gazeR || 0) - (v.gazeL || 0);
    const gazeText =
      v.gazeR == null && v.gazeL == null ? "--" : `${gx >= 0 ? "R " : "L "}${Math.abs(gx).toFixed(2)}`;
    setMeter("gaze", gx, gazeText);
    if (exprEl) {
      const parts = [];
      if (smile != null && smile >= 0.5) parts.push(lbl("vlbl_expr_smile", "smiling"));
      if (v.blink != null && v.blink >= 0.6) parts.push(lbl("vlbl_expr_blink", "eyes closing"));
      if (v.topUnits && v.topUnits.length) parts.push(v.topUnits.join(" · "));
      const text = parts.length
        ? parts.join(" · ")
        : lbl("vlbl_expr_none", "neutral / no strong action unit");
      if (exprEl.textContent !== text) exprEl.textContent = text;
      exprEl.classList.add("on");
    }
    if (vstateEl) {
      let cls = "dlv-vstate";
      let label = lbl("vlbl_listening", "LISTENING");
      if (!micOn) {
        cls += " mute";
        label = lbl("vlbl_muted", "MUTED");
      } else if (vad.inSpeech) {
        cls += " speak";
        label = lbl("vlbl_you_speaking", "YOU · SPEAKING");
      } else if (root.classList.contains("speaking")) {
        cls += " ai";
        label = lbl("vlbl_companion", "COMPANION");
      }
      vstateEl.className = cls;
      if (vstateEl.textContent !== label) vstateEl.textContent = label;
    }
    if (pauseEl) {
      const quiet = micOn && !vad.inSpeech && lastVoiceT > 0 ? (t - lastVoiceT) / 1000 : 0;
      pauseEl.textContent = quiet >= 0.6 ? `${lbl("vlbl_pause", "PAUSE")} ${quiet.toFixed(1)}s` : "";
    }
  }

  function resetHud() {
    faceBox = null;
    if (meshCanvas && meshCtx) {
      meshCtx.setTransform(1, 0, 0, 1, 0, 0);
      meshCtx.clearRect(0, 0, meshCanvas.width, meshCanvas.height);
    }
    for (const key of Object.keys(meters)) setMeter(key, 0, "--");
    if (exprEl) {
      exprEl.textContent = "";
      exprEl.classList.remove("on");
    }
    if (fpsEl) fpsEl.textContent = "-- FPS";
    if (latEl) {
      latEl.textContent = "";
      latEl.classList.remove("ok", "slow");
      latEl.title = "";
    }
    fpsCount = 0;
    faceInferenceCount = 0;
    faceInferenceMsSum = 0;
    fpsStamp = performance.now();
    lastFaceInferenceAt = 0;
    lastFaceResult = null;
    replyLatencySamples = [];
    lastVoiceT = 0;
    if (vstateEl) {
      vstateEl.className = "dlv-vstate";
      vstateEl.textContent = lbl("vlbl_idle", "IDLE");
    }
    if (pauseEl) pauseEl.textContent = "";
    if (faceEl) faceEl.classList.remove("on");
    if (selfTile) selfTile.classList.remove("has-face");
    waveData = new Array(WAVE_LEN).fill(0);
    drawWave();
    if (micBtn) micBtn.style.setProperty("--lvl", "0");
  }

  function setFace(found) {
    if (faceEl) faceEl.classList.toggle("on", !!found);
    if (selfTile) selfTile.classList.toggle("has-face", !!found);
  }

  function setCaption(msg) {
    if (captionEl) captionEl.textContent = msg || "";
  }

  function drawWave() {
    if (!waveCanvas || !waveCtx) return;
    const dpr = window.devicePixelRatio || 1;
    const w = waveCanvas.clientWidth;
    const h = waveCanvas.clientHeight;
    if (!w || !h) return;
    if (waveCanvas.width !== Math.round(w * dpr)) {
      waveCanvas.width = Math.round(w * dpr);
      waveCanvas.height = Math.round(h * dpr);
    }
    const ctx = waveCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const n = waveData.length;
    const barW = w / n;
    const mid = h / 2;
    const rounded = typeof ctx.roundRect === "function";
    for (let i = 0; i < n; i++) {
      const v = waveData[i];
      const bh = Math.max(1.5, v * h * 0.92);
      const x = i * barW + barW * 0.18;
      const bw = barW * 0.64;
      const alpha = 0.35 + v * 0.65;
      ctx.fillStyle = `rgba(63, 138, 36, ${alpha})`;
      ctx.beginPath();
      if (rounded) {
        ctx.roundRect(x, mid - bh / 2, bw, bh, barW * 0.3);
      } else {
        ctx.rect(x, mid - bh / 2, bw, bh);
      }
      ctx.fill();
    }
  }

  function pushWave(rms) {
    const v = rms == null ? 0 : clamp(rms * 6, 0, 1);
    waveData.push(v);
    if (waveData.length > WAVE_LEN) waveData.shift();
    drawWave();
  }

  function fmtClock(ms) {
    const s = Math.max(0, Math.floor(ms / 1000));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  // Skype-style control bar: icon state, labels and tooltips follow the
  // mic / camera / speaker toggles and whether a call is live.
  function renderControls() {
    const on = running;
    const mic = micOn ? L.call_mic_on || "Mic" : L.call_mic_off || "Muted";
    const cam = camOn ? L.call_cam_on || "Camera" : L.call_cam_off || "Camera off";
    const spk = spkOn ? L.call_spk_on || "Speaker" : L.call_spk_off || "Speaker off";
    if (micBtn) {
      micBtn.disabled = !on;
      micBtn.classList.toggle("off", !micOn);
      label(micBtn, mic);
    }
    if (camBtn) {
      camBtn.disabled = !on;
      camBtn.classList.toggle("off", !camOn);
      label(camBtn, cam);
    }
    if (spkBtn) {
      spkBtn.disabled = !on;
      spkBtn.classList.toggle("off", !spkOn);
      label(spkBtn, spk);
    }
    text(els[".dlv-mic-lbl"], micOn ? "call_mic_on" : "call_mic_off", mic);
    text(els[".dlv-cam-lbl"], camOn ? "call_cam_on" : "call_cam_off", cam);
    text(els[".dlv-spk-lbl"], spkOn ? "call_spk_on" : "call_spk_off", spk);
    const hang = L.call_hangup || "End";
    const dial = callMode
      ? L.call_start || "Call"
      : L.start || "Start";
    label(stopBtn, callMode ? hang : L.stop || "Stop");
    label(startBtn, dial);
    text(els[".dlv-end-lbl"], on ? "call_hangup" : callMode ? "call_start" : "start", on ? hang : dial);
    if (camOffEl) camOffEl.hidden = !(videoOn && on && !camOn);
    if (muteBadge) muteBadge.hidden = !(on && !micOn);
    text(els[".dlv-peer-name"], "call_peer_name", "DyadLink");
  }

  function setRunningUI(on) {
    root.classList.toggle("running", !!on);
    updateLiveChip();
    if (startBtn) startBtn.hidden = on;
    if (stopBtn) stopBtn.hidden = !on;
    if (durationSel) durationSel.disabled = on;
    if (on && doneEl) doneEl.hidden = true;
    if (timerEl) timerEl.hidden = !on;
    renderControls();
  }

  function setAvatarState(s) {
    if (avatar) avatar.setState(s);
    root.classList.toggle("speaking", s === "speaking");
  }

  async function initAvatar() {
    if (avatar || !avatarEl) return;
    if (avatarFallback) avatarFallback.hidden = false; // shown while the model loads
    try {
      const probe = document.createElement("canvas");
      if (!(probe.getContext("webgl2") || probe.getContext("webgl"))) {
        throw new Error("no_webgl");
      }
      const created = await createAvatar(avatarEl, cfg.avatarBase || "/app/static");
      if (disposedSession) {
        created.dispose();
        return;
      }
      avatar = created;
      if (avatarFallback) avatarFallback.hidden = true;
      avatar.setState(running ? "listening" : "idle");
      if (replyAnalyser) avatar.setAnalyser(replyAnalyser);
    } catch (err) {
      avatar = null;
      if (avatarFallback) avatarFallback.hidden = false;
    }
  }

  function toggleMic() {
    micOn = !micOn;
    if (stream) stream.getAudioTracks().forEach((tr) => (tr.enabled = micOn));
    renderControls();
  }

  async function toggleCam() {
    if (!videoOn) return;
    if (camOn) {
      // Off means OFF: merely disabling the track keeps the camera hardware
      // open and the indicator lamp lit. Stop and detach the tracks so the
      // device is truly released.
      camOn = false;
      if (stream) {
        stream.getVideoTracks().forEach((tr) => {
          tr.enabled = false;
          try { tr.stop(); } catch (err) { /* ignore */ }
          try { stream.removeTrack(tr); } catch (err) { /* ignore */ }
        });
      }
      if (video) video.srcObject = null;
      renderControls();
      return;
    }
    try {
      const vs = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      const track = vs.getVideoTracks()[0];
      if (!track) throw new Error("no_video_track");
      if (stream) {
        stream.addTrack(track);
        if (video) video.srcObject = stream;
      } else if (video) {
        video.srcObject = vs;
      }
      if (video) {
        try { await video.play(); } catch (err) { /* ignore */ }
      }
      camOn = true;
    } catch (err) {
      console.warn("[dlv] camera re-acquire failed", err);
      camOn = false;
    }
    renderControls();
  }

  function toggleSpk() {
    spkOn = !spkOn;
    if (spkGain) spkGain.gain.value = spkOn ? 1 : 0;
    renderControls();
  }

  function swapTiles() {
    if (!avatarTile || !selfTile) return;
    const swapped = selfTile.classList.toggle("main");
    selfTile.classList.toggle("small", !swapped);
    avatarTile.classList.toggle("small", swapped);
    avatarTile.classList.toggle("main", !swapped);
  }

  // Vision assets are vendored into the app's static folder: the model
  // used to come from storage.googleapis.com, which is unreachable or
  // unstable for exactly the users this app is for, and the CDN copy
  // added cold-start seconds plus a supply-chain dependency. Local first,
  // CDN only as a fallback mirror.
  function visionAssetUrl(name) {
    return `${dlMountPrefix()}/app/static/vision/${name}`;
  }

  async function importVision() {
    const candidates = [visionAssetUrl("vision_bundle.mjs"), ...LIB_CDNS];
    let lastErr = null;
    for (let i = 0; i < candidates.length; i++) {
      try {
        lib = await import(candidates[i]);
        return candidates[i];
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error("mediapipe_load_failed");
  }

  async function ensureLandmarker() {
    if (landmarker) return;
    setStatus(L.loading_model || "Loading model…");
    const bundleUrl = await importVision();
    const pkgBase = bundleUrl.slice(0, bundleUrl.lastIndexOf("/"));
    const wasmBase = `${pkgBase}/wasm`;
    const fileset = await lib.FilesetResolver.forVisionTasks(wasmBase);
    landmarker = await lib.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      runningMode: "VIDEO",
      numFaces: 1,
    });
  }

  async function start() {
    if (running) return;
    showError(null);
    startBtn.disabled = true;
    initAvatar();
    // Start fetching the on-device recognizer in the background: by the
    // second or third utterance the audio usually stays local. Until it
    // is ready the server ASR path covers every turn, so nothing is lost
    // either way.
    if (callMode && window.DlvAsr) window.DlvAsr.kickoff();
    micOn = true;
    camOn = videoOn;
    spkOn = true;
    if (doneEl) doneEl.hidden = true;
    setAvatarState("connecting");
    if (callMode) setStatus(L.call_connecting || "Connecting…");
    try {
      if (!window.isSecureContext) {
        throw new Error(L.error_insecure || "Camera needs HTTPS or localhost.");
      }
      if (videoOn) await ensureLandmarker();
      setStatus(videoOn ? (L.requesting_media || "Requesting camera and microphone…") : (L.requesting_media_voice || L.requesting_media || "Requesting microphone…"));
      stream = await navigator.mediaDevices.getUserMedia({
        video: videoOn
          ? {
              width: { ideal: 640 },
              height: { ideal: 480 },
              facingMode: "user",
            }
          : false,
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      if (videoOn) {
        video.srcObject = stream;
        await video.play();
      }
      stream.getAudioTracks().forEach((tr) => (tr.enabled = micOn));
      stream.getVideoTracks().forEach((tr) => (tr.enabled = camOn));

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") await audioCtx.resume();
      if (unmuteBtn) unmuteBtn.hidden = audioCtx.state !== "suspended";
      const source = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0;
      source.connect(analyser);
      audioBuf = new Float32Array(analyser.fftSize);
      if (callMode) await setupPcmTap(source);

      samples = [];
      waveData = new Array(WAVE_LEN).fill(0);
      pcmChunks = [];
      pcmTotal = 0;
      startTs = performance.now();
      running = true;
      setRunningUI(true);
      setFace(false);
      if (callMode) {
        setCaption("");
        setStatus(L.call_listening || "Listening — just speak");
        setAvatarState("listening");
        if (pendingReply) {
          const queued = pendingReply;
          pendingReply = null;
          setTimeout(() => {
            if (running) loadedSegCount = playReply(queued, 0);
          }, 700);
        }
      } else {
        setCaption(L.capturing || "Observing…");
      }
      const durationMs = callMode
        ? 0
        : (parseFloat(durationSel ? durationSel.value : "30") || 30) * 1000;
      timer = setInterval(() => tick(durationMs), TICK_MS);
      if (!callMode) autoTimer = setTimeout(finish, durationMs + 400);
    } catch (err) {
      cleanupMedia();
      const name = err && err.name ? err.name : "";
      if (name === "NotAllowedError" || name === "SecurityError") {
        showError(L.error_permission || "Camera or microphone permission was denied.");
      } else if (name === "NotFoundError" || name === "OverconstrainedError") {
        showError(L.error_no_device || "No usable camera or microphone found.");
      } else {
        // Elders should never see "Failed to fetch dynamically imported
        // module" — the friendly copy carries the guidance, the technical
        // detail stays in the console for anyone debugging.
        if (err) console.warn("[dlv] observation error detail:", err);
        showError(L.error_generic || "Observation failed — please try again.");
      }
      setStatus("");
      setAvatarState("idle");
      setRunningUI(false);
    } finally {
      startBtn.disabled = false;
    }
  }

  function tick(durationMs) {
    updateVoicepath();
    if (!running) return;
    const t = performance.now();
    const elapsedS = Math.floor((t - startTs) / 1000);
    if (!callMode) {
      setProgress((t - startTs) / durationMs);
      setCaption(`${L.capturing || "Observing…"} · ${elapsedS}s`);
    }

    let rms = null;
    let voice = 0;
    let faceFound = false;
    let landmarks = null;
    if (analyser && audioBuf) {
      analyser.getFloatTimeDomainData(audioBuf);
      let sum = 0;
      for (let i = 0; i < audioBuf.length; i++) sum += audioBuf[i] * audioBuf[i];
      rms = Math.sqrt(sum / audioBuf.length);
      // Pitch periodicity is only worth computing when there's audible
      // energy; silence scores zero either way.
      if (rms != null && rms > 0.006) {
        voice = periodicityScore(audioBuf, audioCtx.sampleRate);
      }
    }

    let jaw = null;
    let blink = null;
    let pitch = null;
    let yaw = null;
    let roll = null;
    let smileL = null;
    let smileR = null;
    let frown = null;
    let brow = null;
    let mouthL = null;
    let mouthR = null;
    let gazeD = null;
    let gazeU = null;
    let gazeL = null;
    let gazeR = null;
    let brightness = null;
    let topUnits = null;
    if (
      video &&
      video.readyState >= 2 &&
      landmarker &&
      (!lastFaceInferenceAt || t - lastFaceInferenceAt >= FACE_INFERENCE_INTERVAL_MS)
    ) {
      const inferStartedAt = performance.now();
      lastFaceInferenceAt = t;
      faceInferenceCount += 1;
      try {
        const res = landmarker.detectForVideo(video, t);
        const faces = res && res.faceBlendshapes;
        const next = {
          faceFound: false,
          landmarks:
            res && res.faceLandmarks && res.faceLandmarks.length
              ? res.faceLandmarks[0]
              : null,
          jaw: null,
          blink: null,
          pitch: null,
          yaw: null,
          roll: null,
          smileL: null,
          smileR: null,
          frown: null,
          brow: null,
          mouthL: null,
          mouthR: null,
          gazeD: null,
          gazeU: null,
          gazeL: null,
          gazeR: null,
          brightness: sampleVideoBrightness(),
        };
        if (faces && faces.length) {
          next.faceFound = true;
          const cats = faces[0].categories || [];
          // Dominant facial action units for the developer read-out: the
          // strongest blendshape scores, exactly as the model reports them —
          // expression cues, not an emotion judgement.
          next.topUnits = cats
            .filter((c) => c && c.score >= 0.25)
            .sort((a, b) => b.score - a.score)
            .slice(0, 3)
            .map((c) => `${c.categoryName} ${c.score.toFixed(2)}`);
          next.jaw = categoryScore(cats, "jawOpen");
          const bl = categoryScore(cats, "eyeBlinkLeft");
          const br = categoryScore(cats, "eyeBlinkRight");
          if (bl != null || br != null) next.blink = Math.max(bl || 0, br || 0);
          next.smileL = categoryScore(cats, "mouthSmileLeft");
          next.smileR = categoryScore(cats, "mouthSmileRight");
          const fl = categoryScore(cats, "mouthFrownLeft");
          const fr = categoryScore(cats, "mouthFrownRight");
          if (fl != null || fr != null) next.frown = Math.max(fl || 0, fr || 0);
          next.brow = categoryScore(cats, "browInnerUp");
          next.mouthL = categoryScore(cats, "mouthLeft");
          next.mouthR = categoryScore(cats, "mouthRight");
          // Gaze composites: outward/inward blendshapes combine per side.
          next.gazeD =
            (categoryScore(cats, "eyeLookDownLeft") || 0) +
            (categoryScore(cats, "eyeLookDownRight") || 0);
          next.gazeU =
            (categoryScore(cats, "eyeLookUpLeft") || 0) +
            (categoryScore(cats, "eyeLookUpRight") || 0);
          next.gazeL =
            (categoryScore(cats, "eyeLookOutLeft") || 0) +
            (categoryScore(cats, "eyeLookInRight") || 0);
          next.gazeR =
            (categoryScore(cats, "eyeLookOutRight") || 0) +
            (categoryScore(cats, "eyeLookInLeft") || 0);
          const mats = res.facialTransformationMatrixes;
          if (mats && mats.length) {
            const e = eulerFromMatrix(mats[0].data || mats[0]);
            if (e) {
              next.pitch = e.pitch;
              next.yaw = e.yaw;
              next.roll = e.roll;
            }
          }
        }
        lastFaceResult = next;
      } catch (err) {
        // Drop a failed result; detection continues on the next sampled frame.
        lastFaceResult = null;
      } finally {
        faceInferenceMsSum += performance.now() - inferStartedAt;
      }
    }
    if (
      lastFaceResult &&
      t - lastFaceInferenceAt <= MAX_FACE_RESULT_AGE_MS
    ) {
      faceFound = lastFaceResult.faceFound;
      landmarks = lastFaceResult.landmarks;
      jaw = lastFaceResult.jaw;
      blink = lastFaceResult.blink;
      pitch = lastFaceResult.pitch;
      yaw = lastFaceResult.yaw;
      roll = lastFaceResult.roll;
      smileL = lastFaceResult.smileL;
      smileR = lastFaceResult.smileR;
      frown = lastFaceResult.frown;
      brow = lastFaceResult.brow;
      mouthL = lastFaceResult.mouthL;
      mouthR = lastFaceResult.mouthR;
      gazeD = lastFaceResult.gazeD;
      gazeU = lastFaceResult.gazeU;
      gazeL = lastFaceResult.gazeL;
      gazeR = lastFaceResult.gazeR;
      brightness = lastFaceResult.brightness;
      topUnits = lastFaceResult.topUnits;
    }

    setFace(faceFound);
    try {
      renderMesh(faceFound ? landmarks : null, t, { pitch, yaw, roll });
      updateHud(t, {
        rms, jaw, blink, pitch, yaw, roll, smileL, smileR, brow, gazeL, gazeR, topUnits,
      });
    } catch (err) {
      /* HUD is best-effort; never break detection */
    }
    pushWave(rms);
    if (timerEl) timerEl.textContent = fmtClock(t - startTs);
    if (micBtn) {
      micBtn.style.setProperty(
        "--lvl",
        micOn && rms != null ? clamp(rms * 7, 0, 1).toFixed(2) : "0",
      );
    }
    if (callMode && avatar) {
      const smile =
        smileL != null && smileR != null ? clamp((smileL + smileR) / 2 * 1.6, 0, 1) : 0;
      avatar.setUserSmile(smile);
      avatar.setUserSpeaking(micOn && vad.inSpeech);
    }
    // While the companion's turn is active (waiting for the reply or the
    // reply playing), the mic hears silence-that-is-ours or TTS echo — not
    // the user. Nulling rms/pitch keeps those frames out of the user's
    // pause/silence metrics instead of counting the reply wait as the
    // user being silent.
    const aiTurn = vad.awaitingReply || !!(replyAudio && !replyAudio.paused);
    samples.push({
      t,
      rms: aiTurn ? null : rms,
      jaw, blink,
      pitch: aiTurn ? null : pitch,
      yaw, roll,
      smileL, smileR, frown, brow, mouthL, mouthR,
      gazeD, gazeU, gazeL, gazeR,
      brightness,
    });
    if (callMode) {
      vadUpdate(rms, t, voice);
      callCaption();
      // While a reply is in flight, ping the server so fragment reruns
      // drain the progressive pipeline and push audio segments as they
      // land. Only fires during the wait — no idle rerun churn.
      if (replyIncomplete && t - vad.awaitingSince > 45000) {
        // The turn pipeline is stuck or dead: stop polling.
        replyIncomplete = false;
      }
      if ((vad.awaitingReply || replyIncomplete) && t - lastPingTs > 200) {
        lastPingTs = t;
        // Trigger channel, not state: setStateValue re-serializes the whole
        // component state on every call — with an utterance WAV in state
        // each ping re-uploaded the full recording several times a second.
        setTriggerValue("reply_ping", { ts: Date.now() });
      }
    }
  }

  function cleanupMedia() {
    running = false;
    try {
      resetHud();
    } catch (err) {
      /* HUD reset is cosmetic */
    }
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
    if (autoTimer) {
      clearTimeout(autoTimer);
      autoTimer = null;
    }
    if (stream) {
      stream.getTracks().forEach((tr) => tr.stop());
      stream = null;
    }
    if (video) video.srcObject = null;
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch (err) {
        /* already closed */
      }
      audioCtx = null;
      analyser = null;
      audioBuf = null;
    }
    spkGain = null;
    replyAnalyser = null;
    if (avatar) avatar.setAnalyser(null);
    pendingReply = null;
    for (const queuedUrl of segQueue) URL.revokeObjectURL(queuedUrl);
    segQueue = [];
    segPlaying = false;
    replyIncomplete = false;
    pcmChunks = [];
    pcmTotal = 0;
    pcmTapOk = false;
    if (pcmTap) {
      try {
        pcmTap.port.onmessage = null;
        pcmTap.disconnect();
      } catch (err) {
        /* ignore */
      }
      pcmTap = null;
    }
    if (pcmMute) {
      try {
        pcmMute.disconnect();
      } catch (err) {
        /* ignore */
      }
      pcmMute = null;
    }
    vad.inSpeech = false;
    vad.speechTicks = 0;
    vad.silenceTicks = 0;
    vad.awaitingReply = false;
    vad.startCandidateTicks = 0;
    vad.startCandidateVoiced = 0;
    vad.startCandidateVoicedRun = 0;
  }

  // ---------- call mode: PCM tap + energy VAD + reply playback ----------

  async function setupPcmTap(sourceNode) {
    try {
      const workletCode =
        "class Tap extends AudioWorkletProcessor{" +
        "process(inputs){const ch=inputs[0]&&inputs[0][0];" +
        "if(ch&&ch.length)this.port.postMessage(ch.slice(0));return true}}" +
        "registerProcessor('dlv-pcm-tap',Tap);";
      const url = URL.createObjectURL(new Blob([workletCode], { type: "text/javascript" }));
      await audioCtx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      pcmTap = new AudioWorkletNode(audioCtx, "dlv-pcm-tap");
      pcmTap.port.onmessage = (ev) => {
        // The worklet can outlive the call: after cleanupMedia() nulls
        // audioCtx, late frames must be dropped instead of throwing.
        if (!audioCtx) return;
        const d = ev.data;
        if (!d || !d.length) return;
        pcmChunks.push({ start: pcmTotal, data: d });
        pcmTotal += d.length;
        const keepFrom = pcmTotal - audioCtx.sampleRate * 20;
        while (
          pcmChunks.length &&
          pcmChunks[0].start + pcmChunks[0].data.length < keepFrom
        ) {
          pcmChunks.shift();
        }
      };
      sourceNode.connect(pcmTap);
      pcmMute = audioCtx.createGain();
      pcmMute.gain.value = 0;
      pcmTap.connect(pcmMute);
      pcmMute.connect(audioCtx.destination);
      pcmTapOk = true;
    } catch (err) {
      pcmTapOk = false;
    }
  }

  // Normalized autocorrelation over the speech pitch range (75-400 Hz):
  // voiced speech (vowels, tonal syllables) peaks ~0.5-0.95, while fans,
  // traffic, music and other broadband noise stay below ~0.3. This is the
  // voice/noise discriminator the RMS-only VAD was missing.
  function periodicityScore(buf, sampleRate) {
    const minLag = Math.max(24, Math.floor(sampleRate / 400));
    const maxLag = Math.min(Math.floor(sampleRate / 75), (buf.length >> 1) - 1);
    const n = Math.min(896, buf.length - maxLag - 1);
    if (n < 256) return 0;
    let e0 = 0;
    for (let i = 0; i < n; i++) e0 += buf[i] * buf[i];
    if (e0 < 1e-7) return 0;
    let best = 0;
    for (let lag = minLag; lag <= maxLag; lag += 2) {
      let sum = 0;
      let el = 0;
      for (let i = 0; i < n; i++) {
        sum += buf[i] * buf[i + lag];
        el += buf[i + lag] * buf[i + lag];
      }
      const denom = Math.sqrt(e0 * el);
      if (denom > 0) {
        const v = sum / denom;
        if (v > best) best = v;
      }
    }
    return best;
  }

  function vadUpdate(rms, t, voice) {
    if (!pcmTapOk || !audioCtx || !running) return;
    if (vad.awaitingReply && t - vad.awaitingSince > 45000) {
      vad.awaitingReply = false;
      replyIncomplete = false;
      if (!turnQueue.length) {
        setCaption(L.call_not_heard || "Sorry, I didn't catch that — please say it again");
      }
      flushTurnQueue();
    }
    // No early return while awaitingReply: speech during the reply wait
    // used to be dropped on the floor. The VAD keeps running and finished
    // turns queue up, flushed once the reply cycle completes.
    if (replyAudio && !replyAudio.paused) {
      // Barge-in: sustained loud speech while the reply plays interrupts
      // it and falls through to normal VAD so the new utterance is caught.
      // A higher threshold + 500ms hold guards against TTS echo through
      // open speakers false-triggering an interrupt.
      const bargeThr = Math.max(vad.noise * 4.0, 0.025);
      const bargeVoice = (voice || 0) > 0.28;
      if (
        rms != null &&
        isFinite(rms) &&
        rms > bargeThr &&
        (bargeVoice || rms > bargeThr * 2.2)
      ) {
        vad.bargeTicks = (vad.bargeTicks || 0) + 1;
        if (vad.bargeTicks * TICK_MS >= 500) {
          try {
            replyAudio.pause();
          } catch (err) {
            /* ignore */
          }
          if (replyAudio._url) URL.revokeObjectURL(replyAudio._url);
          replyAudio = null;
          for (const queuedUrl of segQueue) URL.revokeObjectURL(queuedUrl);
          segQueue = [];
          segPlaying = false;
          replyIncomplete = false;
          vad.bargeTicks = 0;
        }
      } else {
        vad.bargeTicks = 0;
      }
      if (replyAudio && !replyAudio.paused) return;
    }
    if (rms == null || !isFinite(rms)) return;
    // Rolling noise floor: 20th percentile of the last ~4s of RMS values,
    // refreshed continuously — even mid-speech, because speech is bursty
    // and the low percentile still tracks the noise underneath. Sustained
    // noise (fan, TV, traffic) becomes the new floor within seconds
    // instead of being mistaken for speech forever.
    vad.rmsRing.push(rms);
    if (vad.rmsRing.length > 120) vad.rmsRing.shift();
    if (vad.rmsRing.length >= 30 && t - (vad.floorT || 0) > 330) {
      vad.floorT = t;
      const sorted = [...vad.rmsRing].sort((a, b) => a - b);
      // A slightly higher percentile and multiplier follow changing room
      // noise faster. Keep the floor bounded so speech remains detectable
      // even when the browser AGC is active.
      vad.noise = clamp(sorted[Math.floor(sorted.length * 0.25)] * 1.7, 0.003, 0.12);
    }
    const thr = Math.max(vad.noise * 2.6, 0.014);
    const loud = rms > thr;
    const voiced = (voice || 0) > 0.26;
    if (!vad.inSpeech) {
      // Do not start a turn from raw energy alone: a tap, rustle, fan surge
      // or distant clatter can all cross an RMS threshold. Keep a short
      // pre-roll candidate and require repeated speech-like periodicity.
      // This still preserves unvoiced consonant onsets because the clip
      // begins 200ms before the candidate and waits briefly for a vowel.
      const candidateThr = Math.max(vad.noise * 1.8, 0.010);
      const candidateEnergy = rms > candidateThr;
      if (candidateEnergy) {
        if (
          !vad.startCandidateTicks ||
          t - vad.startCandidateLastTs > 180
        ) {
          vad.startCandidateTicks = 0;
          vad.startCandidateVoiced = 0;
          vad.startCandidateVoicedRun = 0;
          vad.startCandidateSample = Math.max(
            0,
            pcmTotal - Math.floor(audioCtx.sampleRate * 0.2),
          );
          vad.startCandidateTs = Math.max(startTs, t - 200);
        }
        vad.startCandidateTicks += 1;
        vad.startCandidateLastTs = t;
        if (voiced) {
          vad.startCandidateVoiced += 1;
          vad.startCandidateVoicedRun += 1;
        } else {
          vad.startCandidateVoicedRun = 0;
        }
      } else if (t - vad.startCandidateLastTs > 180) {
        vad.startCandidateTicks = 0;
        vad.startCandidateVoiced = 0;
        vad.startCandidateVoicedRun = 0;
      }
      const confirmed =
        vad.startCandidateVoicedRun >= 2 ||
        (vad.startCandidateTicks >= 5 &&
          vad.startCandidateVoiced >= 2 &&
          rms > Math.max(vad.noise * 2.4, 0.016));
      if (confirmed) {
        vad.inSpeech = true;
        vad.speechTicks = vad.startCandidateTicks;
        vad.silenceTicks = 0;
        vad.specStarted = false;
        vad.specPromise = null;
        vad.specTs = 0;
        vad.specInvalid = false;
        vad.voicedTicks = vad.startCandidateVoiced;
        vad.unvoicedTicks = Math.max(
          0,
          vad.startCandidateTicks - vad.startCandidateVoiced,
        );
        vad.speechStartSample = vad.startCandidateSample;
        vad.speechStartTs = vad.startCandidateTs;
        vad.activeRun = vad.startCandidateVoicedRun;
        vad.startCandidateTicks = 0;
        vad.startCandidateVoiced = 0;
        vad.startCandidateVoicedRun = 0;
      }
      return;
    }
    // Real-room robustness: bare energy cannot define speech activity.
    // Ambient noise (fans, traffic, keyboard, room reverb) fluctuates and
    // a single noisy frame above the threshold would otherwise zero the
    // accumulated silence forever — the exact "stuck speaking" failure.
    // Speech is strongly periodic (vowels carry every syllable); noise is
    // not. A frame counts as speech-active when it is loud AND periodic,
    // or VERY loud (unvoiced consonants like s/sh/f are aperiodic but
    // still speech). And silence is only broken by SUSTAINED activity
    // (2+ consecutive active frames) — isolated noise spikes no longer
    // reset a nearly-complete turn-end silence.
    const periodic = (voice || 0) > 0.2;
    if (loud) {
      if (voiced) {
        vad.voicedTicks += 1;
      } else {
        vad.unvoicedTicks += 1;
      }
    }
    const active = loud && (periodic || rms > thr * 2.3);
    if (active) {
      vad.activeRun = (vad.activeRun || 0) + 1;
    } else {
      vad.activeRun = 0;
    }
    if (loud) {
      vad.speechTicks += 1;
    }
    if (vad.activeRun >= 2) {
      if (vad.specStarted && vad.silenceTicks > 0) vad.specInvalid = true;
      vad.silenceTicks = 0;
    } else {
      vad.silenceTicks += 1;
    }
    const speechMs = vad.speechTicks * TICK_MS;
    const silenceMs = vad.silenceTicks * TICK_MS;
    // Noise abort: sustained loudness with essentially no voicing is noise
    // masquerading as speech. Real speech is mostly voiced (vowels carry
    // every syllable); unvoiced consonants never dominate for a full
    // second. Drop the false start instead of emitting noise to the ASR.
    const voiceTicks = vad.voicedTicks + vad.unvoicedTicks;
    const voicedFrac = voiceTicks ? vad.voicedTicks / voiceTicks : 0;
    if (speechMs >= 700 && speechMs < 15000 && voicedFrac < 0.12) {
      vad.inSpeech = false;
      vad.speechTicks = 0;
      vad.silenceTicks = 0;
      vad.speechStartSample = 0;
      vad.startCandidateTicks = 0;
      vad.startCandidateVoiced = 0;
      vad.startCandidateVoicedRun = 0;
      return;
    }
    // Speculative turn-end: once silence passes 500ms the turn is very
    // likely over (the cutoff is 1000ms). Start transcription NOW — the
    // trailing silence is trimmed from the clip either way, so the audio
    // content cannot change anymore — and the ASR cost hides entirely
    // behind the remaining silence window instead of adding to it.
    if (silenceMs >= 500 && !vad.specStarted && vad.speechTicks * TICK_MS >= 350) {
      vad.specStarted = true;
      vad.specSeg = pcmTotal;  // segment marker: speech end sample at spec time
      try {
        speculativelyTranscribe();
      } catch (err) { /* ignore */ }
    }
    const durS = (pcmTotal - vad.speechStartSample) / audioCtx.sampleRate;
    if ((silenceMs >= vadCutoffMs && speechMs >= 350) || durS >= 30) {
      // Same gate at emission: don't upload noise clips to the ASR.
      if (voicedFrac >= 0.15) {
        console.log("[dlv] emitting, speechMs", speechMs, "voicedFrac", voicedFrac);
      emitUtterance();
      } else {
        vad.inSpeech = false;
        vad.speechTicks = 0;
        vad.silenceTicks = 0;
        vad.speechStartSample = 0;
        vad.startCandidateTicks = 0;
        vad.startCandidateVoiced = 0;
        vad.startCandidateVoicedRun = 0;
      }
    }
  }

  // Merge the pcm chunks covering [startSample, endSample) into one
  // Float32Array. Shared by emitUtterance and the speculative snapshot.
  function mergePcmRange(startSample, endSample) {
    let total = 0;
    const parts = [];
    for (const c of pcmChunks) {
      const cs = c.start;
      const ce = c.start + c.data.length;
      if (ce <= startSample || cs >= endSample) continue;
      const a = Math.max(0, startSample - cs);
      const b = Math.min(c.data.length, endSample - cs);
      if (b > a) {
        parts.push(c.data.subarray(a, b));
        total += b - a;
      }
    }
    if (!total) return null;
    const merged = new Float32Array(total);
    let off = 0;
    for (const p of parts) {
      merged.set(p, off);
      off += p.length;
    }
    return merged;
  }

  // Speculative turn-end transcription. Fires once per segment when silence
  // crosses 500ms (the cutoff is 1000ms): the speech content cannot change
  // anymore because trailing silence is trimmed either way, so starting ASR
  // now hides its cost behind the remaining silence window. If speech
  // resumes, the result is discarded (specInvalid) and a fresh clip is used.
  function speculativelyTranscribe() {
    if (!audioCtx || !pcmTapOk) return;
    const silenceSamples = Math.floor((vad.silenceTicks * TICK_MS / 1000) * audioCtx.sampleRate);
    const endSample = Math.max(
      vad.speechStartSample + Math.floor(audioCtx.sampleRate * 0.2),
      pcmTotal - silenceSamples,
    );
    const startSample = Math.max(
      0,
      Math.min(vad.speechStartSample, endSample - audioCtx.sampleRate * 31),
    );
    const merged = mergePcmRange(startSample, endSample);
    if (!merged || merged.length < audioCtx.sampleRate * 0.35) return;
    const pcm16 = resampleTo16k(merged, audioCtx.sampleRate);
    const asr = window.DlvAsr;
    if (asr && asr.state === "ready") {
      vad.specTs = Date.now();
      const f32 = new Float32Array(pcm16.length);
      for (let i = 0; i < pcm16.length; i++) f32[i] = pcm16[i] / 32768.0;
      // The promise resolves while the silence window finishes; emit awaits it.
      vad.specPromise = asr.transcribe(f32);
      vad.specLocal = true;
    }
  }

  function emitUtterance() {
    try {
      emitUtteranceInner();
    } catch (err) {
      console.error("emitUtterance failed", err);
      setCaption(L.call_turn_failed || "That turn did not go through — please say it again.");
      setStatus(L.call_turn_failed || "Please say that again.");
      // Never wedge the turn state: reset so the next utterance is clean.
      vad.inSpeech = false;
      vad.awaitingReply = false;
      vad.speechTicks = 0;
      vad.silenceTicks = 0;
      vad.speechStartSample = 0;
      vad.startCandidateTicks = 0;
      vad.startCandidateVoiced = 0;
      vad.startCandidateVoicedRun = 0;
    }
  }

  function summarizeTurnFace(start, end) {
    if (!personalChangeEnabled || !videoOn || !isFinite(start) || !isFinite(end)) {
      return null;
    }
    const frames = [];
    for (let i = samples.length - 1; i >= 0; i--) {
      const frame = samples[i];
      if (frame.t < start) break;
      if (frame.t <= end) frames.push(frame);
    }
    if (frames.length < 30) return null;
    const face = frames.filter(
      (frame) =>
        frame.jaw != null &&
        frame.smileL != null &&
        frame.smileR != null &&
        isFinite(frame.jaw) &&
        isFinite(frame.smileL) &&
        isFinite(frame.smileR),
    );
    const faceRatio = face.length / frames.length;
    if (faceRatio < 0.7) return null;
    const poseRatio =
      face.filter(
        (frame) =>
          frame.pitch != null &&
          frame.yaw != null &&
          Math.abs(frame.pitch) <= 30 &&
          Math.abs(frame.yaw) <= 35,
      ).length / face.length;
    const lightingRatio =
      face.filter(
        (frame) =>
          frame.brightness != null &&
          frame.brightness >= 35 &&
          frame.brightness <= 220,
      ).length / face.length;
    if (poseRatio < MIN_FACE_POSE_RATIO || lightingRatio < MIN_LIGHTING_RATIO) {
      return null;
    }
    const smiles = face.map((frame) => (frame.smileL + frame.smileR) / 2);
    const frowns = face.map((frame) => (frame.frown || 0));
    const jaws = face.map((frame) => frame.jaw);
    const brows = face
      .filter((frame) => frame.brow != null && isFinite(frame.brow))
      .map((frame) => frame.brow);
    const expressionSeries = [smiles, frowns, brows, jaws].filter(
      (series) => series.length >= 10,
    );
    return {
      frames: frames.length,
      face_ratio: r3(faceRatio),
      pose_ratio: r3(poseRatio),
      lighting_ratio: r3(lightingRatio),
      smile_ratio: r3(smiles.filter((value) => value > 0.4).length / smiles.length),
      frown_ratio: r3(frowns.filter((value) => value > 0.4).length / frowns.length),
      expressivity_sd:
        expressionSeries.length >= 3
          ? r4(
              expressionSeries.reduce((sum, series) => sum + stddev(series), 0) /
                expressionSeries.length,
            )
          : undefined,
    };
  }

  // Trim a 16kHz PCM clip to the actual speech region: scan 25ms frames
  // for energy above an adaptive floor, take the first/last active frame
  // with a small margin. The VAD start can fire early on noise and the
  // ring merge then pads the clip with many seconds of non-speech — every
  // utterance was being recorded as ~19s with 92% "pauses".
  function trimToSpeechRegion(pcm16, sampleRate) {
    const frameLen = Math.floor(sampleRate * 0.025);
    const hop = Math.floor(sampleRate * 0.0125);
    if (!pcm16 || pcm16.length < frameLen * 4) return pcm16;
    const nFrames = Math.floor((pcm16.length - frameLen) / hop);
    if (nFrames < 4) return pcm16;
    const rms = new Float32Array(nFrames);
    for (let f = 0; f < nFrames; f++) {
      const off = f * hop;
      let sum = 0;
      for (let i = 0; i < frameLen; i++) {
        const v = pcm16[off + i] / 32768.0;
        sum += v * v;
      }
      rms[f] = Math.sqrt(sum / frameLen);
    }
    const sorted = Array.from(rms).sort((a, b) => a - b);
    const floor = Math.max(sorted[Math.floor(sorted.length * 0.2)] * 2.0, 0.006);
    const active = (f) => rms[f] > floor;
    let first = -1;
    for (let f = 0; f < nFrames - 2; f++) {
      if (active(f) && active(f + 1) && active(f + 2)) { first = f; break; }
    }
    if (first < 0) return pcm16;
    let last = -1;
    for (let f = nFrames - 1; f >= 2; f--) {
      if (active(f) && active(f - 1) && active(f - 2)) { last = f; break; }
    }
    if (last < 0 || last <= first) return pcm16;
    const marginFrames = Math.floor(0.5 / 0.0125);
    const startFrame = Math.max(0, first - marginFrames);
    const endFrame = Math.min(nFrames - 1, last + marginFrames);
    const startSample = startFrame * hop;
    const endSample = Math.min(pcm16.length, endFrame * hop + frameLen);
    if (endSample - startSample < sampleRate * 0.3) return pcm16;
    return pcm16.slice(startSample, endSample);
  }

  function emitUtteranceInner() {
    const preexistingWait = vad.awaitingReply;
    const trailingSilenceTicks = vad.silenceTicks;
    const voiceTicks = vad.voicedTicks + vad.unvoicedTicks;
    const periodicityRatio = voiceTicks ? vad.voicedTicks / voiceTicks : null;
    vad.inSpeech = false;
    vad.speechTicks = 0;
    vad.silenceTicks = 0;
    vad.startCandidateTicks = 0;
    vad.startCandidateVoiced = 0;
    vad.startCandidateVoicedRun = 0;
    if (!pcmTapOk || !audioCtx) return;
    // The VAD only fires after ~1s of trailing silence, which is turn-end
    // silence, not speech. Cut it from the clip (less audio to transcribe,
    // faster ASR) keeping a small margin so word tails are not clipped.
    const trimS = Math.max(0, (trailingSilenceTicks * TICK_MS - 250) / 1000);
    const turnFace = summarizeTurnFace(
      Math.max(startTs, vad.speechStartTs || performance.now() - 30000),
      performance.now() - trailingSilenceTicks * TICK_MS,
    );
    const endSample = Math.max(
      vad.speechStartSample + Math.floor(audioCtx.sampleRate * 0.2),
      pcmTotal - Math.floor(trimS * audioCtx.sampleRate),
    );
    const startSample = Math.max(
      0,
      Math.min(vad.speechStartSample, endSample - audioCtx.sampleRate * 31),
    );
    // The same trailing frames must not count as a within-speech pause.
    for (let k = 0; k < trailingSilenceTicks && k < samples.length; k++) {
      const frame = samples[samples.length - 1 - k];
      if (frame) {
        frame.rms = null;
        frame.pitch = null;
      }
    }
    const merged = mergePcmRange(startSample, endSample);
    if (!merged || merged.length < audioCtx.sampleRate * 0.35) return;
    let pcm16 = resampleTo16k(merged, audioCtx.sampleRate);
    pcm16 = trimToSpeechRegion(pcm16, 16000);
    let vocal = null;
    try {
      vocal = analyzeVocalPcm16(pcm16, 16000);
    } catch (err) {
      vocal = null;
    }
    if (vocal && periodicityRatio != null) {
      vocal.periodicity_ratio = r3(periodicityRatio);
    }

    // Privacy-first transcription routing: once the on-device recognizer
    // is ready, only text crosses the network. Until then — or if the
    // device can't run the model — the clip goes to the server-side ASR
    // the user consented to. The two payloads are mutually exclusive:
    // {text} means the audio stayed here, {pcm} means it didn't.
    // Duration reflects the trimmed speech region, not the raw ring merge —
    // otherwise every metric downstream inherits the padding.
    const durMs = Math.round((pcm16.length / 16000) * 1000);
    const tsNow = Date.now();
    const sendServer = () => {
      const wav = encodeWavPcm16(pcm16, 16000);
      emitPayload({
        pcm: bytesToBase64(wav),
        ts: tsNow,
        dur_ms: durMs,
        vocal: vocal || undefined,
        visual: turnFace || undefined,
      });
    };
    const asr = window.DlvAsr;
    const sendLocal = (text) => {
      if (typeof text === "string" && !text.trim()) {
        // Recognizer heard nothing intelligible — most likely noise that
        // passed the voicing gate. Uploading an empty turn would make the
        // server attempt ASR on missing audio and reply with a confusing
        // service error. Treat it as a noise abort instead.
        console.log("[dlv] empty transcription, dropping noise turn");
        // Only release the wait when THIS turn owns it — clearing a prior
        // turn's in-flight wait would strand its reply forever.
        if (!preexistingWait) vad.awaitingReply = false;
        flushTurnQueue();
        if (running) callCaption();
        return;
      }
      if (text === null || text === undefined) {
        // Local inference failed — fall back to the server clip upload
        // rather than silently dropping the user's turn.
        sendServer();
        return;
      }
      emitPayload({
        text: text,
        ts: tsNow,
        dur_ms: durMs,
        vocal: vocal || undefined,
        visual: turnFace || undefined,
        local: 1,
      });
    };
    if (asr && asr.state === "ready") {
      if (vad.specPromise && vad.specLocal && !vad.specInvalid) {
        // Speculative transcription of the same content started mid-silence;
        // it is usually already finished — the ASR latency never surfaces.
        vad.specPromise.then(sendLocal);
      } else {
        const f32 = new Float32Array(pcm16.length);
        for (let i = 0; i < pcm16.length; i++) f32[i] = pcm16[i] / 32768.0;
        asr.transcribe(f32).then(sendLocal);
      }
    } else if (vad.specTs && !vad.specLocal && !vad.specInvalid && cloudAsrOk) {
      // The clip already went up mid-silence and server-side ASR is running
      // or done — reference it instead of uploading the same bytes again.
      const wavFinal = encodeWavPcm16(pcm16, 16000);
      emitPayload({
        spec_ts: vad.specTs,
        pcm: bytesToBase64(wavFinal),
        ts: tsNow,
        dur_ms: durMs,
        vocal: vocal || undefined,
        visual: turnFace || undefined,
      });
    } else if (cloudAsrOk) {
      if (asr && asr.state === "idle") asr.kickoff();
      sendServer();
    } else {
      // No on-device recognizer and no cloud consent: the audio stays here
      // and the turn cannot be transcribed. Say so — silence reads as the
      // app ignoring the user.
      if (asr && asr.state === "idle") asr.kickoff();
      vad.awaitingReply = false;
      setCaption(L.cloud_asr_needed || "Cloud transcription is off — enable it in settings or wait for on-device recognition");
      if (running) callCaption();
    }
    vad.specPromise = null;
    vad.specTs = 0;
    vad.specStarted = false;
    vad.specInvalid = false;
    vad.turnSentAt = performance.now() - trailingSilenceTicks * TICK_MS;
    vad.speechStartSample = 0;
    vad.speechStartTs = 0;
    console.log("[dlv] utterance sent", { durMs: durMs });
    setStatus(L.call_waiting || "Sent — waiting for reply…");
  }

  // Turns finished while a reply is still in flight queue up here and
  // flush when the reply cycle completes — speech during the wait used to
  // be dropped silently.
  const turnQueue = [];
  let lastClearedTurnTs = null;
  function emitPayload(obj) {
    if (vad.awaitingReply) {
      turnQueue.push(obj);
      setStatus(L.call_queued || "Heard you — one moment…");
      return false;
    }
    vad.awaitingReply = true;
    vad.awaitingSince = performance.now();
    setStateValue("utterance", obj);
    return true;
  }
  function flushTurnQueue() {
    if (!turnQueue.length || vad.awaitingReply) return;
    const obj = turnQueue.shift();
    vad.awaitingReply = true;
    vad.awaitingSince = performance.now();
    setStateValue("utterance", obj);
  }

  // Voice privacy posture is dynamic: the on-device recognizer can become
  // ready mid-call, at which point transcription silently moves local.
  // The chip must tell the truth at every moment, not just at call start.
  const voicepathEl = els[".dlv-voicepath"];
  let voicepathShown = "";
  function updateVoicepath() {
    if (!voicepathEl || !callMode) return;
    const asr = window.DlvAsr;
    const st = asr ? asr.state : "idle";
    let label = "";
    let local = false;
    if (st === "ready") {
      label = L.vp_local || "Voice: on-device";
      local = true;
    } else if (st === "loading") {
      label = L.vp_loading || "Voice: cloud (on-device model downloading)";
      const prog = asr && typeof asr.progress === "number" ? asr.progress : null;
      if (prog != null && prog > 0) {
        label = `${label} ${Math.round(prog * 100)}%`;
      } else if (asr && asr.loadedBytes > 1048576) {
        label = `${label} ${Math.round(asr.loadedBytes / 1048576)} MB`;
      }
    } else if (running) {
      label = L.vp_cloud || "Voice: cloud";
    }
    if (label !== voicepathShown) {
      voicepathShown = label;
      voicepathEl.hidden = !label;
      voicepathEl.textContent = label;
      voicepathEl.classList.toggle("local", local);
    }
  }

  // Live call state goes to the status line (top overlay); the caption
  // line keeps the latest reply as a persistent subtitle.
  function callCaption() {
    if (replyAudio && !replyAudio.paused) {
      setStatus(L.call_speaking || "Speaking…");
      setAvatarState("speaking");
    } else if (vad.awaitingReply) {
      setStatus(L.call_waiting || "Sent — waiting for reply…");
      setAvatarState("thinking");
    } else if (!micOn) {
      setStatus(L.call_muted_hint || "Microphone is off — tap the mic button to speak");
      setAvatarState("listening");
    } else {
      setStatus(L.call_listening || "Listening — just speak");
      setAvatarState("listening");
    }
  }

  // Route reply audio through WebAudio: an analyser tap drives the avatar's
  // lip-sync and a gain node implements the speaker on/off button without
  // stopping playback (captions and mouth keep moving when muted).
  function routeReplyAudio(el) {
    if (!audioCtx) {
      el.muted = !spkOn;
      return;
    }
    try {
      const src = audioCtx.createMediaElementSource(el);
      if (!replyAnalyser) {
        replyAnalyser = audioCtx.createAnalyser();
        replyAnalyser.fftSize = 512;
        replyAnalyser.smoothingTimeConstant = 0.35;
      }
      if (!spkGain) {
        spkGain = audioCtx.createGain();
        spkGain.connect(audioCtx.destination);
      }
      spkGain.gain.value = spkOn ? 1 : 0;
      src.connect(replyAnalyser);
      src.connect(spkGain);
      if (avatar) avatar.setAnalyser(replyAnalyser);
    } catch (err) {
      el.muted = !spkOn;
    }
  }

  function updateLatency(ms, timings) {
    if (!latEl) return;
    if (!isFinite(ms) || ms < 0) return;
    replyLatencySamples.push(ms);
    if (replyLatencySamples.length > 30) replyLatencySamples.shift();
    const sorted = replyLatencySamples.slice().sort((a, b) => a - b);
    const distribution =
      sorted.length >= 5
        ? ` · P50 ${(percentile(sorted, 0.5) / 1000).toFixed(1)}s`
          + ` · P95 ${(percentile(sorted, 0.95) / 1000).toFixed(1)}s`
        : "";
    latEl.textContent = `REPLY ${(ms / 1000).toFixed(1)}s${distribution}`;
    latEl.classList.toggle("ok", ms <= 3000);
    latEl.classList.toggle("slow", ms > 4500);
    const parts = [];
    if (timings) {
      if (timings.asr_ms) parts.push(`asr ${(timings.asr_ms / 1000).toFixed(1)}s`);
      if (timings.llm_ms) parts.push(`llm ${(timings.llm_ms / 1000).toFixed(1)}s`);
      if (timings.tts_ms) parts.push(`tts ${(timings.tts_ms / 1000).toFixed(1)}s`);
    }
    if (sorted.length >= 5) {
      parts.push(
        `recent first-audio samples=${sorted.length}; ` +
        `P50=${Math.round(percentile(sorted, 0.5))}ms; ` +
        `P95=${Math.round(percentile(sorted, 0.95))}ms`,
      );
    }
    latEl.title = parts.join(" + ");
  }

  function recordFirstReplyPlayback(sentAt, timings) {
    if (!sentAt || vad.turnSentAt !== sentAt) return;
    updateLatency(performance.now() - sentAt, timings);
    vad.turnSentAt = 0;
  }

  function b64ToUrl(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }));
  }

  function stopReplyAudio() {
    if (!replyAudio) return;
    try {
      replyAudio.pause();
    } catch (err) {
      /* ignore */
    }
    if (replyAudio._url) URL.revokeObjectURL(replyAudio._url);
    replyAudio = null;
  }

  function pumpSegments() {
    if (segPlaying || !segQueue.length) return;
    segPlaying = true;
    const url = segQueue.shift();
    stopReplyAudio();
    replyAudio = new Audio(url);
    replyAudio._url = url;
    routeReplyAudio(replyAudio);
    const sentAt = vad.turnSentAt;
    replyAudio.onplaying = () => {
      recordFirstReplyPlayback(sentAt, pumpSegments._timings);
    };
    replyAudio.onended = () => {
      URL.revokeObjectURL(url);
      replyAudio = null;
      segPlaying = false;
      pumpSegments();
      if (!segQueue.length && running) callCaption();
    };
    replyAudio.onerror = () => {
      URL.revokeObjectURL(url);
      replyAudio = null;
      segPlaying = false;
      // A broken segment skips ahead instead of killing the whole reply.
      pumpSegments();
    };
    const p = replyAudio.play();
    if (p && p.catch) p.catch(() => {});
  }

  function enqueueSegments(b64s, timings) {
    if (!b64s.length) return;
    try {
      pumpSegments._timings = timings || pumpSegments._timings;
      for (const b64 of b64s) segQueue.push(b64ToUrl(b64));
      pumpSegments();
    } catch (err) {
      /* ignore */
    }
  }

  function playReply(reply, startIndex) {
    // Progressive turns reuse one reply id and push growing segment lists;
    // ``startIndex`` marks how many were already queued for this id.
    vad.awaitingReply = false;
    // The reply's existence proves the server consumed this turn's audio.
    // Blank the big payloads out of component state: every setStateValue
    // re-sends the whole state object, so keeping the WAV there re-uploads
    // the recording with each later state change.
    if (lastClearedTurnTs !== reply.id) {
      lastClearedTurnTs = reply.id;
      try {
        setStateValue("utterance", { ts: reply.id, acked: 1 });
        setStateValue("spec_utterance", { ts: 0, acked: 1 });
      } catch (err) { /* cosmetic */ }
    }
    flushTurnQueue();
    replyIncomplete = !reply.done;
    let txt = reply.text || "";
    if (txt.length > 600) txt = `${txt.slice(0, 597)}…`;
    if (txt) setCaption(txt);
    const segments = Array.isArray(reply.audio_segments)
      ? reply.audio_segments.filter(Boolean)
      : [];
    const b64s = segments.length ? segments : reply.audio_b64 && startIndex === 0 ? [reply.audio_b64] : [];
    const fresh = segments.length ? b64s.slice(startIndex) : b64s;
    if (fresh.length) {
      enqueueSegments(fresh, reply.timings);
    } else if (!b64s.length && startIndex === 0 && reply.done && txt && window.speechSynthesis && spokenFallbackId !== reply.id) {
      // Server-side synthesis produced nothing (edge-tts is frequently
      // blocked from datacenter IPs). The text is here — speak it with the
      // browser's own voices rather than leaving the user in silence.
      spokenFallbackId = reply.id;
      try {
        const utter = new SpeechSynthesisUtterance(txt);
        const zhVoice = window.speechSynthesis.getVoices().find((v) => v.lang && v.lang.toLowerCase().startsWith("zh"));
        if (zhVoice) utter.voice = zhVoice;
        utter.rate = 0.95;
        setAvatarState("speaking");
        const sentAt = vad.turnSentAt;
        utter.onstart = () => {
          recordFirstReplyPlayback(sentAt, reply.timings);
        };
        utter.onend = () => { if (running) callCaption(); };
        window.speechSynthesis.speak(utter);
        console.log("[dlv] reply spoken via browser TTS fallback");
      } catch (err) {
        console.error("[dlv] browser TTS fallback failed", err);
      }
    } else if (!b64s.length && startIndex === 0) {
      vad.turnSentAt = 0;
      if (running) {
        setTimeout(() => {
          if (running && !vad.awaitingReply) callCaption();
        }, 5000);
      }
    }
    return segments.length || (reply.audio_b64 ? 1 : 0);
  }

  // The LIVE chip is a privacy promise, not decoration: it must only
  // glow while capture is actually running. Standby and post-hangup
  // states show a quiet grey pill instead.
  function updateLiveChip() {
    const liveChip = root.querySelector(".dlv-livechip");
    if (!liveChip) return;
    let dot = liveChip.querySelector("i");
    if (!dot) {
      dot = document.createElement("i");
    }
    liveChip.textContent = "";
    liveChip.appendChild(dot);
    liveChip.append(
      running
        ? lbl("vlbl_live", "LIVE · VIDEO LOCAL")
        : lbl("vlbl_notlive", "STANDBY")
    );
    liveChip.classList.toggle("off", !running);
  }

  function applyLabels() {
    text(noteEl, "privacy_note", "Video and audio stay on this device.");
    text(unmuteBtn, "enable_sound", "Tap for sound");
    if (!running) text(captionEl, "idle_hint", "");
    renderControls();
  }

  function update(newCfg) {
    personalChangeEnabled = !!(newCfg && newCfg.personalChangeEnabled === true);
    root.classList.toggle("dev", !!(newCfg && newCfg.devMode === true));
    const L2 = newCfg && newCfg.strings ? newCfg.strings : null;
    if (L2 && Object.keys(L2).length) L = L2;
    applyLabels();
    const reply = newCfg ? newCfg.call_reply : null;
    if (reply && reply.id != null) {
      if (reply.id !== lastReplyId) {
        // New reply: reset progressive bookkeeping, queue from the start.
        lastReplyId = reply.id;
        loadedSegCount = 0;
        if (running) {
          loadedSegCount = playReply(reply, 0);
        } else {
          // e.g. the opening greeting arrives while the camera permission
          // prompt is still open — hold it until the call is live.
          pendingReply = reply;
        }
      } else if (running) {
        // Same id again: a progressive turn published more segments.
        const segments = Array.isArray(reply.audio_segments)
          ? reply.audio_segments.filter(Boolean)
          : [];
        if (segments.length > loadedSegCount || reply.done) {
          loadedSegCount = playReply(reply, loadedSegCount);
        }
      }
    }
  }

  function finish() {
    if (!running) return;
    const callMs = performance.now() - startTs;
    if (replyAudio) {
      try {
        replyAudio.pause();
      } catch (err) {
        /* ignore */
      }
      if (replyAudio._url) URL.revokeObjectURL(replyAudio._url);
      replyAudio = null;
    }
    for (const queuedUrl of segQueue) URL.revokeObjectURL(queuedUrl);
    segQueue = [];
    segPlaying = false;
    replyIncomplete = false;
    cleanupMedia();
    setAvatarState("ended");
    const payload = computeFeatures(samples);
    // A voice-only call never saw a face: don't report a 0% face ratio.
    if (!videoOn) {
      delete payload.face_ratio;
      delete payload.pose_ratio;
      delete payload.lighting_ratio;
    }
    payload.captured_at = Date.now();
    // Wall-clock id: unique across component remounts (dialog open/close,
    // language switch), so Python-side dedupe never rejects a real capture.
    payload.capture_id = payload.captured_at;
    setStateValue("result", payload);
    setRunningUI(false);
    setProgress(1);
    setCaption("");
    if (doneEl) {
      doneEl.textContent = callMode
        ? `${L.call_ended || "Call ended"} · ${fmtClock(callMs)}`
        : L.done_hint || "";
      doneEl.hidden = false;
    }
    setStatus("");
  }

  function computeFeatures(s) {
    const out = { version: 1 };
    const n = s.length;
    if (n < 30) {
      out.error = "too_short";
      return out;
    }
    const t0 = s[0].t;
    const t1 = s[n - 1].t;
    const durationS = (t1 - t0) / 1000;
    out.duration_s = r3(durationS);
    out.frames = n;

    const rmsVals = [];
    const jawVals = [];
    const pitchVals = [];
    const yawVals = [];
    const rollVals = [];
    const blinkVals = [];
    for (const f of s) {
      if (f.rms != null && isFinite(f.rms)) rmsVals.push(f.rms);
      if (f.jaw != null && isFinite(f.jaw)) jawVals.push(f.jaw);
      if (f.pitch != null && isFinite(f.pitch)) pitchVals.push(f.pitch);
      if (f.yaw != null && isFinite(f.yaw)) yawVals.push(f.yaw);
      if (f.roll != null && isFinite(f.roll)) rollVals.push(f.roll);
      if (f.blink != null && isFinite(f.blink)) blinkVals.push(f.blink);
    }
    out.face_ratio = r3(jawVals.length / n);
    if (jawVals.length) {
      const faceFrames = s.filter((f) => f.jaw != null && isFinite(f.jaw));
      out.pose_ratio = r3(
        faceFrames.filter(
          (f) =>
            f.pitch != null &&
            f.yaw != null &&
            Math.abs(f.pitch) <= 30 &&
            Math.abs(f.yaw) <= 35,
        ).length / faceFrames.length,
      );
      out.lighting_ratio = r3(
        faceFrames.filter(
          (f) => f.brightness != null && f.brightness >= 35 && f.brightness <= 220,
        ).length / faceFrames.length,
      );
    }
    // Enough usable (non-AI-turn) audio frames to trust the envelope stats.
    out.has_audio = rmsVals.length > Math.min(n * 0.5, 30);

    // ---------- audio envelope (mirrors modules/audio_features.py) ----------
    let floor = null;
    let voicedFlags = null;
    if (out.has_audio) {
      const sorted = [...rmsVals].sort((a, b) => a - b);
      const noise = percentile(sorted, 0.2);
      const peak = percentile(sorted, 0.9);
      floor = Math.max(Math.min(noise * 2.5, peak * 0.3), 0.008);
      voicedFlags = s.map((f) => (f.rms != null ? f.rms > floor : null));
      const voicedCount = voicedFlags.filter((v) => v === true).length;
      const userFrames = voicedFlags.filter((v) => v != null).length;
      out.voiced_ratio = userFrames ? r3(voicedCount / userFrames) : 0;
      if (userFrames && voicedCount / userFrames >= 0.05) {
        const hop = TICK_MS / 1000;
        let pauses = 0;
        let pauseLens = [];
        let run = 0;
        for (const v of voicedFlags) {
          if (v === false) {
            run += 1;
          } else {
            if (run * hop >= MIN_PAUSE_S) {
              pauses += 1;
              pauseLens.push(run * hop);
            }
            run = 0;
          }
        }
        if (run * hop >= MIN_PAUSE_S) {
          pauses += 1;
          pauseLens.push(run * hop);
        }
        out.silence_ratio = r3(1 - out.voiced_ratio);
        out.pause_count = pauses;
        // Pauses per minute of the user's own speaking time — AI-turn
        // frames are null and excluded, so reply latency can't inflate this.
        const userMin = (userFrames * (TICK_MS / 1000)) / 60;
        out.pause_per_min = userMin > 0 ? Math.round((pauses / userMin) * 10) / 10 : 0;
        out.mean_pause_s =
          Math.round((pauseLens.length ? pauseLens.reduce((a, b) => a + b, 0) / pauseLens.length : 0) * 100) / 100;
        if (pauseLens.length) {
          out.longest_pause_s = Math.round(Math.max(...pauseLens) * 100) / 100;
        }

        // Voiced-segment stats: mean phrase length (>=2 frames = ~67 ms).
        let segRun = 0;
        const segLens = [];
        for (const v of voicedFlags) {
          if (v === true) {
            segRun += 1;
          } else {
            if (segRun >= 2) segLens.push(segRun * hop);
            segRun = 0;
          }
        }
        if (segRun >= 2) segLens.push(segRun * hop);
        if (segLens.length >= 2) {
          out.mean_voiced_segment_s =
            Math.round((segLens.reduce((a, b) => a + b, 0) / segLens.length) * 100) / 100;
        }

        // Within-capture drift: silence ratio in the second half minus the
        // first half — a rough fatigue signal, not a score.
        const mid = Math.floor(voicedFlags.length / 2);
        const halves = [voicedFlags.slice(0, mid), voicedFlags.slice(mid)];
        if (halves[0].length >= TARGET_HZ && halves[1].length >= TARGET_HZ) {
          const sil = (arr) =>
            1 - arr.filter((v) => v === true).length / arr.filter((v) => v != null).length;
          const s0 = sil(halves[0]);
          const s1 = sil(halves[1]);
          if (isFinite(s0) && isFinite(s1)) out.drift_silence = r3(s1 - s0);
        }
      }
    }

    // ---------- resample jaw + rms onto a uniform 30 Hz grid ----------
    const times = s.map((f) => f.t);
    const grid = [];
    for (let i = 0; i <= Math.floor((t1 - t0) / TICK_MS); i++) grid.push(t0 + i * TICK_MS);
    const maxGap = TICK_MS * 2.5;
    const jawGrid = resample(times, s.map((f) => f.jaw), grid, maxGap);
    const rmsGrid = resample(times, s.map((f) => f.rms), grid, maxGap);
    const voicedGrid = voicedFlags
      ? resample(times, voicedFlags.map((v) => (v === true ? 1 : v === false ? 0 : null)), grid, maxGap)
      : null;

    // ---------- jaw_range ----------
    if (jawVals.length >= 10) {
      const js = [...jawVals].sort((a, b) => a - b);
      out.jaw_range = r4(percentile(js, 0.95) - percentile(js, 0.05));
    }

    // ---------- visual_syllable_rate ----------
    const jawSmooth = movingAverage(jawGrid, 5);
    const band = bandpass(jawSmooth.map((v) => (v == null ? 0 : v)), TARGET_HZ, 2, 8);
    const trimN = Math.floor(TARGET_HZ * 0.4);
    const bandTrim = band.slice(trimN, Math.max(trimN + 1, band.length - trimN));
    const peaks = detectPeaks(bandTrim, 4);
    const usable = bandTrim.filter((v) => v != null).length;
    if (usable > TARGET_HZ * 3 && durationS > 3) {
      out.visual_syllable_rate = Math.round((peaks.length / (usable / TARGET_HZ)) * 60 * 10) / 10;
    }

    // ---------- energy-envelope speech rate, tempo CV, loudness SD ----------
    if (voicedGrid && durationS > 3) {
      const eBand = bandpass(
        rmsGrid.map((v) => (v == null ? 0 : v)), TARGET_HZ, 2, 8
      );
      const ePeaks = detectPeaks(
        eBand.slice(trimN, Math.max(trimN + 1, eBand.length - trimN)), 4
      ).map((i) => i + trimN);
      const vPeaks = ePeaks.filter((i) => voicedGrid[i] === 1);
      const voicedSec = voicedGrid.filter((v) => v === 1).length / TARGET_HZ;
      if (voicedSec > 2 && vPeaks.length >= 3) {
        out.speech_rate_proxy =
          Math.round((vPeaks.length / voicedSec) * 60 * 10) / 10;
        const intervals = [];
        for (let k = 1; k < vPeaks.length; k++) {
          intervals.push((vPeaks[k] - vPeaks[k - 1]) / TARGET_HZ);
        }
        const meanIv = intervals.reduce((a, b) => a + b, 0) / intervals.length;
        if (meanIv > 0) {
          out.speech_tempo_cv = r3(stddev(intervals) / meanIv);
        }
      }
      const voicedRms = rmsGrid.filter(
        (v, i) => voicedGrid[i] === 1 && v != null
      );
      if (voicedRms.length >= 10) {
        out.loudness_sd = r4(stddev(voicedRms));
      }
    }

    // ---------- blink_rate + duration + PERCLOS (hysteresis) ----------
    {
      let state = "open";
      let count = 0;
      let lastEvent = -Infinity;
      let closeStart = 0;
      const blinkLens = [];
      for (const f of s) {
        if (f.blink == null) continue;
        if (state === "open" && f.blink > BLINK_HIGH) {
          state = "closed";
          closeStart = f.t;
        } else if (state === "closed" && f.blink < BLINK_LOW) {
          if (f.t - lastEvent > BLINK_MIN_GAP_MS) {
            count += 1;
            lastEvent = f.t;
            blinkLens.push(f.t - closeStart);
          }
          state = "open";
        }
      }
      if (blinkVals.length > n * 0.3 && durationS > 3) {
        out.blink_rate = Math.round((count / durationS) * 60 * 10) / 10;
        // PERCLOS: fraction of time the eyes are >=80% closed.
        const closed = blinkVals.filter((v) => v > 0.8).length;
        out.perclos = r3(closed / blinkVals.length);
        if (blinkLens.length >= 3) {
          out.blink_duration_ms = Math.round(
            blinkLens.reduce((a, b) => a + b, 0) / blinkLens.length
          );
        }
      }
    }

    // ---------- head euler SDs (degrees) ----------
    const sdPitch = stddev(pitchVals);
    const sdYaw = stddev(yawVals);
    const sdRoll = stddev(rollVals);
    if (pitchVals.length > n * 0.3) {
      out.head_pitch_sd = Math.round(sdPitch * 100) / 100;
      out.head_yaw_sd = Math.round(sdYaw * 100) / 100;
      out.head_roll_sd = Math.round(sdRoll * 100) / 100;
    }

    // ---------- head movement energy, stillness, nods ----------
    {
      let prevT = null;
      let prevP = null;
      let prevY = null;
      let prevR = null;
      const speeds = [];
      for (const f of s) {
        if (f.pitch == null || f.yaw == null || f.roll == null) {
          prevT = null;
          continue;
        }
        if (prevT != null && f.t - prevT > 0 && f.t - prevT < 200) {
          const deg =
            (Math.abs(f.pitch - prevP) +
              Math.abs(f.yaw - prevY) +
              Math.abs(f.roll - prevR)) /
            ((f.t - prevT) / 1000);
          speeds.push(deg);
        }
        prevT = f.t;
        prevP = f.pitch;
        prevY = f.yaw;
        prevR = f.roll;
      }
      if (speeds.length > n * 0.2) {
        out.head_movement_energy =
          Math.round((speeds.reduce((a, b) => a + b, 0) / speeds.length) * 10) / 10;
        out.stillness_ratio = r3(speeds.filter((v) => v < 3).length / speeds.length);
      }
      const nodGrid = resample(times, s.map((f) => f.pitch), grid, maxGap);
      const nodBand = bandpass(
        nodGrid.map((v) => (v == null ? 0 : v)), TARGET_HZ, 0.5, 3
      );
      const nodTrim = nodBand.slice(
        trimN, Math.max(trimN + 1, nodBand.length - trimN)
      );
      const nodPeaks = detectPeaks(nodTrim, 8);
      const nodUsable = nodTrim.length;
      if (nodUsable > TARGET_HZ * 3 && durationS > 3) {
        out.nod_rate =
          Math.round((nodPeaks.length / (nodUsable / TARGET_HZ)) * 60 * 10) / 10;
      }
    }

    // ---------- silence decomposition + AV synchrony ----------
    if (voicedGrid && floor != null && rmsGrid.some((v) => v != null)) {
      const silentIdx = [];
      const voicedIdx = [];
      for (let i = 0; i < grid.length; i++) {
        if (voicedGrid[i] === 0) silentIdx.push(i);
        else if (voicedGrid[i] === 1) voicedIdx.push(i);
      }
      // jaw velocity per grid step
      const jawVel = new Array(grid.length).fill(null);
      for (let i = 1; i < grid.length; i++) {
        if (jawGrid[i] != null && jawGrid[i - 1] != null) {
          jawVel[i] = Math.abs(jawGrid[i] - jawGrid[i - 1]);
        }
      }
      const voicedVel = voicedIdx.map((i) => jawVel[i]).filter((v) => v != null);
      const speechP75 = percentile([...voicedVel].sort((a, b) => a - b), 0.75);
      if (voicedVel.length >= MIN_SPEECH_FRAMES && speechP75 != null && speechP75 > 0) {
        const thr = Math.max(3 * speechP75, 0.01);
        let art = 0;
        let froz = 0;
        let covered = 0;
        for (const i of silentIdx) {
          const v = jawVel[i];
          if (v == null) continue;
          covered += 1;
          if (v > thr) art += 1;
          else froz += 1;
        }
        if (covered >= 10) {
          out.articulating_silence_ratio = r4(art / covered);
          out.frozen_silence_ratio = r4(froz / covered);
          out.silent_coverage = r3(covered / Math.max(silentIdx.length, 1));
        }
      }

      // AV synchrony: normalized cross-correlation, lag ±MAX_LAG_FRAMES
      if (voicedIdx.length >= MIN_SPEECH_FRAMES && durationS >= 5) {
        const aFull = rmsGrid.map((v) => (v == null ? null : v));
        const jFull = jawGrid.map((v) => (v == null ? null : v));
        // restrict to contiguous span where both exist
        let lo = 0;
        let hi = grid.length - 1;
        while (lo < grid.length && (aFull[lo] == null || jFull[lo] == null)) lo++;
        while (hi > lo && (aFull[hi] == null || jFull[hi] == null)) hi--;
        if (hi - lo > TARGET_HZ * 4) {
          const a = aFull.slice(lo, hi + 1);
          const j = jSmooth(jFull.slice(lo, hi + 1), 3);
          let best = null;
          let bestLag = 0;
          for (let lag = -MAX_LAG_FRAMES; lag <= MAX_LAG_FRAMES; lag++) {
            let xs = [];
            let ys = [];
            for (let i = 0; i < a.length; i++) {
              const k = i + lag;
              if (k < 0 || k >= j.length) continue;
              if (a[i] == null || j[k] == null) continue;
              xs.push(a[i]);
              ys.push(j[k]);
            }
            const c = pearson(xs, ys);
            if (c != null && (best == null || c > best)) {
              best = c;
              bestLag = lag;
            }
          }
          if (best != null) {
            out.av_synchrony = r4(best);
            out.av_lag_ms = Math.round(bestLag * (1000 / TARGET_HZ));
          }
        }
      }
    }

    // ---------- expression, asymmetry, gaze ----------
    {
      const smileMean = [];
      const frownArr = [];
      const browArr = [];
      const asymArr = [];
      let gazeShifts = 0;
      let gazeDownFrames = 0;
      let gazeFrames = 0;
      let lastDir = null;
      for (const f of s) {
        if (f.smileL != null && f.smileR != null) {
          smileMean.push((f.smileL + f.smileR) / 2);
        }
        if (f.frown != null) frownArr.push(f.frown);
        if (f.brow != null) browArr.push(f.brow);
        if (
          f.smileL != null &&
          f.smileR != null &&
          f.mouthL != null &&
          f.mouthR != null
        ) {
          asymArr.push(
            Math.abs(f.smileL - f.smileR) + Math.abs(f.mouthL - f.mouthR)
          );
        }
        if (
          f.gazeD != null &&
          f.gazeU != null &&
          f.gazeL != null &&
          f.gazeR != null
        ) {
          gazeFrames += 1;
          const dirs = [
            ["D", f.gazeD],
            ["U", f.gazeU],
            ["L", f.gazeL],
            ["R", f.gazeR],
          ];
          dirs.sort((a, b) => b[1] - a[1]);
          const dir = dirs[0][1] > 0.5 ? dirs[0][0] : "C";
          if (dir === "D") gazeDownFrames += 1;
          if (dir !== "C") {
            if (lastDir != null && dir !== lastDir) gazeShifts += 1;
            lastDir = dir;
          }
        }
      }
      if (asymArr.length > n * 0.3) {
        out.mouth_asymmetry = r4(
          asymArr.reduce((a, b) => a + b, 0) / asymArr.length
        );
      }
      if (smileMean.length > n * 0.3) {
        out.smile_ratio = r3(
          smileMean.filter((v) => v > 0.4).length / smileMean.length
        );
      }
      if (frownArr.length > n * 0.3) {
        out.frown_ratio = r3(
          frownArr.filter((v) => v > 0.4).length / frownArr.length
        );
      }
      // Expressivity: mean temporal SD of the key action units — a flat
      // profile indicates reduced facial dynamism.
      const series = [smileMean, frownArr, browArr, jawVals].filter(
        (arr) => arr.length >= 10
      );
      if (series.length >= 3) {
        out.expressivity_sd = r4(
          series.reduce((a, arr) => a + stddev(arr), 0) / series.length
        );
      }
      if (gazeFrames > n * 0.3 && durationS > 3) {
        out.gaze_down_ratio = r3(gazeDownFrames / gazeFrames);
        out.gaze_shift_rate =
          Math.round((gazeShifts / durationS) * 60 * 10) / 10;
      }
    }

    return out;
  }

  function jSmooth(arr, w) {
    return movingAverage(arr, w);
  }

  const drawerBtn = els[".dlv-drawer-toggle"];
  if (drawerBtn) {
    drawerBtn.addEventListener("click", () => root.classList.toggle("drawer-open"));
  }
  if (startBtn) startBtn.addEventListener("click", start);
  if (stopBtn) stopBtn.addEventListener("click", () => finish());
  if (micBtn) micBtn.addEventListener("click", toggleMic);
  if (camBtn) camBtn.addEventListener("click", toggleCam);
  if (spkBtn) spkBtn.addEventListener("click", toggleSpk);
  for (const tile of [selfTile, avatarTile]) {
    if (!tile) continue;
    const swap = () => {
      if (tile.classList.contains("small")) swapTiles();
    };
    tile.addEventListener("click", swap);
    tile.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        swap();
      }
    });
  }
  if (unmuteBtn) {
    unmuteBtn.addEventListener("click", () => {
      if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume().then(() => {
          if (unmuteBtn) unmuteBtn.hidden = true;
        });
      } else if (unmuteBtn) {
        unmuteBtn.hidden = true;
      }
    });
  }
  window.addEventListener("pagehide", cleanupMedia);

  applyLabels();
  // Preload the vision model in the background while the user reads the
  // standby screen. This is the difference between a ~9 s first start
  // (audit measurement) and a sub-second one. Camera/mic stay off —
  // this is network+compute warmup only, not capture. Failures are
  // silent here; start() surfaces them properly if the user proceeds.
  if (videoOn) {
    ensureLandmarker().catch(() => {});
  }
  // The avatar bundle + VRM model are ~6 MB: only fetch them once the
  // user explicitly starts a session (or autostart is requested), never
  // just for opening the panel.

  // ChatGPT-style inline capture: the host page can request an immediate
  // start (e.g. from a camera button) by passing data.autostart.
  if (cfg.autostart) {
    setTimeout(() => {
      if (!running) start();
    }, 80);
  }

  const session = {
    update,
    cleanup: () => {
      disposedSession = true;
      window.removeEventListener("pagehide", cleanupMedia);
      if (replyAudio) {
        try {
          replyAudio.pause();
        } catch (err) {
          /* ignore */
        }
        if (replyAudio._url) URL.revokeObjectURL(replyAudio._url);
        replyAudio = null;
      }
      cleanupMedia();
      if (avatar) {
        avatar.dispose();
        avatar = null;
      }
      if (landmarker && typeof landmarker.close === "function") {
        try {
          landmarker.close();
        } catch (err) {
          /* ignore */
        }
      }
    },
  };
  return session;
}

export default function DyadLinkVisionObserver(component) {
  const { data, parentElement } = component;
  // Rewrite relative "app/static/..." references in this frame's styles so
  // they carry the deployment mount prefix. Inside the component frame they
  // otherwise resolve against the frame's own "/component/..." URL — wrong
  // locally, and worse on Community Cloud where the app sits under "/~/+/".
  const staticBase = `${dlMountPrefix()}/app/static/`;
  for (const style of document.querySelectorAll("style")) {
    if (!style.__dlStaticPatched && style.textContent.includes("app/static/")) {
      style.textContent = style.textContent
        .split('url("app/static/').join(`url("${staticBase}`)
        .split("url('app/static/").join(`url('${staticBase}`);
      style.__dlStaticPatched = true;
    }
  }
  const cfg = data && typeof data === "object" ? data : {};
  const root = parentElement.querySelector(".dlv");
  if (!root) return () => {};
  const existing = root.__dlvSession;
  if (existing) {
    existing.update(cfg);
    return existing.cleanup;
  }
  const session = createSession(root, parentElement, cfg, component.setStateValue, component.setTriggerValue || component.setStateValue);
  root.__dlvSession = session;
  // Process the initial payload too: the opening greeting rides along with
  // the first render, and update() only runs by itself on later data pushes.
  session.update(cfg);
  return session.cleanup;
}
