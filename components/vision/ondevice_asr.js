// DyadLink — on-device speech recognition (sherpa-onnx WASM + Dolphin).
//
// This is the privacy centerpiece of the voice pipeline: when ready, an
// utterance is transcribed entirely inside the browser and only the *text*
// travels to the server — the recording never leaves the device. When not
// ready (still downloading, unsupported device, corrupted load) the caller
// falls back to the server-side ASR the user already consented to.
//
// Lifecycle:
//   DlvAsr.kickoff()   — start the ~100 MB one-time download + wasm init.
//                        Idempotent; safe to call at every call start.
//   DlvAsr.state       — "idle" | "loading" | "ready" | "error" | "skipped"
//   DlvAsr.transcribe(samplesF32) — Promise<text|null>; null means "use the
//                        server fallback" (error), empty string means the
//                        model genuinely heard nothing.
//
// Gates (deliberate, privacy-vs-cost tradeoffs):
//   * navigator.connection.saveData or a slow effective type → skipped:
//     users on metered connections must not silently burn 100 MB.
//   * navigator.deviceMemory < 4 → skipped: the model needs ~500 MB of
//     wasm memory; low-end devices would crash the tab, which is worse
//     than server transcription.
(function () {
  const state = {
    state: "idle",
    recognizer: null,
    error: null,
    startedAt: 0,
    readyAt: 0,
  };

  function asrBaseUrl() {
    // Same mount-prefix logic as the avatar assets: the srcdoc frame
    // inherits document.baseURI from the app document, which carries the
    // Community Cloud "/~/+" mount (empty prefix locally).
    const path = (window.location && window.location.pathname) || "";
    const ci = path.indexOf("/component/");
    let prefix = "";
    if (ci >= 0) {
      prefix = path.slice(0, ci);
    } else {
      const base = (document.baseURI || "").replace(/^https?:\/\/[^/]+/, "");
      // Strip the inherited query string ("?c=..." on Community Cloud) —
      // otherwise it lands in the middle of the asset path.
      prefix = base.split(/[?#]/)[0].replace(/\/+$/, "");
    }
    return `${prefix}/app/static/asr/`;
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const el = document.createElement("script");
      el.src = src;
      el.onload = resolve;
      el.onerror = () => reject(new Error("script load failed: " + src));
      document.head.appendChild(el);
    });
  }

  function connectionTooExpensive() {
    const conn = navigator.connection || {};
    if (conn.saveData) return true;
    return ["slow-2g", "2g"].includes(conn.effectiveType || "");
  }

  async function init() {
    const base = asrBaseUrl();
    // API wrapper (OfflineRecognizer class), then the emscripten glue.
    await loadScript(base + "sherpa-onnx-asr.js");

    const Module = {};
    window.DlvSherpaModule = Module;
    Module.locateFile = function (path, scriptDirectory) {
      // The .data file resolves against the *page* when scriptDirectory is
      // empty — wrong for a component iframe. Pin everything to the bundle.
      return base + path;
    };
    const runtimeReady = new Promise((resolve) => {
      Module.onRuntimeInitialized = resolve;
    });
    window.Module = Module;
    await loadScript(base + "sherpa-onnx-wasm-main-vad-asr.js");
    await runtimeReady;

    const t0 = performance.now();
    state.recognizer = new OfflineRecognizer(
      {
        modelConfig: {
          debug: 0,
          tokens: "./tokens.txt",
          dolphin: { model: "./dolphin.onnx" },
        },
      },
      Module
    );
    state.readyAt = performance.now();
    state.state = "ready";
    console.log(
      "[dlv-asr] on-device recognizer ready in",
      Math.round(state.readyAt - state.startedAt),
      "ms (init", Math.round(performance.now() - t0), "ms)"
    );
  }

  function kickoff() {
    if (state.state !== "idle") return state.state;
    if (connectionTooExpensive() || (navigator.deviceMemory && navigator.deviceMemory < 4)) {
      state.state = "skipped";
      return state.state;
    }
    state.state = "loading";
    state.startedAt = performance.now();
    init().catch((err) => {
      state.state = "error";
      state.error = err && err.message ? err.message : String(err);
      console.warn("[dlv-asr] init failed, staying on server ASR:", state.error);
    });
    return state.state;
  }

  function transcribe(float32Samples) {
    // Runs on the main thread (sherpa's wasm build is single-threaded).
    // Inference blocks UI briefly — acceptable while the avatar is in its
    // "thinking" state anyway; a worker migration is the upgrade path.
    if (state.state !== "ready" || !state.recognizer) {
      return Promise.resolve(null);
    }
    return new Promise((resolve) => {
      let stream = null;
      try {
        stream = state.recognizer.createStream();
        stream.acceptWaveform(16000, float32Samples);
        const t0 = performance.now();
        state.recognizer.decode(stream);
        const ms = performance.now() - t0;
        const result = state.recognizer.getResult(stream);
        const text = result && typeof result.text === "string" ? result.text.trim() : "";
        console.log(
          "[dlv-asr] transcribed",
          (float32Samples.length / 16000).toFixed(1) + "s in",
          Math.round(ms) + "ms"
        );
        resolve(text);
      } catch (err) {
        console.warn("[dlv-asr] decode failed:", err);
        resolve(null);
      } finally {
        try {
          if (stream) stream.free();
        } catch (err) {
          /* ignore */
        }
      }
    });
  }

  window.DlvAsr = {
    kickoff,
    transcribe,
    get state() {
      return state.state;
    },
    get error() {
      return state.error;
    },
  };
})();
