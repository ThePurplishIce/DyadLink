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
    loadedBytes: 0,
    totalBytes: 0,
  };

  // Emscripten pulls the ~100 MB .data pack (and the wasm) with its own
  // XHR/fetch calls deep inside the runtime — there is no official progress
  // callback. During init only, wrap both transports and count bytes of any
  // request hitting the asr bundle; the hooks are restored the moment init
  // settles so nothing else on the page is affected.
  function trackDownloads() {
    const mark = (loaded, total) => {
      state.loadedBytes = Math.max(state.loadedBytes, loaded || 0);
      if (total) state.totalBytes = Math.max(state.totalBytes, total);
    };
    const origXHR = window.XMLHttpRequest;
    try {
      window.XMLHttpRequest = function () {
        const xhr = new origXHR();
        const origOpen = xhr.open;
        xhr.open = function (method, url) {
          if (typeof url === "string" && url.includes("/asr/")) {
            xhr.addEventListener("progress", (ev) => {
              mark(ev.loaded, ev.lengthComputable ? ev.total : 0);
            });
          }
          return origOpen.apply(xhr, arguments);
        };
        return xhr;
      };
      window.XMLHttpRequest.prototype = origXHR.prototype;
    } catch (err) { /* non-fatal */ }
    let origFetch = null;
    try {
      origFetch = window.fetch;
      window.fetch = function (input, init) {
        const url = typeof input === "string" ? input : (input && input.url) || "";
        const result = origFetch.apply(this, arguments);
        if (!url.includes("/asr/")) return result;
        return result.then((resp) => {
          try {
            const total = Number(resp.headers.get("content-length")) || 0;
            if (!resp.body || !resp.body.getReader) return resp;
            const reader = resp.body.getReader();
            let loaded = 0;
            const stream = new ReadableStream({
              start(controller) {
                function pump() {
                  reader.read().then(({ done, value }) => {
                    if (done) { controller.close(); return; }
                    loaded += value.byteLength;
                    mark(loaded, total);
                    controller.enqueue(value);
                    pump();
                  }).catch((err) => controller.error(err));
                }
                pump();
              },
            });
            const clone = new Response(stream, {
              status: resp.status,
              statusText: resp.statusText,
              headers: resp.headers,
            });
            return clone;
          } catch (err) {
            return resp;
          }
        });
      };
    } catch (err) { /* non-fatal */ }
    return () => {
      try { window.XMLHttpRequest = origXHR; } catch (err) { /* ignore */ }
      try { if (origFetch) window.fetch = origFetch; } catch (err) { /* ignore */ }
    };
  }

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
    const untrack = trackDownloads();
    init().catch((err) => {
      state.state = "error";
      state.error = err && err.message ? err.message : String(err);
      console.warn("[dlv-asr] init failed, staying on server ASR:", state.error);
    }).finally(() => {
      try { untrack(); } catch (err) { /* ignore */ }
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
    get progress() {
      if (!state.totalBytes) return null;
      return Math.min(1, state.loadedBytes / state.totalBytes);
    },
    get loadedBytes() {
      return state.loadedBytes;
    },
    get state() {
      return state.state;
    },
    get error() {
      return state.error;
    },
  };
})();
