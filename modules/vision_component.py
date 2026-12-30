"""Multimodal observation custom component (Streamlit components v2).

The browser-side modules live in ``components/vision/`` and are registered
once here as a trusted bidi component:

* ``avatar.js`` — 3D companion ("小伴"): a VRM character rendered with
  three.js / three-vrm from the app's local ``static/`` folder, shown as the
  remote participant of the video call.
* ``main.js`` — call session: camera + microphone are captured on-device
  with MediaPipe Face Landmarker and only aggregate numeric features are
  returned — no video or raw audio leaves the browser.

The frame is laid out like a video-call app: the avatar fills the stage,
the user's self-view floats in a corner (click to swap), and a round control
bar offers mute, camera, speaker and hang-up.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.components.v2 import component as _v2_component

_JS_DIR = Path(__file__).resolve().parents[1] / "components" / "vision"

_ICON_MIC = (
    '<svg class="ic-on" viewBox="0 0 24 24"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z"/></svg>'
    '<svg class="ic-off" viewBox="0 0 24 24"><path d="M19 11h-1.7c0 .74-.16 1.43-.43 2.05l1.23 1.23c.56-.98.9-2.09.9-3.28zm-4.02.17c0-.06.02-.11.02-.17V5c0-1.66-1.34-3-3-3S9 3.34 9 5v.18l5.98 5.99zM4.27 3L3 4.27l6.01 6.01V11c0 1.66 1.33 3 2.99 3 .22 0 .44-.03.65-.08l1.66 1.66c-.71.33-1.5.52-2.31.52-2.76 0-5.3-2.1-5.3-5.1H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c.91-.13 1.77-.45 2.54-.9L19.73 21 21 19.73 4.27 3z"/></svg>'
)
_ICON_CAM = (
    '<svg class="ic-on" viewBox="0 0 24 24"><path d="M17 10.5V7c0-.55-.45-1-1-1H4c-.55 0-1 .45-1 1v10c0 .55.45 1 1 1h12c.55 0 1-.45 1-1v-3.5l4 4v-11l-4 4z"/></svg>'
    '<svg class="ic-off" viewBox="0 0 24 24"><path d="M21 6.5l-4 4V7c0-.55-.45-1-1-1H9.82L21 17.18V6.5zM3.27 2L2 3.27 4.73 6H4c-.55 0-1 .45-1 1v10c0 .55.45 1 1 1h12c.21 0 .39-.08.54-.18L19.73 21 21 19.73 3.27 2z"/></svg>'
)
_ICON_SPK = (
    '<svg class="ic-on" viewBox="0 0 24 24"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/></svg>'
    '<svg class="ic-off" viewBox="0 0 24 24"><path d="M16.5 12c0-1.77-1.02-3.29-2.5-4.03v2.21l2.45 2.45c.03-.2.05-.41.05-.63zm2.5 0c0 .94-.2 1.82-.54 2.64l1.51 1.51C20.63 14.91 21 13.5 21 12c0-4.28-2.99-7.86-7-8.77v2.06c2.89.86 5 3.54 5 6.71zM4.27 3L3 4.27 7.73 9H3v6h4l5 5v-6.73l4.25 4.25c-.67.52-1.42.93-2.25 1.18v2.06c1.38-.31 2.63-.95 3.69-1.81L19.73 21 21 19.73l-9-9L4.27 3zM12 4L9.91 6.09 12 8.18V4z"/></svg>'
)
_ICON_CALL = (
    '<svg viewBox="0 0 24 24"><path d="M6.62 10.79c1.44 2.83 3.76 5.14 6.59 6.59l2.2-2.2c.27-.27.67-.36 1.02-.24 1.12.37 2.33.57 3.57.57.55 0 1 .45 1 1V20c0 .55-.45 1-1 1-9.39 0-17-7.61-17-17 0-.55.45-1 1-1h3.5c.55 0 1 .45 1 1 0 1.25.2 2.45.57 3.57.11.35.03.74-.25 1.02l-2.2 2.2z"/></svg>'
)
_ICON_HANGUP = (
    '<svg viewBox="0 0 24 24"><path d="M12 9c-1.6 0-3.15.25-4.6.72v3.1c0 .39-.23.74-.56.9-.98.49-1.87 1.12-2.66 1.85-.18.18-.43.28-.7.28-.28 0-.53-.11-.71-.29L.29 13.08c-.18-.17-.29-.42-.29-.7 0-.28.11-.53.29-.71C3.34 8.78 7.46 7 12 7s8.66 1.78 11.71 4.67c.18.18.29.43.29.71 0 .28-.11.53-.29.71l-2.48 2.48c-.18.18-.43.29-.71.29-.27 0-.52-.11-.7-.28-.79-.73-1.68-1.36-2.66-1.85-.33-.16-.56-.51-.56-.9v-3.1C15.15 9.25 13.6 9 12 9z"/></svg>'
)

_VISION_CSS = """
.dlv {
  --c: #8a5a34; --m: #3f8a24; --v: #c9662c; --a: #d99a14; --r: #c7362b;
  --ink: #43291a; --mut: #6b4c36; --dim: #8b705a;
  --line: rgba(138, 90, 52, 0.3); --line2: #8a5a34;
  --mono: "JetBrains Mono", "SF Mono", "Cascadia Code", ui-monospace, Consolas, monospace;
  position: relative;
  font-family: inherit;
  color: var(--ink);
}
.dlv svg { width: 1.4rem; height: 1.4rem; fill: currentColor; display: block; }

/* ---- top bar ---- */
.dlv-topbar { display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.7rem; }
.dlv-peer { flex: 1; min-width: 0; }
.dlv-peer-name { display: block; font-size: 1.05rem; font-weight: 800; letter-spacing: -0.01em; color: var(--ink); }
.dlv-statusrow { display: flex; align-items: center; gap: 0.45rem; margin-top: 0.1rem; }
.dlv-face {
  width: 0.55rem; height: 0.55rem; border-radius: 50%; flex: none;
  background: var(--dim); transition: background 0.2s, box-shadow 0.2s;
}
.dlv-face.on { background: var(--m); box-shadow: 0 0 10px var(--m); }
.dlv-status { font-size: 0.82rem; color: var(--mut); min-height: 1.2em; }
.dlv-voicepath { font-size: 0.72rem; color: var(--dim); border: 1px solid var(--line); border-radius: 999px; padding: 0.1rem 0.55rem; white-space: nowrap; }
.dlv-voicepath.local { color: var(--m); border-color: rgba(16,185,129,0.4); }
.dlv-livechip {
  display: inline-flex; align-items: center; gap: 0.45rem;
  padding: 0.28rem 0.7rem; border: 1px solid var(--line2); border-radius: 999px;
  font-family: var(--mono); font-size: 0.66rem; letter-spacing: 0.14em; color: var(--c);
  background: rgba(37, 99, 255, 0.07);
}
.dlv-livechip i { width: 0.42rem; height: 0.42rem; border-radius: 50%; background: var(--r); box-shadow: 0 0 8px var(--r); animation: dlv-blink 1.4s ease-in-out infinite; }
@keyframes dlv-blink { 50% { opacity: 0.25; } }
.dlv-livechip.off { color: var(--dim); border-color: var(--line); background: transparent; }
.dlv-livechip.off i { background: var(--dim); box-shadow: none; animation: none; }
.dlv-timer {
  font-family: var(--mono); font-size: 0.9rem; font-weight: 700; color: var(--ink);
  padding: 0.2rem 0.65rem; border-radius: 0.55rem;
  background: #ffffff; border: 1px solid var(--line2);
  font-variant-numeric: tabular-nums;
}
.dlv-timer[hidden] { display: none; }

/* ---- two panels (desktop) ---- */
.dlv-panels { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0.8rem; align-items: stretch; }
.dlv.voice .dlv-panels { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }
.dlv-panel {
  display: flex; flex-direction: column; gap: 0.6rem;
  padding: 0.7rem; border: 1px solid var(--line); border-radius: 1.1rem;
  background: linear-gradient(160deg, rgba(255, 255, 255, 0.96), rgba(238, 245, 255, 0.94));
  box-shadow: 0 10px 30px rgba(37, 99, 255, 0.10), inset 0 1px 0 #fff;
  min-width: 0;
}
.dlv-panel-h {
  display: flex; align-items: center; justify-content: space-between;
  font-family: var(--mono); font-size: 0.64rem; letter-spacing: 0.18em; color: var(--c);
}
.dlv-fps { color: var(--dim); }
.dlv-lat { color: var(--dim); font-weight: 600; letter-spacing: 0.04em; }
.dlv-lat.ok { color: #12b76a; }
.dlv-lat.slow { color: #f79009; }
.dlv-lat:empty { display: none; }
.dlv-tile {
  position: relative; overflow: hidden; border-radius: 0.8rem;
  aspect-ratio: 16 / 10; background: #dfe8f7; border: 1px solid var(--line2);
}
@media (min-width: 761px) {
  .dlv-self-tile { aspect-ratio: auto; height: clamp(160px, calc(100dvh - 540px), 470px); }
}
.dlv-avatar-tile { flex: 1; aspect-ratio: auto; min-height: 11rem; }
.dlv-avatar-tile {
  background:
    radial-gradient(ellipse at 28% 18%, rgba(6, 182, 212, 0.32) 0, transparent 55%),
    radial-gradient(ellipse at 85% 85%, rgba(124, 92, 255, 0.30) 0, transparent 60%),
    linear-gradient(160deg, #dbe9ff, #eef3ff);
}
.dlv-avatar { position: absolute; inset: 0; }
.dlv-avatar-canvas { width: 100%; height: 100%; display: block; }
.dlv-avatar-fallback { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }
.dlv-avatar-fallback[hidden] { display: none; }
.dlv-avatar-fallback span {
  width: 34%; aspect-ratio: 1; max-width: 9rem; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #2563ff, #7c5cff); color: #fff;
  font-size: 3rem; font-weight: 800;
}
.dlv.speaking .dlv-avatar-fallback span { animation: dlv-pulse 1.1s infinite; }
@keyframes dlv-pulse { 0% { box-shadow: 0 0 0 0 rgba(37, 99, 255, 0.45); } 100% { box-shadow: 0 0 0 1.6rem rgba(37, 99, 255, 0); } }

/* camera tile: video + tracking canvas */
.dlv-video { width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); display: block; background: #dfe8f7; }
.dlv-mesh { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.dlv-self-tile::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background:
    linear-gradient(rgba(37, 99, 255, 0.08) 1px, transparent 1px) 0 0 / 100% 22px,
    radial-gradient(ellipse at center, transparent 60%, rgba(11, 27, 51, 0.28));
}
.dlv:not(.running) .dlv-self-tile::before {
  content: attr(data-standby); position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.22em; color: var(--dim); z-index: 1;
}
.dlv-noface {
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
  padding: 0.35rem 0.8rem; border: 1px dashed var(--line2); border-radius: 0.5rem;
  font-family: var(--mono); font-size: 0.7rem; letter-spacing: 0.16em; color: var(--c);
  background: rgba(255, 255, 255, 0.88); pointer-events: none; display: none; z-index: 2;
  animation: dlv-blink 1.6s ease-in-out infinite;
}
.dlv.running .dlv-self-tile:not(.has-face) .dlv-noface { display: block; }
.dlv-cam-off {
  position: absolute; inset: 0; z-index: 3; display: flex; align-items: center; justify-content: center;
  background: #e3ecfa; color: var(--dim);
}
.dlv-cam-off[hidden] { display: none; }
.dlv-cam-off svg { width: 2rem; height: 2rem; }
.dlv-cam-off .ic-on { display: none; }
.dlv-cam-off .ic-off { display: block; }
.dlv-mutebadge {
  position: absolute; left: 0.45rem; top: 0.45rem; z-index: 3; width: 1.5rem; height: 1.5rem; border-radius: 50%;
  background: var(--r); color: #fff; display: flex; align-items: center; justify-content: center;
}
.dlv-mutebadge[hidden] { display: none; }
.dlv-mutebadge svg { width: 1rem; height: 1rem; }
.dlv-mutebadge .ic-on { display: none; }
.dlv-mutebadge .ic-off { display: block; }
.dlv.voice .dlv-self-tile { display: none; }
.dlv-self-overlay {
  position: absolute !important; top: 0.5rem; right: 0.5rem; z-index: 8;
  width: min(34%, 8.5rem) !important; height: auto !important; aspect-ratio: 3 / 4 !important;
  border-radius: 0.7rem !important; box-shadow: 0 6px 18px rgba(11, 27, 51, 0.35);
}

/* voice strip */
.dlv-voice { padding: 0.55rem 0.65rem 0.45rem; border: 1px solid var(--line); border-radius: 0.8rem; background: rgba(255, 255, 255, 0.85); }
.dlv-voice-h {
  display: flex; align-items: center; gap: 0.6rem;
  font-family: var(--mono); font-size: 0.64rem; letter-spacing: 0.16em; color: var(--mut);
}
.dlv-vstate { margin-left: auto; padding: 0.08rem 0.5rem; border: 1px solid var(--line); border-radius: 999px; color: var(--c); }
.dlv-vstate.speak { color: #fff; background: var(--m); border-color: var(--m); box-shadow: 0 0 14px rgba(16, 185, 129, 0.45); }
.dlv-vstate.ai { color: #fff; background: var(--v); border-color: var(--v); }
.dlv-vstate.mute { color: var(--r); border-color: var(--r); }
.dlv-pause { color: var(--dim); font-variant-numeric: tabular-nums; }
.dlv-wave { display: block; width: 100%; height: 2.6rem; margin-top: 0.25rem; }

/* meters */
.dlv-meters { display: grid; grid-template-columns: 1fr 1fr; gap: 0.35rem 0.9rem; }
.dlv-m { display: grid; grid-template-columns: 3.1rem 1fr 3rem; align-items: center; gap: 0.45rem; font-family: var(--mono); font-size: 0.64rem; }
.dlv-m span { letter-spacing: 0.12em; color: var(--mut); }
.dlv-m em { position: relative; height: 0.34rem; border-radius: 999px; background: rgba(37, 99, 255, 0.10); overflow: hidden; }
.dlv-m em::after { content: ""; position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: rgba(11,27,51,0.28); display: none; }
.dlv-m[data-c] em::after { display: block; }
.dlv-m i { position: absolute; top: 0; bottom: 0; left: 0; width: 0; border-radius: 999px; background: linear-gradient(90deg, var(--c), var(--m)); transition: width 0.12s linear, left 0.12s linear; }
.dlv-m b { text-align: right; color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; }
.dlv.voice .dlv-meters { display: none; }

/* subtitles (inside companion panel) */
.dlv-caption {
  position: absolute; z-index: 4; left: 50%; bottom: 0.6rem; transform: translateX(-50%);
  width: min(92%, 30rem); padding: 0.4rem 0.8rem; border-radius: 0.7rem;
  background: rgba(11, 27, 51, 0.82); border: 1px solid var(--line);
  color: #fff; text-align: center; font-size: 0.95rem; font-weight: 600; line-height: 1.45;
  backdrop-filter: blur(6px);
}
.dlv-caption:empty { display: none; }
.dlv-done {
  position: absolute; z-index: 6; inset: 0; display: flex; align-items: center; justify-content: center;
  padding: 1rem; text-align: center; color: var(--ink); font-size: 1.05rem; font-weight: 700; line-height: 1.5;
  background: rgba(245, 249, 255, 0.82); backdrop-filter: blur(3px); pointer-events: none;
}
.dlv-done[hidden] { display: none; }

/* ---- control bar ---- */
.dlv-controlbar {
  position: sticky; bottom: 0.4rem; z-index: 12;
  display: flex; align-items: flex-start; justify-content: center; gap: 1rem;
  width: fit-content; margin: 0.85rem auto 0; padding: 0.6rem 1.2rem 0.45rem;
  border: 1px solid var(--line2); border-radius: 1.6rem;
  background: rgba(255, 255, 255, 0.94); backdrop-filter: blur(10px);
  box-shadow: 0 14px 40px rgba(37, 99, 255, 0.18);
}
.dlv-ctl[hidden], .dlv-tile[hidden] { display: none; }
.dlv-ctl { display: flex; flex-direction: column; align-items: center; gap: 0.25rem; width: 4rem; }
.dlv-ctl-lbl { color: var(--mut); font-size: 0.7rem; font-weight: 600; text-align: center; line-height: 1.15; min-height: 1.6em; }
.dlv-round {
  position: relative; width: 3rem; height: 3rem; border: 1px solid var(--line2); border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  background: rgba(37, 99, 255, 0.07); color: var(--c); cursor: pointer; padding: 0;
  transition: transform 0.12s, background 0.15s, box-shadow 0.15s;
}
.dlv-mic { box-shadow: 0 0 0 calc(var(--lvl, 0) * 0.5rem) rgba(16, 185, 129, 0.35); }
.dlv-round:hover:not(:disabled) { background: rgba(37, 99, 255, 0.14); transform: scale(1.06); box-shadow: 0 6px 20px rgba(37, 99, 255, 0.28); }
.dlv-round:active:not(:disabled) { transform: scale(0.94); }
.dlv-round:disabled { opacity: 0.35; cursor: default; }
.dlv-round .ic-off { display: none; }
.dlv-round.off { background: #0b1b33; color: #fff; border-color: #0b1b33; }
.dlv-round.off .ic-on { display: none; }
.dlv-round.off .ic-off { display: block; }
.dlv-start, .dlv-stop { width: 3.4rem; height: 3.4rem; border: none; }
.dlv-start { background: linear-gradient(135deg, #10b981, #06b6d4); color: #fff; }
.dlv-stop { background: var(--r); color: #fff; }
.dlv-start:hover:not(:disabled) { background: linear-gradient(135deg, #34d399, #22d3ee); }
.dlv-stop:hover:not(:disabled) { background: #f4677a; }
.dlv-start[hidden], .dlv-stop[hidden] { display: none; }
.dlv-round:focus-visible { outline: 2px solid var(--c); outline-offset: 2px; }

.dlv-progress { margin-top: 0.7rem; height: 0.25rem; border-radius: 999px; background: rgba(37, 99, 255, 0.10); overflow: hidden; }
.dlv-progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--c), var(--m)); transition: width 0.2s linear; }
.dlv.call .dlv-progress { display: none; }
.dlv.voice .dlv-face { display: none; }

.dlv-drawer-toggle { display: none; }

/* ---- below ---- */
.dlv-aux { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 0.6rem; margin-top: 0.5rem; }
.dlv-duration {
  font-size: 0.95rem; font-weight: 600; padding: 0.4rem 0.6rem; border: 1px solid var(--line2);
  border-radius: 0.7rem; background: #fff; color: var(--ink);
}
.dlv-duration[hidden] { display: none; }
.dlv-note { text-align: center; color: var(--mut); font-size: 0.82rem; }
.dlv-unmute {
  padding: 0.35rem 1rem; border: 1px solid var(--line2); border-radius: 999px;
  background: rgba(37, 99, 255, 0.07); color: var(--c); font-size: 0.82rem; font-weight: 700; cursor: pointer;
}
.dlv-unmute[hidden] { display: none; }
.dlv-error {
  margin-top: 0.6rem; padding: 0.7rem 0.9rem; border: 1px solid rgba(239, 68, 85, 0.4);
  border-left: 4px solid var(--r); border-radius: 0.8rem; background: rgba(239, 68, 85, 0.07);
  color: #7a1626; font-size: 0.92rem; font-weight: 600;
}
.dlv-error[hidden] { display: none; }


/* ---- short viewports / high browser zoom: tighten everything ---- */
@media (min-width: 761px) and (max-height: 820px) {
  .dlv-topbar { margin-bottom: 0.4rem; }
  .dlv-panel { gap: 0.4rem; padding: 0.5rem; }
  .dlv-wave { height: 1.2rem; }
  .dlv-voice { padding: 0.3rem 0.6rem 0.2rem; }
  .dlv-meters { gap: 0.15rem 0.9rem; }
  .dlv-ctl-lbl { display: none; }
  .dlv-ctl { width: 3.4rem; }
  .dlv-controlbar { margin-top: 0.4rem; padding: 0.35rem 1rem 0.3rem; gap: 0.7rem; }
  .dlv-round { width: 2.7rem; height: 2.7rem; }
  .dlv-start, .dlv-stop { width: 3rem; height: 3rem; }
  .dlv-note { display: none; }
  .dlv-aux { margin-top: 0.2rem; }
}
@media (min-width: 761px) and (max-height: 640px) {
  .dlv { min-height: 18rem; }
}
@media (min-width: 761px) and (max-height: 640px) {
  .dlv-meters { grid-template-columns: repeat(4, 1fr); gap: 0.1rem 0.8rem; }
  .dlv-m { grid-template-columns: auto 1fr; }
  .dlv-m em { display: none; }
}

/* ---- phones: analysis collapses into a bottom drawer ---- */
@media (max-width: 760px) {
  .dlv { overflow: hidden; }
  .dlv-controlbar { gap: 0.35rem; padding: 0.55rem 3.6rem 2.1rem 0.7rem; max-width: 100%; }
  .dlv-ctl { width: 3.5rem; }
  .dlv-panels { grid-template-columns: 1fr; }
  .dlv-avatar-tile { aspect-ratio: 4 / 5; flex: none; }
  .dlv-livechip { display: none; }
  .dlv-analysis {
    position: absolute; z-index: 20; left: 0; right: 0; bottom: 0;
    max-height: 68%; overflow-y: auto; padding-top: 2.6rem;
    border-radius: 1.2rem 1.2rem 0 0; border-bottom: none;
    background: rgba(250, 252, 255, 0.98); backdrop-filter: blur(14px);
    box-shadow: 0 -24px 60px rgba(30, 64, 140, 0.28);
    transform: translateY(104%); transition: transform 0.3s cubic-bezier(.2, .8, .2, 1);
  }
  .dlv.drawer-open .dlv-analysis { transform: none; }
  .dlv-drawer-toggle {
    display: flex; align-items: center; justify-content: center; gap: 0.45rem;
    position: absolute; z-index: 30; left: 50%; bottom: 0.4rem; transform: translateX(-50%);
    padding: 0.4rem 1rem; border: 1px solid var(--line2); border-radius: 999px;
    background: #ffffff; color: var(--c); cursor: pointer;
    font-family: var(--mono); font-size: 0.68rem; letter-spacing: 0.16em;
    box-shadow: 0 8px 24px rgba(37, 99, 255, 0.28);
    transition: bottom 0.3s;
  }
  .dlv.drawer-open .dlv-drawer-toggle { bottom: calc(68% - 2.2rem); }
  .dlv-drawer-toggle::before { content: "▲"; font-size: 0.55rem; }
  .dlv.drawer-open .dlv-drawer-toggle::before { content: "▼"; }
  .dlv { padding-bottom: 2.8rem; }
}
@media (prefers-reduced-motion: reduce) {
  .dlv-round, .dlv-analysis, .dlv-drawer-toggle { transition: none; }
  .dlv.speaking .dlv-avatar-fallback span, .dlv-livechip i, .dlv-noface { animation: none; }
}

/* ---- game skin: a big companion, a small self view, large round keys.
        Technical read-outs stay in the DOM but are not shown. ---- */
.dlv-panel-h, .dlv-meters, .dlv-mesh, .dlv-pause { display: none; }
/* developer mode: bring the technical read-outs back. The meters stay
   hidden in voice-only calls — there is no camera to measure. */
.dlv.dev .dlv-panel-h { display: flex; }
.dlv.dev:not(.voice) .dlv-meters { display: grid; }
.dlv.dev .dlv-mesh { display: block; }
.dlv.dev .dlv-voicepath, .dlv.dev .dlv-pause { display: inline; }
.dlv-expr { display: none; margin-top: 0.3rem; font-family: var(--mono); font-size: 0.62rem; letter-spacing: 0.08em; color: var(--mut); }
.dlv.dev:not(.voice) .dlv-expr.on { display: block; }
.dlv-peer-name { font-size: 1.6rem; }
.dlv-status { font-size: 1.1rem; }
.dlv-livechip { font-family: inherit; font-size: 0.9rem; letter-spacing: 0; background: #fffdf6; }
.dlv-timer { font-family: inherit; font-size: 1.2rem; }
.dlv-panel { background: #fffdf6; border: 3px solid var(--c); border-radius: 24px; box-shadow: none; }
.dlv-tile { border: 3px solid var(--c); border-radius: 18px; background: #c9ebee; }
.dlv-avatar-tile { background: #a7dcec url("app/static/ui/yard.svg") center bottom / cover; }
.dlv-self-tile::after { display: none; }
.dlv-self-tile.has-face { border-color: var(--m); }
.dlv:not(.running) .dlv-self-tile::before, .dlv-noface { font-family: inherit; font-size: 1rem; letter-spacing: 0; }
.dlv-voice { background: #fff8e4; }
.dlv-voice-h { font-family: inherit; font-size: 1rem; letter-spacing: 0; }
.dlv-caption { font-size: 1.35rem; background: #fffdf6; color: var(--ink); border: 3px solid var(--c); border-radius: 20px; }
.dlv-controlbar { background: #fffdf6; border: 3px solid var(--c); box-shadow: 0 6px 0 rgba(106, 66, 34, 0.4); }
.dlv-ctl { width: 5.4rem; }
.dlv-ctl-lbl { display: block; font-size: 0.95rem; color: var(--ink); }
.dlv-round { width: 4rem; height: 4rem; background: #ffcb47; color: var(--ink); border: 3px solid #d99a14; box-shadow: 0 4px 0 #d99a14; }
.dlv-mic { box-shadow: 0 4px 0 #d99a14, 0 0 0 calc(var(--lvl, 0) * 0.5rem) rgba(63, 138, 36, 0.35); }
.dlv-round:hover:not(:disabled) { background: #ffd666; box-shadow: 0 4px 0 #d99a14; }
.dlv-round svg { width: 1.9rem; height: 1.9rem; }
.dlv-round.off { background: #6b4c36; border-color: #43291a; }
.dlv-start, .dlv-start:hover:not(:disabled) { width: 4.4rem; height: 4.4rem; background: #3f8a24; color: #fff; border: 3px solid #2a6115; box-shadow: 0 4px 0 #2a6115; }
.dlv-stop, .dlv-stop:hover:not(:disabled) { width: 4.4rem; height: 4.4rem; background: #c7362b; color: #fff; border: 3px solid #8c1f17; box-shadow: 0 4px 0 #8c1f17; }
.dlv-drawer-toggle { font-family: inherit; font-size: 1rem; letter-spacing: 0; }
.dlv-note, .dlv-error { font-size: 1rem; }
.dlv-avatar-fallback span { width: 46%; max-width: 14rem; font-size: 0; background: #a7dcec url("app/static/ui/xiaoban-face.webp") center / cover; border: 5px solid #8a5a34; }
.dlv-video, .dlv-cam-off { background: #c9ebee; }
@media (max-width: 760px) {
  .dlv-controlbar { width: auto; gap: 0.2rem; padding: 0.5rem 0.3rem 0.4rem; }
  .dlv-ctl { width: 4.1rem; }
  .dlv-ctl-lbl { font-size: 0.85rem; }
  .dlv-round, .dlv-start, .dlv-start:hover:not(:disabled), .dlv-stop, .dlv-stop:hover:not(:disabled) { width: 3.3rem; height: 3.3rem; }
}
@media (min-width: 761px) {
  /* Adaptive frame: the component renders inline (shadow DOM), so dvh is
     the real viewport. The root takes the window height minus the page
     margin (~150px) and the dialog chrome; the stage flexes to fill what
     remains after the top bar and control bar — no fixed tile heights, no
     dead space, no cut-off controls at any window size. */
  .dlv { display: flex; flex-direction: column; height: calc(100dvh - 240px); min-height: 24rem; }
  .dlv-panels { flex: 1; min-height: 10rem; grid-template-columns: minmax(0, 2.2fr) minmax(0, 1fr); }
  .dlv.voice .dlv-panels { grid-template-columns: minmax(0, 1fr); }
  .dlv.voice .dlv-analysis { max-width: 46rem; margin: 0 auto; width: 100%; }
  .dlv-panel { display: flex; flex-direction: column; min-height: 0; }
  .dlv-analysis { justify-content: flex-end; }
  .dlv-avatar-tile { flex: 1; height: auto; min-height: 8rem; aspect-ratio: auto; }
  .dlv-self-tile { flex: 1 1 auto; height: auto; min-height: 5rem; aspect-ratio: auto; }
  .dlv-analysis .dlv-voice, .dlv-analysis .dlv-meters, .dlv-analysis .dlv-expr { flex: none; }
  .dlv-ctl-lbl { display: block; }
}
"""


def _meter(key: str, label: str, centered: bool = False) -> str:
    c = " data-c" if centered else ""
    return (
        f'<div class="dlv-m" data-k="{key}"{c}><span>{label}</span>'
        f"<em><i></i></em><b>--</b></div>"
    )


_METERS = "".join(
    (
        _meter("jaw", "JAW"),
        _meter("blink", "BLINK"),
        _meter("smile", "SMILE"),
        _meter("brow", "BROW"),
        _meter("pitch", "PITCH", True),
        _meter("yaw", "YAW", True),
        _meter("roll", "ROLL", True),
        _meter("gaze", "GAZE", True),
    )
)

_VISION_HTML = f"""
<div class="dlv">
  <div class="dlv-topbar">
    <div class="dlv-peer">
      <span class="dlv-peer-name"></span>
      <span class="dlv-statusrow">
        <span class="dlv-face"></span>
        <span class="dlv-status"></span>
        <span class="dlv-voicepath" hidden></span>
      </span>
    </div>
    <div class="dlv-livechip"><i></i>LIVE · ON-DEVICE</div>
    <div class="dlv-timer" hidden>00:00</div>
  </div>
  <div class="dlv-panels">
    <section class="dlv-panel dlv-companion">
      <div class="dlv-panel-h"><span>COMPANION</span></div>
      <div class="dlv-tile dlv-avatar-tile">
        <div class="dlv-avatar"></div>
        <div class="dlv-avatar-fallback"><span>伴</span></div>
        <div class="dlv-caption"></div>
        <div class="dlv-done" hidden></div>
      </div>
    </section>
    <section class="dlv-panel dlv-analysis">
      <div class="dlv-panel-h"><span>YOUR LIVE ANALYSIS</span><span class="dlv-lat"></span><span class="dlv-fps">-- FPS</span></div>
      <div class="dlv-tile dlv-self-tile">
        <video class="dlv-video" autoplay muted playsinline></video>
        <canvas class="dlv-mesh"></canvas>
        <div class="dlv-noface">SEARCHING FACE…</div>
        <div class="dlv-cam-off" hidden>{_ICON_CAM}</div>
        <span class="dlv-mutebadge" hidden>{_ICON_MIC}</span>
      </div>
      <div class="dlv-voice">
        <div class="dlv-voice-h"><span>VOICE</span><span class="dlv-pause"></span><span class="dlv-vstate">IDLE</span></div>
        <canvas class="dlv-wave"></canvas>
      </div>
      <div class="dlv-meters">{_METERS}</div>
      <div class="dlv-expr" aria-live="off"></div>
    </section>
  </div>
  <div class="dlv-controlbar">
    <div class="dlv-ctl">
      <button type="button" class="dlv-round dlv-mic" disabled>{_ICON_MIC}</button>
      <span class="dlv-ctl-lbl dlv-mic-lbl"></span>
    </div>
    <div class="dlv-ctl">
      <button type="button" class="dlv-round dlv-cam" disabled>{_ICON_CAM}</button>
      <span class="dlv-ctl-lbl dlv-cam-lbl"></span>
    </div>
    <div class="dlv-ctl">
      <button type="button" class="dlv-round dlv-spk" disabled>{_ICON_SPK}</button>
      <span class="dlv-ctl-lbl dlv-spk-lbl"></span>
    </div>
    <div class="dlv-ctl">
      <button type="button" class="dlv-round dlv-start">{_ICON_CALL}</button>
      <button type="button" class="dlv-round dlv-stop" hidden>{_ICON_HANGUP}</button>
      <span class="dlv-ctl-lbl dlv-end-lbl"></span>
    </div>
  </div>
  <div class="dlv-progress"><div class="dlv-progress-fill"></div></div>
  <div class="dlv-aux">
    <select class="dlv-duration" aria-label="duration">
      <option value="15">15 s</option>
      <option value="30" selected>30 s</option>
      <option value="60">60 s</option>
    </select>
    <span class="dlv-note"></span>
    <button type="button" class="dlv-unmute" hidden></button>
  </div>
  <div class="dlv-error" hidden></div>
  <button type="button" class="dlv-drawer-toggle">ANALYSIS</button>
</div>
"""


def _component_strings() -> dict[str, str]:
    from modules.i18n import tr

    return {
        "start": tr("mm_start"),
        "stop": tr("mm_stop"),
        "loading_model": tr("mm_loading_model"),
        "requesting_media": tr("mm_requesting_media"),
        "requesting_media_voice": tr("mm_requesting_media_voice"),
        "privacy_note": tr("mm_privacy_note"),
        "done_hint": tr("mm_done_hint"),
        "capturing": tr("mm_capturing"),
        "idle_hint": tr("mm_idle_hint"),
        "enable_sound": tr("mm_enable_sound"),
        "error_insecure": tr("mm_error_insecure"),
        "error_permission": tr("mm_error_permission"),
        "error_no_device": tr("mm_error_no_device"),
        "error_generic": tr("mm_error_generic"),
        "call_start": tr("call_start"),
        "call_end": tr("call_end"),
        "call_listening": tr("call_listening"),
        "call_waiting": tr("call_waiting"),
        "call_speaking": tr("call_speaking"),
        "call_muted_hint": tr("call_muted_hint"),
        "call_queued": tr("call_queued"),
        "call_not_heard": tr("call_not_heard"),
        "call_turn_failed": tr("call_turn_failed"),
        "cloud_asr_needed": tr("cloud_asr_needed"),
        "call_error": tr("call_error"),
        "call_peer_name": tr("call_peer_name"),
        "call_connecting": tr("call_connecting"),
        "call_hangup": tr("call_hangup"),
        "call_mic_on": tr("call_mic_on"),
        "call_mic_off": tr("call_mic_off"),
        "call_cam_on": tr("call_cam_on"),
        "call_cam_off": tr("call_cam_off"),
        "call_spk_on": tr("call_spk_on"),
        "call_spk_off": tr("call_spk_off"),
        "call_ended": tr("call_ended"),
        "call_swap": tr("call_swap"),
        "vlbl_companion": tr("vlbl_companion"),
        "vlbl_analysis": tr("vlbl_analysis"),
        "vlbl_searching": tr("vlbl_searching"),
        "vlbl_voice": tr("vlbl_voice"),
        "vlbl_drawer": tr("vlbl_drawer"),
        "vlbl_live": tr("vlbl_live"),
        "vlbl_notlive": tr("vlbl_notlive"),
        "vp_cloud": tr("vp_cloud"),
        "vp_local": tr("vp_local"),
        "vp_loading": tr("vp_loading"),
        "vlbl_standby": tr("vlbl_standby"),
        "vlbl_idle": tr("vlbl_idle"),
        "vlbl_listening": tr("vlbl_listening"),
        "vlbl_muted": tr("vlbl_muted"),
        "vlbl_you_speaking": tr("vlbl_you_speaking"),
        "vlbl_pause": tr("vlbl_pause"),
        "vlbl_jaw": tr("vlbl_jaw"),
        "vlbl_blink": tr("vlbl_blink"),
        "vlbl_smile": tr("vlbl_smile"),
        "vlbl_brow": tr("vlbl_brow"),
        "vlbl_pitch": tr("vlbl_pitch"),
        "vlbl_yaw": tr("vlbl_yaw"),
        "vlbl_roll": tr("vlbl_roll"),
        "vlbl_gaze": tr("vlbl_gaze"),
        "vlbl_expr_smile": tr("vlbl_expr_smile"),
        "vlbl_expr_blink": tr("vlbl_expr_blink"),
        "vlbl_expr_none": tr("vlbl_expr_none"),
    }


def _avatar_base() -> str:
    """App-relative path of the ``static/`` folder (avatar model + bundle).

    Deliberately *relative* — the component resolves it against its own
    document URL, which keeps it correct at the local root (``/``), under a
    self-hosted ``baseUrlPath`` and under Streamlit Community Cloud's
    ``/~/+/`` mount prefix. A root-absolute ``/app/static`` path bypasses the
    mount prefix on Community Cloud and hits an auth redirect there.
    """
    return "app/static"


def mount_vision_observer(
    *,
    autostart: bool = False,
    key: str = "dyadlink_vision_observer",
    mode: str = "observe",
    call_reply: dict | None = None,
    video: bool = True,
    personal_change_enabled: bool = False,
    dev_mode: bool = False,
    slow_speech: bool = False,
    cloud_asr_consent: bool = False,
):
    """Mount the observation component and return its ``ComponentResult``.

    ``autostart=True`` begins camera+mic capture as soon as the component
    mounts (used by the chat-page camera dialog). ``mode="call"`` enables
    the conversational loop: finished utterances are emitted as
    ``utterance`` state and replies arrive through ``data.call_reply``.
    ``on_result_change``/``on_utterance_change`` keep both attributes
    present on the result. ``video=False`` makes a voice-only call: no camera
    or face model, the avatar is the only picture.
    """
    return vision_observer(
        key=key,
        data={
            "strings": _component_strings(),
            "modelUrl": "",
            "autostart": autostart,
            "mode": mode,
            "call_reply": call_reply,
            "avatarBase": _avatar_base(),
            "video": video,
            "personalChangeEnabled": bool(personal_change_enabled),
            "slowSpeech": bool(slow_speech),
            "cloudAsrConsent": bool(cloud_asr_consent),
            "devMode": bool(dev_mode),
        },
        width="stretch",
        height="content",
        on_result_change=lambda: None,
        on_utterance_change=lambda: None,
        on_spec_utterance_change=lambda: None,
        on_reply_ping_change=lambda: None,
    )


def _load_js() -> str:
    # avatar.js declares plain functions and is prepended to the component
    # module so main.js can use createAvatar()/loadThree().
    return "\n".join(
        (_JS_DIR / name).read_text(encoding="utf-8")
        for name in ("avatar.js", "main.js")
    )


vision_observer = _v2_component(
    name="dyadlink_vision_observer",
    html=_VISION_HTML,
    css=_VISION_CSS,
    js=_load_js(),
    isolate_styles=True,
)
