"""DyadLink "companion yard" design system: a cosy, game-like, large-type UI.

One stylesheet for the whole app. Visual rules: the companion lives in an
illustrated yard, content sits on cream boards with thick wooden outlines, and
everything tappable is a big raised button that sinks when pressed.
"""

GLOBAL_CSS = """
@font-face { font-family: "BZRound"; font-weight: 100 600; font-display: swap; src: url("app/static/ui/round-ui.woff2") format("woff2"); }
@font-face { font-family: "BZRound"; font-weight: 601 900; font-display: swap; src: url("app/static/ui/round-ui-bold.woff2") format("woff2"); }
@font-face { font-family: "BZRoundSC"; font-display: swap; src: url("app/static/ui/round-sc.woff2") format("woff2"); }
@font-face { font-family: "BZRoundTC"; font-display: swap; src: url("app/static/ui/round-tc.woff2") format("woff2"); }

:root {
  color-scheme: light;
  --ink: #43291a;
  --muted: #6b4c36;
  --cream: #fff8e4;
  --paper: #fffdf6;
  --wood: #8a5a34;
  --leaf: #3f8a24;
  --leaf-lip: #2a6115;
  --sun: #ffcb47;
  --sun-lip: #d99a14;
  --sky: #a7dcec;
  --red: #c7362b;
  --edge: 3px solid var(--wood);
  --lip: 0 6px 0 rgba(106, 66, 34, 0.45);
  --font-ui: "BZRound", "BZRoundSC", "BZRoundTC", "PingFang SC", "Microsoft YaHei",
    "Noto Sans CJK SC", system-ui, sans-serif;
  --drawer-w: min(600px, 94vw);
}

/* ---------- canvas ---------- */
body { background: var(--sky) url("app/static/ui/yard.svg") center bottom / cover no-repeat fixed; }
#yard3d-canvas { position: fixed; inset: 0; z-index: -1; pointer-events: none; }
.stApp { background: transparent; }
.stApp, .stApp button, .stApp input, .stApp textarea, .stApp [data-testid="stMarkdownContainer"] {
  font-family: var(--font-ui) !important;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp small { color: var(--ink); }
.stApp p, .stApp li, .stApp label p { font-size: 1.15rem; line-height: 1.65; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
.stApp [data-testid="stCaptionContainer"] p { font-size: 1rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); font-weight: 800; letter-spacing: 0; }
.stApp a { color: #1f6d8c; }
.stApp hr { border-color: rgba(138, 90, 52, 0.35) !important; }

/* content sits on a cream board; the empty home screen shows the open yard */
.stMainBlockContainer {
  max-width: 900px;
  margin: 6rem auto 1rem;
  padding: 1.6rem 1.8rem 2rem;
  background: var(--cream);
  border: 4px solid var(--wood);
  border-radius: 32px;
  box-shadow: 0 10px 0 rgba(106, 66, 34, 0.35);
}
.stMainBlockContainer:has(.st-key-yard) {
  max-width: 1040px;
  background: transparent; border-color: transparent; box-shadow: none;
  padding-top: 0;
}
.stMainBlockContainer:has(.st-key-consent_panel) { margin-top: 2rem; }

/* ---------- chrome ---------- */
[data-testid="stDecoration"], [data-testid="stMainMenu"], [data-testid="stToolbarActions"],
footer, .stDeployButton { display: none !important; }
header[data-testid="stHeader"] { height: 5.2rem; background: transparent !important; border-bottom: none; }
[data-testid="stToolbar"] { background: transparent !important; }
button[data-testid="stExpandSidebarButton"] {
  position: fixed !important; top: 0.7rem; left: 0.8rem; z-index: 999991;
  width: auto !important; height: auto !important; min-height: 3.2rem;
  padding: 0.4rem 1.2rem !important;
  background: var(--paper) !important; border: var(--edge) !important;
  border-radius: 999px !important; box-shadow: var(--lip);
}
button[data-testid="stExpandSidebarButton"] > * { display: none !important; }
button[data-testid="stExpandSidebarButton"]::after { font: 800 1.15rem var(--font-ui); color: var(--ink); }
[data-testid="stSidebarCollapseButton"] button { color: var(--ink) !important; transform: scale(1.4); }
.brandline { display: none !important; }

/* ---------- top dock (page switcher) ---------- */
.st-key-dock {
  position: fixed !important; z-index: 999990; top: 0.7rem; left: 50%;
  transform: translateX(-50%);
  width: max-content !important; max-width: calc(100vw - 17rem);
  flex-wrap: nowrap !important; gap: 0.5rem !important;
  background: var(--cream); border: var(--edge); border-radius: 999px;
  padding: 0.35rem 0.45rem; box-shadow: var(--lip);
}
.st-key-dock > div { width: auto !important; }
.st-key-dock a {
  min-height: 3.2rem; padding: 0.3rem 1.2rem; justify-content: center;
  background: var(--paper); border: var(--edge); border-radius: 999px; box-shadow: var(--lip);
}
.st-key-dock a p { font-size: 1.2rem !important; font-weight: 800; white-space: nowrap; }
.st-key-dock a:active { transform: translateY(4px); box-shadow: none; }
.st-key-dock .st-key-dock_here a { background: var(--sun); }

/* ---------- sidebar = the settings drawer ---------- */
section[data-testid="stSidebar"] { background: var(--cream); border-right: 4px solid var(--wood); z-index: 999991; }
section[data-testid="stSidebar"] .sidebar-section-label {
  font-size: 1.15rem; font-weight: 800; margin: 0.4rem 0 0.25rem;
}

/* ---------- buttons ---------- */
.stApp .stButton button, .stApp .stDownloadButton button, .stApp [data-testid="stFormSubmitButton"] button {
  min-height: 3.2rem;
  padding: 0.5rem 1.3rem;
  border: var(--edge) !important;
  border-radius: 20px !important;
  background: var(--paper) !important;
  box-shadow: var(--lip);
  transition: transform 0.08s ease, box-shadow 0.08s ease;
}
.stApp .stButton button p, .stApp .stDownloadButton button p, .stApp [data-testid="stFormSubmitButton"] button p {
  font-size: 1.2rem; font-weight: 800;
}
.stApp button[kind="primary"], .stApp button[kind="primaryFormSubmit"] {
  background: var(--leaf) !important; border-color: var(--leaf-lip) !important;
  box-shadow: 0 6px 0 var(--leaf-lip) !important;
}
.stApp button[kind="primary"] *, .stApp button[kind="primaryFormSubmit"] * { color: #fff !important; }
.stApp .stButton button:hover:not(:disabled), .stApp .stDownloadButton button:hover:not(:disabled), .stApp [data-testid="stFormSubmitButton"] button:hover:not(:disabled) { filter: brightness(1.05); transform: translateY(-2px); }
div[data-testid="stChatMessage"] { animation: bz-pop-in 0.4s cubic-bezier(.2, 1.3, .4, 1) backwards; }
.st-key-dock a { transition: transform 0.1s ease, box-shadow 0.1s ease, background 0.15s ease; }
.st-key-dock a:hover { transform: translateY(-2px); }
@keyframes bz-wiggle { 0%, 100% { transform: rotate(0); } 25% { transform: rotate(-2.5deg); } 75% { transform: rotate(2.5deg); } }
.st-key-topic_card .stButton button:hover:not(:disabled) { animation: bz-wiggle 0.3s ease-in-out 2; }
.stApp .stButton button:active:not(:disabled), .stApp [data-testid="stFormSubmitButton"] button:active:not(:disabled) {
  transform: translateY(5px); box-shadow: 0 1px 0 rgba(106, 66, 34, 0.45) !important;
}
.stApp button:disabled { opacity: 0.55; }
:focus-visible { outline: 4px solid #1f6d8c !important; outline-offset: 3px !important; }

/* ---------- inputs and containers ---------- */
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="textarea"] {
  background: var(--paper) !important; border-color: var(--wood) !important; border-radius: 14px !important;
}
div[data-testid="stExpander"] details, div[data-testid="stAlertContainer"], div[data-testid="stMetric"] {
  background: var(--paper); border: var(--edge); border-radius: 18px;
}
div[data-testid="stExpander"] summary { min-height: 3rem; }
div[data-testid="stMetric"] { padding: 0.9rem 1rem; }
div[data-testid="stDialog"] div[role="dialog"] {
  background: var(--cream) !important; border: 4px solid var(--wood); border-radius: 28px;
  width: min(1200px, 97vw) !important; max-width: none !important;
  max-height: 94dvh !important; overflow-y: auto !important;
}
div[data-testid="stPopoverBody"] {
  width: 20rem !important; min-width: 0; max-width: 94vw !important;
  background: var(--cream) !important; border: var(--edge) !important; border-radius: 22px !important;
}

/* Help "?" marks read as plain text, not buttons — the click target still
   opens the explanation popover, but nothing about it invites a "press". */
[class*="st-key-helpmark_"] {
  display: flex; justify-content: center; align-items: center;
}
[class*="st-key-helpmark_"] [data-testid="stPopover"] > div {
  display: flex; justify-content: center;
}
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"] {
  background: transparent !important;
  border: 2px solid currentColor !important;
  border-radius: 50% !important;
  box-shadow: none !important;
  outline: none !important;
  padding: 0 !important;
  margin: 0 !important;
  min-height: 1.9rem !important;
  height: 1.9rem !important;
  min-width: 1.9rem !important;
  width: 1.9rem !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  color: var(--ink) !important;
  opacity: 0.65;
  font-weight: 800 !important;
  font-size: 1rem !important;
  line-height: 1 !important;
}
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"]:hover,
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"]:focus,
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"]:focus-visible,
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"]:active {
  background: transparent !important;
  border: 2px solid currentColor !important;
  box-shadow: none !important;
  color: var(--ink) !important;
  opacity: 1;
}
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"] div[aria-hidden="true"] {
  display: none !important;
}
[class*="st-key-helpmark_"] button[data-testid="stPopoverButton"] p {
  margin: 0 !important; font-weight: 800; font-size: 1rem; line-height: 1;
}

/* ---------- home: the yard ---------- */
.bz-friendspace { display: block; margin: 0 auto; height: min(63vh, 34rem); }
@keyframes bz-bob { 50% { transform: translateY(-9px); } }
@keyframes bz-pop-in { from { transform: translateY(46px) scale(0.82); opacity: 0; } }
.bz-bubble { animation: bz-pop-in 0.5s cubic-bezier(.2, 1.5, .4, 1) 0.18s backwards; }
.st-key-hero_actions { animation: bz-pop-in 0.5s cubic-bezier(.2, 1.5, .4, 1) 0.34s backwards; }
.st-key-topic_card { animation: bz-pop-in 0.5s cubic-bezier(.2, 1.5, .4, 1) 0.5s backwards; }
.st-key-hero_video_cta button:not(:disabled):not(:active) { animation: bz-invite 2.6s ease-in-out 1.2s infinite; }
@keyframes bz-invite { 0%, 100% { transform: scale(1); } 6% { transform: scale(1.05) rotate(-1deg); } 12% { transform: scale(1.05) rotate(1deg); } 18% { transform: scale(1); } }
.st-key-hero_voice_cta button:not(:disabled), .st-key-hero_video_cta button:not(:disabled) { transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease; }
.st-key-hero_voice_cta button:hover:not(:disabled), .st-key-hero_video_cta button:hover:not(:disabled) { transform: translateY(-3px) scale(1.02); filter: brightness(1.06); }
.bz-bubble {
  position: relative; margin: 0 0 0.4rem; padding: 0.9rem 1.4rem;
  background: var(--paper); border: 4px solid var(--wood); border-radius: 30px; box-shadow: var(--lip);
}
.bz-bubble::before {
  content: ""; position: absolute; left: -15px; top: 55%; width: 22px; height: 22px;
  background: var(--paper); border-left: 4px solid var(--wood); border-bottom: 4px solid var(--wood);
  transform: rotate(45deg);
}
.bz-bubble h1 { margin: 0; padding: 0; font-size: clamp(1.6rem, 3.6vw, 2.5rem); line-height: 1.3; }
.bz-bubble p { margin: 0.4rem 0 0; font-size: 1.35rem; }
.st-key-hero_voice_cta button, .st-key-hero_video_cta button { min-height: 5rem !important; border-radius: 26px !important; padding-inline: 0.5rem; }
.st-key-hero_voice_cta button p, .st-key-hero_video_cta button p { font-size: 1.7rem !important; }
.stApp .st-key-hero_video_cta button { background: var(--sun) !important; border-color: var(--sun-lip) !important; box-shadow: 0 6px 0 var(--sun-lip) !important; }
.stApp .st-key-hero_video_cta button * { color: var(--ink) !important; }
.stApp .st-key-hero_voice_cta button { background: var(--leaf) !important; border-color: var(--leaf-lip) !important; box-shadow: 0 6px 0 var(--leaf-lip) !important; }
.stApp .st-key-hero_voice_cta button * { color: #fff !important; }
.st-key-hero_actions [data-testid="stCaptionContainer"], .bz-note { background: rgba(255, 253, 246, 0.94); border-radius: 14px; padding: 0.5rem 0.9rem; }
.stApp .bz-note { margin: 0.6rem 0 0; color: var(--muted); font-size: 0.95rem; line-height: 1.55; }
.st-key-topic_card h4 { padding: 0; }
.stApp [data-testid="stHeaderActionElements"] { display: none; }
.st-key-yard [data-testid="stVerticalBlock"] { gap: 0.7rem; }
.st-key-topic_card { background: var(--paper) !important; border: 4px solid var(--wood) !important; border-radius: 26px !important; box-shadow: var(--lip); }

/* ---------- text blocks ---------- */
.page-title { margin: 0 0 0.6rem; font-size: clamp(2rem, 4.4vw, 2.8rem); line-height: 1.25; text-align: center; }
.page-copy, .conversation-copy { color: var(--muted); font-size: 1.2rem; line-height: 1.7; }
.scope-guide-card, .history-entry { padding: 0.9rem 1.1rem; border: var(--edge); border-radius: 18px; background: var(--paper); line-height: 1.65; }
.crisis-card, .crisis-banner { padding: 1rem 1.2rem; border: 4px solid var(--red); border-radius: 18px; background: #fff0ec; color: #7a140e; font-size: 1.25rem; font-weight: 800; line-height: 1.65; }
.crisis-banner { margin-bottom: 1rem; }
.msg-highlight { padding: 0.6rem 0.8rem; border: 3px solid var(--sun-lip); border-radius: 14px; background: #fff0bd; }
.obs-flag { display: inline-block; padding: 0.2rem 0.7rem; border: 2px solid currentColor; border-radius: 999px; font-size: 0.95rem; }
.history-entry { display: flex; flex-direction: column; gap: 0.2rem; margin: 0.45rem 0; }
.history-entry .history-meta { color: var(--muted); font-size: 0.95rem; }
.history-entry .history-text { font-size: 1.2rem; white-space: pre-wrap; word-break: break-word; }
.history-entry.history-user { background: #e3f4d6; border-color: var(--leaf); }

/* ---------- chat: game dialogue boxes ---------- */
div[data-testid="stChatMessage"] { margin: 0.6rem 0; padding: 0.9rem 1.1rem; background: var(--paper); border: var(--edge); border-radius: 24px; box-shadow: 0 4px 0 rgba(106, 66, 34, 0.3); }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: #e3f4d6; border-color: var(--leaf); }
div[data-testid="stChatMessage"] img { width: 3.6rem !important; height: 3.6rem !important; border-radius: 50%; border: 3px solid var(--wood); }
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { font-size: 1.3rem; }
div[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p { font-size: 0.9rem; }

/* bottom bar: [ chat input ..... (视频) (语音) ] */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stBottom"] > div { background: #569a3b !important; border-top: var(--edge); }
[data-testid="stBottomBlockContainer"] { padding-top: 0.8rem !important; padding-bottom: 1.2rem !important; background: transparent !important; }
[data-testid="stBottomBlockContainer"] { max-width: 900px; }
[data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] { display: flex !important; flex-direction: row !important; align-items: flex-end !important; gap: 0.6rem !important; flex-wrap: nowrap !important; }
[data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-video_call_btn), [data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-voice_call_btn) { flex: 0 0 auto !important; width: auto !important; }
[data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has([data-testid="stChatInput"]) { flex: 1 1 auto !important; min-width: 0 !important; width: auto !important; }
div[data-testid="stChatInput"] > div { background: var(--paper) !important; border: var(--edge) !important; border-radius: 26px !important; box-shadow: var(--lip); }
div[data-testid="stChatInput"] div { background-color: transparent; }
div[data-testid="stChatInput"] textarea { color: var(--ink) !important; font-size: 1.25rem !important; }
div[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; }
.st-key-video_call_btn .stButton button, .st-key-voice_call_btn .stButton button { height: 3.8rem !important; min-height: 3.8rem !important; padding: 0 1.15rem !important; border-radius: 24px !important; font-weight: 700; }
.st-key-video_call_btn .stButton button { background: var(--sun) !important; border: 3px solid var(--sun-lip) !important; box-shadow: 0 5px 0 var(--sun-lip); color: var(--ink) !important; }
.st-key-voice_call_btn .stButton button { background: var(--leaf) !important; border: 3px solid var(--leaf-lip, #2a6115) !important; box-shadow: 0 5px 0 var(--leaf-lip, #2a6115); color: #fff !important; }
.st-key-video_call_btn .stButton button p, .st-key-voice_call_btn .stButton button p { font-size: 1.25rem !important; }
.st-key-video_call_btn .stButton button:active, .st-key-voice_call_btn .stButton button:active { transform: translateY(4px); box-shadow: 0 1px 0 rgba(0, 0, 0, 0.2); }
@media (max-width: 760px) {
  .st-key-video_call_btn .stButton button, .st-key-voice_call_btn .stButton button { padding: 0 0.55rem !important; height: 3.4rem !important; min-height: 3.4rem !important; }
  .st-key-video_call_btn .stButton button p, .st-key-voice_call_btn .stButton button p { font-size: 1rem !important; }
  [data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0.35rem !important; }
  [data-testid="stBottomBlockContainer"] { padding-left: 0.6rem !important; padding-right: 0.6rem !important; }
  div[data-testid="stChatInput"] textarea { font-size: 1.05rem !important; }
}
.st-key-summary_button button { min-height: 3.8rem !important; }
.st-key-history_clear_yes button,
[class*="st-key-history_del_yes_"] .stButton button,
.st-key-obs_delete_yes .stButton button,
[class*="st-key-obs_delete_yes"] button {
  background: #b3261e !important; border-color: #861d17 !important; color: #fff !important;
  box-shadow: 0 5px 0 #861d17 !important;
}
[class*="st-key-history_del_yes_"] .stButton button *, .st-key-obs_delete_yes button * { color: #fff !important; }
/* the compact always-available call pair above the input bar */
.st-key-inline_call_row .stButton button { min-height: 3.1rem !important; }
.st-key-inline_call_row .stButton button p { font-size: 1.05rem !important; }
.st-key-inline_voice_cta button:not(:disabled), .st-key-inline_video_cta button:not(:disabled) {
  background: var(--paper) !important;
}

button[data-testid="stAudioInputActionButton"] { width: 3.8rem !important; height: 3.8rem !important; border-radius: 50% !important; background: var(--leaf) !important; color: #fff !important; border: none !important; }

/* ---------- notebook drawer ---------- */
.st-key-obs_drawer_btn { position: fixed; right: 0; top: 34vh; z-index: 1002; width: 3.4rem !important; transition: right 0.28s ease; }
.st-key-obs_drawer_btn .stButton { width: 100% !important; }
body .st-key-obs_drawer_btn.st-key-obs_drawer_btn button { min-height: 11rem; width: 100% !important; padding: 0.8rem 0.3rem; border-radius: 20px 0 0 20px !important; border-right: none !important; background: var(--sun) !important; writing-mode: vertical-rl; }
body .st-key-obs_drawer_btn.st-key-obs_drawer_btn button p { font-size: 1.15rem; }
.obs-open-marker { display: none; }
.st-key-observation_drawer { position: fixed; top: 0; right: 0; height: 100dvh; width: var(--drawer-w); padding: 4.4rem 1.1rem 1.4rem; flex-wrap: nowrap !important; border-left: 4px solid var(--wood); background: var(--cream); transform: translateX(108%); transition: transform 0.3s cubic-bezier(.2, .8, .2, 1); overflow-y: auto; z-index: 999992; }
body:has(.obs-open-marker) .st-key-observation_drawer { transform: translateX(0); }
@media (min-width: 900px) {
  body:has(.obs-open-marker) .stMainBlockContainer { margin-right: calc(var(--drawer-w) + 1rem); max-width: none; }
  body:has(.obs-open-marker) [data-testid="stBottomBlockContainer"] { right: calc(var(--drawer-w) + 0.5rem) !important; }
}
body:has(.obs-open-marker) .st-key-obs_drawer_btn { right: var(--drawer-w); z-index: 999993; }

/* ---------- consent ---------- */
.st-key-consent_panel p, .st-key-consent_panel li, .st-key-consent_panel label p { font-size: 1.3rem !important; line-height: 1.75 !important; }
.consent-title { margin: 0 0 0.8rem; font-size: clamp(1.9rem, 4.5vw, 2.7rem); line-height: 1.3; text-align: center; }
.st-key-consent_panel [data-testid="stElementContainer"]:has([data-testid="stCheckbox"]), .st-key-consent_panel [data-testid="stCheckbox"] { width: 100% !important; }
.st-key-consent_panel::before { content: ""; display: block; width: 100%; height: 5rem; flex: none; background: url("app/static/ui/xiaoban-face.webp") center / contain no-repeat; }
.st-key-consent_panel [data-testid="stCheckbox"] { padding: 0.85rem 1rem; margin: 0.35rem 0; border: var(--edge); border-radius: 18px; background: var(--paper); }
.st-key-consent_panel [data-testid="stCheckbox"]:has(input:checked) { border-color: var(--leaf); background: #e3f4d6; }
.st-key-consent_panel .stButton button { min-height: 4rem !important; }
.st-key-consent_panel .stButton button p { font-size: 1.35rem !important; }
/* The consent card must never outgrow the screen: it scrolls internally and
   the agree/exit row stays pinned at the bottom of the visible area. */
.stMainBlockContainer:has(.st-key-consent_panel) {
  max-height: calc(100dvh - 3.2rem);
  overflow-y: auto;
  margin-top: 1rem;
  padding-top: 1rem;
}
.st-key-consent_panel [data-testid="stHorizontalBlock"]:has(.st-key-accept_external_processing) {
  position: sticky; bottom: 0; z-index: 20;
  background: var(--cream); padding: 0.6rem 0 0.8rem; margin: 0 -0.2rem;
  border-top: 3px solid rgba(138, 90, 52, 0.35);
}
.st-key-consent_panel::before { height: 3.4rem; }
@media (max-height: 860px) {
  .st-key-consent_panel::before { display: none; }
  .st-key-consent_panel p, .st-key-consent_panel li, .st-key-consent_panel label p { font-size: 1rem !important; line-height: 1.42 !important; }
  .st-key-consent_panel ul { margin-block: 0.2rem !important; padding-left: 1.2rem !important; }
  .consent-title { font-size: 1.5rem; margin-bottom: 0.15rem; }
  .st-key-consent_panel [data-testid="stCheckbox"] { padding: 0.3rem 0.7rem; margin: 0.15rem 0; }
  .st-key-consent_panel .stButton button { min-height: 3rem !important; }
  .st-key-consent_panel [data-testid="stElementContainer"] { margin-block: 0 !important; }
  .stMainBlockContainer:has(.st-key-consent_panel) {
    max-height: calc(100dvh - 1.2rem);
    padding: 0.8rem 1.4rem 1rem;
    margin-top: 0.6rem;
  }
}
@media (max-width: 640px) {
  .st-key-consent_panel [data-testid="stHorizontalBlock"]:has(.st-key-accept_external_processing) {
    flex-direction: column !important; gap: 0.6rem !important;
  }
  .st-key-consent_panel [data-testid="stHorizontalBlock"]:has(.st-key-accept_external_processing) [data-testid="stColumn"] {
    width: 100% !important; flex: none !important;
  }
  .st-key-consent_panel { padding-bottom: 3.4rem !important; }
  .stMainBlockContainer:has(.st-key-consent_panel) { padding-bottom: 4rem !important; }

  .stMainBlockContainer:has(.st-key-consent_panel) { max-height: calc(100dvh - 1rem); margin: 0.3rem 0.2rem; }
  /* keep the action row clear of the Streamlit hosted-app badge */
  .st-key-consent_panel [data-testid="stHorizontalBlock"]:has(.st-key-accept_external_processing) { padding-right: 4.5rem; }
}

@media (max-width: 900px) {
  header[data-testid="stHeader"] { height: 9.4rem; }
  .st-key-dock { top: 5rem; left: 0.3rem; right: 0.3rem; transform: none; max-width: none; width: auto !important; justify-content: center; border-radius: 22px; }
  .stMainBlockContainer { margin-top: 10rem; }
}
@media (max-width: 640px) {
  .stMainBlockContainer { margin: 9.8rem 0.4rem 0; padding: 1rem 0.8rem calc(11rem + env(safe-area-inset-bottom, 0px)) !important; }
  .st-key-dock { gap: 0.25rem !important; }
  .st-key-dock a { padding: 0.2rem 0.55rem; }
  .st-key-dock a p { font-size: 0.95rem !important; }
  .st-key-dock a > span:has([data-testid="stIconMaterial"]) { display: none; }
  .bz-friendspace { height: 26vh; margin-bottom: -1.2rem; }
  .st-key-yard .st-key-hero_actions, .st-key-yard [data-testid="stHorizontalBlock"] { position: relative; z-index: 1; }
  body .st-key-obs_drawer_btn.st-key-obs_drawer_btn button p { font-size: 0.95rem; }
  .st-key-hero_actions [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.5rem !important; }
  .st-key-hero_actions [data-testid="stColumn"] { min-width: 0 !important; }
  .bz-bubble { margin: 0 0 0.7rem; padding: 0.5rem 0.9rem; }
  .bz-bubble h1 { font-size: 1.4rem; text-align: center; }
  .bz-bubble p { display: none; }
  .bz-bubble::before { display: none; }
  .st-key-hero_voice_cta button, .st-key-hero_video_cta button { min-height: 4.6rem !important; }
  .st-key-hero_voice_cta button p, .st-key-hero_video_cta button p { font-size: 1.12rem !important; }
  .st-key-hero_voice_cta button, .st-key-hero_video_cta button { padding-inline: 0.2rem; }
  .st-key-obs_drawer_btn { top: 0.7rem; right: 0.8rem; width: auto !important; z-index: 999991; }
  body .st-key-obs_drawer_btn.st-key-obs_drawer_btn button { min-height: 3.2rem; padding: 0.3rem 0.8rem; border: var(--edge) !important; border-radius: 999px !important; writing-mode: horizontal-tb; }
  body:has(.obs-open-marker) .st-key-obs_drawer_btn { display: none; }
  :root { --drawer-w: min(380px, 96vw); }
}

/* ---------- usability round: delete keys, disabled state, spacing ---------- */
/* item: the history delete "x" must read as a delete button, not a stray glyph */
[class*="st-key-history_del_"] .stButton button {
  min-width: 3rem !important; width: 100% !important;
  padding: 0.25rem 0.3rem !important; font-size: 1.2rem !important; line-height: 1.2 !important;
}

/* item: disabled call buttons must stay readable — solid board, dark ink,
   never translucent text floating over the 3D yard */
.stApp .st-key-video_call_btn .stButton button:disabled, .stApp .st-key-voice_call_btn .stButton button:disabled,
.stApp .st-key-hero_voice_cta .stButton button:disabled, .stApp .st-key-hero_video_cta .stButton button:disabled {
  background: #cfc8b8 !important; opacity: 1 !important;
  border: 3px solid #9a917e !important; box-shadow: 0 5px 0 #9a917e !important;
  cursor: not-allowed !important;
}
.stApp .st-key-video_call_btn .stButton button:disabled *, .stApp .st-key-voice_call_btn .stButton button:disabled *,
.stApp .st-key-hero_voice_cta .stButton button:disabled *, .stApp .st-key-hero_video_cta .stButton button:disabled * {
  color: #6f6759 !important;
}

/* item: scrolling never hides content behind the fixed dock or the input bar */
html { scroll-padding-top: 7.5rem; scroll-padding-bottom: 7rem; }
div[data-testid="stChatMessage"] { scroll-margin-top: 7.5rem; scroll-margin-bottom: 7rem; }
.stMainBlockContainer { padding-bottom: calc(6.5rem + env(safe-area-inset-bottom, 0px)) !important; }
@media (max-width: 900px) {
  html { scroll-padding-top: 11.5rem; }
  div[data-testid="stChatMessage"] { scroll-margin-top: 11.5rem; }
  .stMainBlockContainer { margin-top: 11rem; }
}
/* item: keep the bottom bar clear of the Streamlit hosted-app badge on phones */
@media (max-width: 640px) {
  [data-testid="stBottomBlockContainer"] {
    padding-bottom: calc(2.6rem + env(safe-area-inset-bottom, 0px)) !important;
  }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; transition-duration: 0.01ms !important; }
}
"""
CONTRAST_CSS = """
:root { --ink: #000000; --muted: #111111; --wood: #000000; --cream: #ffffff; --paper: #ffffff; --leaf: #1d5c0a; --leaf-lip: #000000; }
.stApp { background: #ffffff !important; }
"""
