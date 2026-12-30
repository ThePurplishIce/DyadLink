import json
from html import escape

import streamlit as st
import streamlit.components.v1 as components

from modules import session_store
from modules.browser_history import current_token
from modules.i18n import tr
from modules.theme import CONTRAST_CSS, GLOBAL_CSS

_A11Y_SCALES = (1.0, 1.15, 1.3, 1.5)


def _yard3d_version() -> str:
    try:
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "yard3d.js")
        return str(int(os.path.getmtime(path)))
    except OSError:
        return "0"


def render_global_styles() -> None:
    st.markdown(f"<style>{GLOBAL_CSS}</style>", unsafe_allow_html=True)
    # Boot the 3D companion yard in the parent page. The component iframe is
    # same-origin, and the module script it injects keeps rendering across
    # reruns because it lives in the parent document, guarded against
    # duplicate insertion.
    components.html(
        """
        <script>
        (function () {
          try {
            var doc = parent.document;
            if (doc.getElementById("yard3d-boot")) return;
            // Community Cloud mounts the app under "/~/+/" while locally the
            // plain path is correct — and this boot iframe is destroyed long
            // before any async probing could finish. So inject both
            // candidates synchronously and let the browser sort it out: the
            // wrong one fails its MIME check, the right one loads, and the
            // module's own boot guard makes a double-load harmless. The
            // script tags live in the parent document, so they keep loading
            // after this iframe is gone.
            ["yard3d-boot", "yard3d-boot-alt"].forEach(function (id, i) {
              var tag = doc.createElement("script");
              tag.type = "module";
              tag.id = id;
              tag.src = (i === 0 ? "/~/+/app/static/yard3d.js" : "/app/static/yard3d.js") + "?v=YARD3D_VERSION";
              doc.body.appendChild(tag);
            });
            // Help icons must not flip the switch they sit on: Streamlit
            // renders the "?" inside the widget label, so clicking it for an
            // explanation also toggles the control. Swallow those clicks in
            // the capture phase — the hover tooltip still works. Guarded so
            // reinjection never double-registers.
            if (!doc.__dlTooltipGuard) {
              doc.__dlTooltipGuard = true;
              doc.addEventListener("click", function (ev) {
                var el = ev.target && ev.target.closest ? ev.target.closest('[data-testid="stTooltipIcon"]') : null;
                if (el) {
                  ev.preventDefault();
                  ev.stopPropagation();
                }
              }, true);
            }
          } catch (err) { /* cross-origin or embedded context — no 3D yard */ }
        })();
        </script>
        """.replace("YARD3D_VERSION", _yard3d_version()),
        height=0,
    )


def _a11y_state() -> dict:
    a11y = st.session_state.get("a11y")
    if isinstance(a11y, dict):
        return a11y
    a11y = {"font_scale": 1.0, "contrast": False}
    token = current_token()
    if token:
        stored = session_store.get_settings(token)
        if isinstance(stored.get("font_scale"), (int, float)):
            stored_scale = float(stored["font_scale"])
            a11y["font_scale"] = min(
                _A11Y_SCALES, key=lambda s: abs(s - stored_scale)
            )
        a11y["contrast"] = bool(stored.get("contrast"))
    st.session_state["a11y"] = a11y
    return a11y


def _save_a11y(a11y: dict) -> None:
    token = current_token()
    if token:
        settings = session_store.get_settings(token)
        settings.update(a11y)
        session_store.save_settings(token, settings)


def _bump_scale(step: int) -> None:
    a11y = _a11y_state()
    index = min(
        range(len(_A11Y_SCALES)),
        key=lambda i: abs(_A11Y_SCALES[i] - a11y["font_scale"]),
    )
    a11y["font_scale"] = _A11Y_SCALES[
        max(0, min(len(_A11Y_SCALES) - 1, index + step))
    ]
    _save_a11y(a11y)


def toggle_with_help(label: str, *, value: bool, key: str, help_text: str | None,
                     disabled: bool = False, on_change=None) -> bool:
    """Toggle whose explanation lives in a popover *outside* the switch.

    Streamlit renders ``help=`` as a "?" inside the widget label — inside the
    click zone — so reading the explanation used to flip the switch. That is
    dangerous for consent toggles (upload, camera, family sharing). Here the
    switch carries no tooltip at all and the "?" is a separate popover
    button: tapping it can only open the explanation.
    """
    toggle_col, help_col = st.columns(
        [4, 1], gap="small", vertical_alignment="center"
    )
    with toggle_col:
        result = st.toggle(
            label, value=value, key=key, disabled=disabled, on_change=on_change
        )
    with help_col:
        if help_text:
            with st.container(key=f"helpmark_{key}"):
                with st.popover("?", width="content"):
                    st.write(help_text)
    return result


def render_accessibility() -> None:
    """Font-scale + high-contrast controls; persisted per visitor token."""
    a11y = _a11y_state()
    scale = a11y["font_scale"]

    css = f"html {{ font-size: calc(18px * {scale}) !important; }}"
    label = json.dumps(tr("settings_button"), ensure_ascii=False)
    css += f'button[data-testid="stExpandSidebarButton"]::after {{ content: {label}; }}'
    if a11y["contrast"]:
        css += CONTRAST_CSS
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            f'<div class="sidebar-section-label">{escape(tr("a11y_title"))}</div>',
            unsafe_allow_html=True,
        )
        smaller, larger, reset = st.columns(3)
        if smaller.button(
            tr("a11y_font_smaller"), key="a11y_down", width="stretch"
        ):
            _bump_scale(-1)
            st.rerun()
        if larger.button(
            tr("a11y_font_larger"), key="a11y_up", width="stretch"
        ):
            _bump_scale(1)
            st.rerun()
        if reset.button(
            tr("a11y_reset"), key="a11y_reset", width="stretch"
        ):
            a11y["font_scale"] = 1.0
            a11y["contrast"] = False
            _save_a11y(a11y)
            st.rerun()
        contrast = st.checkbox(
            tr("a11y_contrast"), value=a11y["contrast"], key="a11y_contrast_box"
        )
        if contrast != a11y["contrast"]:
            a11y["contrast"] = contrast
            _save_a11y(a11y)
            st.rerun()


def render_brand(page_name: str) -> None:
    safe_page_name = escape(page_name)
    st.markdown(
        '<div class="brandline" role="banner">'
        '<span class="brand-name">DyadLink</span>'
        '<span class="brand-cn">伴知</span>'
        '<span class="brand-divider">/</span>'
        f'<span class="brand-page">{safe_page_name}</span>'
        "</div>",
        unsafe_allow_html=True,
    )
