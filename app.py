import streamlit as st

from modules.auth import render_auth_controls, sync_auth_token
from modules.browser_history import persist_token
from modules.consent import render_consent_controls, render_required_consent
from modules.i18n import render_language_selector, restore_language_preference, tr
from modules.ondevice_asr import ensure_bundle_async
from modules.ui import render_accessibility, render_global_styles


st.set_page_config(
    page_title="DyadLink",
    page_icon="icon.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)
render_global_styles()
ensure_bundle_async()
persist_token()
sync_auth_token()
restore_language_preference()
render_required_consent()
render_language_selector()
render_consent_controls()
render_accessibility()
render_auth_controls()

pages = [
    st.Page(
        "modules/home.py",
        title=tr("nav_home"),
        icon=":material/cottage:",
        default=True,
    ),
    st.Page(
        "modules/history.py",
        title=tr("nav_history"),
        icon=":material/menu_book:",
    ),
    st.Page(
        "modules/dashboard.py",
        title=tr("nav_dashboard"),
        icon=":material/lightbulb:",
    ),
    st.Page(
        "modules/family_portal.py",
        title=tr("nav_family"),
        icon=":material/groups:",
    ),
]
navigation = st.navigation(pages, position="hidden")
with st.container(horizontal=True, key="dock"):
    for page in pages:
        # The keyed wrapper marks the current page for styling.
        here = page.url_path == navigation.url_path
        name = "here" if here else page.url_path or "home"
        with st.container(key=f"dock_{name}", width="content"):
            st.page_link(page)
navigation.run()
