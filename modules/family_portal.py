"""User-controlled, read-only family access to weekly self-report summaries."""

from __future__ import annotations

import streamlit as st

from modules import auth, session_store, wellbeing
from modules.i18n import tr


def run() -> None:
    account = auth.current_account()
    st.title(tr("family_portal_title"))
    if not account:
        # The form leads the page: on short screens the submit button must be
        # visible without scrolling, ahead of any explanatory copy.
        st.info(tr("family_portal_requires_account"))
        auth.render_login_register_form(key_suffix="_family")
        return
    # Rendered as body text, not a caption: greyed-out small print fails the
    # contrast needed by the people this page is for.
    st.write(tr("family_portal_copy"))

    username_key = str(account["username_key"])
    settings = session_store.get_settings(str(account.get("primary_token") or ""))
    can_share = bool(
        settings.get("family_account_share_enabled")
        and settings.get("wellbeing_checkin_enabled")
    )

    st.subheader(tr("family_portal_owner_heading"))
    if can_share:
        if st.button(
            tr("family_portal_invite_button"),
            key="family_portal_create_invite",
            type="primary",
        ):
            invite = auth.create_family_invite(username_key)
            if invite:
                st.session_state["family_invite_code"] = invite
            else:
                st.session_state.pop("family_invite_code", None)
            st.rerun()
        invite = st.session_state.get("family_invite_code")
        if isinstance(invite, str) and invite:
            st.code(invite, language=None)
            st.caption(tr("family_portal_invite_note"))
    else:
        st.caption(tr("family_portal_invite_note"))

    viewers = auth.family_share_viewers(username_key)
    st.markdown(f"**{tr('family_portal_viewers_heading')}**")
    if not viewers:
        st.caption(tr("family_portal_no_viewers"))
    for viewer in viewers:
        viewer_key = str(viewer["username_key"])
        label = str(viewer["display_name"])
        col_name, col_action = st.columns([2, 1], gap="small")
        with col_name:
            st.caption(label)
        with col_action:
            if st.button(
                tr("family_portal_revoke"),
                key=f"family_portal_revoke_{viewer_key}",
                width="stretch",
            ):
                auth.revoke_family_share(username_key, viewer_key)
                st.session_state.pop("family_invite_code", None)
                st.toast(tr("family_portal_revoked"))
                st.rerun()

    st.subheader(tr("family_portal_shared_heading"))
    with st.form("family_portal_redeem_form", clear_on_submit=True):
        invite_code = st.text_input(
            tr("family_portal_invite_input"),
            key="family_portal_redeem_code",
        )
        submitted = st.form_submit_button(
            tr("family_portal_redeem_button"),
            width="stretch",
        )
    if submitted:
        accepted = auth.redeem_family_invite(username_key, invite_code)
        st.session_state["family_portal_notice"] = (
            tr("family_portal_redeemed", name=accepted["display_name"])
            if accepted
            else tr("family_portal_invalid")
        )
        st.rerun()
    notice = st.session_state.pop("family_portal_notice", None)
    if notice:
        st.info(notice)

    owners = auth.family_shared_owners(username_key)
    if not owners:
        st.caption(tr("family_portal_no_shares"))
        return
    for owner in owners:
        shared = auth.shared_family_summary(
            username_key,
            str(owner["username_key"]),
        )
        if not shared:
            continue
        summary = shared["summary"]
        with st.expander(str(shared["display_name"]), expanded=True):
            if summary:
                st.markdown(f"**{tr('family_portal_report_title')}**")
                st.markdown(wellbeing.family_report_text(summary))
            else:
                st.caption(tr("family_portal_report_empty"))


if __name__ == "__main__":
    run()
