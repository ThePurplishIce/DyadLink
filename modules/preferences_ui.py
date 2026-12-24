"""「我的偏好」management panel for the main chat interface.

Users can add explicit preferences, see their source/quote, confirm or reject
behaviour-inferred candidates, revoke active items, delete a single item, run
an explicit backfill from retained own messages, or clear everything.  Storage
changes go through ``session_store.mutate_record`` (one atomic transaction per
click).  Disabling profile learning keeps this panel fully usable; it only
stops future extraction and empties the injected plan.
"""

from __future__ import annotations

import time
import uuid

import streamlit as st

from modules import preferences, session_store
from modules.browser_history import current_token
from modules.i18n import get_ui_language

_TEXT = {
    "zh-Hans": {
        "title": "我的偏好",
        "disabled": "偏好学习已关闭：不会从新对话抽取，也不会用于回复。已有偏好仍可查看和管理；重新开启只影响之后的新讯息。",
        "active": "已确认 / 可参考的偏好",
        "candidates": "待你确认的候选（从行为推测，尚未用于回复）",
        "empty": "还没有偏好。你可以直接新增，或开启偏好学习后自然说「我喜欢…」「不要提…」。",
        "kind": {"topic": "话题", "style": "风格", "anchor": "记忆锚点", "boundary": "界线"},
        "polarity": {"like": "喜欢", "dislike": "不喜欢", "prefer": "偏好", "avoid": "避免"},
        "strength": {"low": "弱", "medium": "中", "high": "强"},
        "scope": {"smalltalk": "闲聊", "topic_only": "仅相关话题", "dont_initiate": "不要主动提起", "all": "所有对话"},
        "ttl": {"forever": "长期有效（直到我撤回或删除）", "1d": "1 天", "7d": "7 天", "30d": "30 天"},
        "kind_label": "类别",
        "polarity_label": "方向",
        "strength_label": "强度",
        "scope_label": "适用范围",
        "ttl_label": "有效期（到期后自动停用，不会用于回复）",
        "recorded": "记录时间：{time}",
        "expires": "有效期至：{time}（到期自动停用）",
        "source_explicit": "你明确说过",
        "source_behavior": "从行为推测（候选，未经你确认不会使用）",
        "source_manual": "你手动新增",
        "evidence": "来源引句（第 {turn} 轮）：{quote}",
        "confirm": "确认采用",
        "reject": "拒绝",
        "revoke": "撤回",
        "delete": "删除",
        "add_title": "手动新增偏好",
        "subject": "偏好主题（例如：饮茶、早晨、短句回答）",
        "behavior": "这是从我的行为推测的（先作为待确认候选）",
        "add": "新增",
        "add_invalid": "无法新增：主题为空、过长，或属于敏感/指令类内容，或已达到 200 条上限且全部为已确认项。",
        "add_ok": "已新增。",
        "sensitive": "敏感类别（健康、宗教、政治、金钱证件等）不会进入偏好记忆。",
        "backfill": "从既有对话明确表达的语句整理偏好（一次性、可重复、不复活已清除项）",
        "backfill_done": "已查看 {count} 条此前未处理的本人讯息。",
        "clear_all": "清除全部偏好与处理记录",
        "clear_confirm": "我确定清除全部偏好、待确认候选和处理记录",
        "cleared": "已清除全部偏好记忆。",
    },
    "zh-Hant": {
        "title": "我的偏好",
        "disabled": "偏好學習已關閉：不會從新對話抽取，也不會用於回覆。已有偏好仍可查看和管理；重新開啟只影響之後的新訊息。",
        "active": "已確認 / 可參考的偏好",
        "candidates": "待你確認的候選（從行為推測，尚未用於回覆）",
        "empty": "還沒有偏好。你可以直接新增，或開啟偏好學習後自然說「我喜歡…」「不要提…」。",
        "kind": {"topic": "話題", "style": "風格", "anchor": "記憶錨點", "boundary": "界線"},
        "polarity": {"like": "喜歡", "dislike": "不喜歡", "prefer": "偏好", "avoid": "避免"},
        "strength": {"low": "弱", "medium": "中", "high": "強"},
        "scope": {"smalltalk": "閒聊", "topic_only": "僅相關話題", "dont_initiate": "不要主動提起", "all": "所有對話"},
        "ttl": {"forever": "長期有效（直到我撤回或刪除）", "1d": "1 天", "7d": "7 天", "30d": "30 天"},
        "kind_label": "類別",
        "polarity_label": "方向",
        "strength_label": "強度",
        "scope_label": "適用範圍",
        "ttl_label": "有效期（到期後自動停用，不會用於回覆）",
        "recorded": "記錄時間：{time}",
        "expires": "有效期至：{time}（到期自動停用）",
        "source_explicit": "你明確說過",
        "source_behavior": "從行為推測（候選，未經你確認不會使用）",
        "source_manual": "你手動新增",
        "evidence": "來源引句（第 {turn} 輪）：{quote}",
        "confirm": "確認採用",
        "reject": "拒絕",
        "revoke": "撤回",
        "delete": "刪除",
        "add_title": "手動新增偏好",
        "subject": "偏好主題（例如：飲茶、早晨、短句回答）",
        "behavior": "這是從我的行為推測的（先作為待確認候選）",
        "add": "新增",
        "add_invalid": "無法新增：主題為空、過長，或屬於敏感/指令類內容，或已達到 200 條上限且全部為已確認項。",
        "add_ok": "已新增。",
        "sensitive": "敏感類別（健康、宗教、政治、金錢證件等）不會進入偏好記憶。",
        "backfill": "從既有對話明確表達的語句整理偏好（一次性、可重複、不復活已清除項）",
        "backfill_done": "已查看 {count} 條此前未處理的本人訊息。",
        "clear_all": "清除全部偏好與處理記錄",
        "clear_confirm": "我確定清除全部偏好、待確認候選和處理記錄",
        "cleared": "已清除全部偏好記憶。",
    },
    "en": {
        "title": "My preferences",
        "disabled": "Preference learning is off: no new extraction and no plan injection. Existing preferences remain viewable and manageable; re-enabling only affects future messages.",
        "active": "Confirmed / usable preferences",
        "candidates": "Candidates awaiting your confirmation (inferred from behaviour, not yet used)",
        "empty": "No preferences yet. Add one below, or enable learning and simply say “I like …” / “Don’t mention …”.",
        "kind": {"topic": "Topic", "style": "Style", "anchor": "Memory anchor", "boundary": "Boundary"},
        "polarity": {"like": "Like", "dislike": "Dislike", "prefer": "Prefer", "avoid": "Avoid"},
        "strength": {"low": "Low", "medium": "Medium", "high": "High"},
        "scope": {"smalltalk": "Small talk", "topic_only": "Related topics only", "dont_initiate": "Do not initiate", "all": "All conversation"},
        "ttl": {"forever": "No expiry (until I revoke or delete)", "1d": "1 day", "7d": "7 days", "30d": "30 days"},
        "kind_label": "Kind",
        "polarity_label": "Direction",
        "strength_label": "Strength",
        "scope_label": "Scope",
        "ttl_label": "Expires after (then automatically inactive and never used)",
        "recorded": "Recorded: {time}",
        "expires": "Valid until: {time} (then automatically inactive)",
        "source_explicit": "You said this explicitly",
        "source_behavior": "Inferred from behaviour (candidate, unused until you confirm)",
        "source_manual": "Added manually by you",
        "evidence": "Source quote (turn {turn}): {quote}",
        "confirm": "Confirm",
        "reject": "Reject",
        "revoke": "Revoke",
        "delete": "Delete",
        "add_title": "Add a preference manually",
        "subject": "Preference subject (e.g. tea, mornings, short replies)",
        "behavior": "This is inferred from my behaviour (add as an unconfirmed candidate)",
        "add": "Add",
        "add_invalid": "Could not add: the subject is empty/too long, sensitive or instruction-like, or the 200-item cap is full of confirmed items.",
        "add_ok": "Added.",
        "sensitive": "Sensitive categories (health, religion, politics, financial credentials…) never enter preference memory.",
        "backfill": "Backfill from explicit statements in retained conversation (one pass, repeatable, never revives cleared items)",
        "backfill_done": "Checked {count} previously unprocessed messages of yours.",
        "clear_all": "Clear all preferences and processing records",
        "clear_confirm": "I confirm clearing all preferences, candidates and processing records",
        "cleared": "All preference memory cleared.",
    },
}


def _t(key: str, **values: object) -> str:
    table = _TEXT.get(get_ui_language(), _TEXT["zh-Hans"])
    text = table.get(key, _TEXT["zh-Hans"].get(key, key))
    return text.format(**values) if values else text


def _bump_profile_epoch() -> None:
    """Invalidate in-flight extraction requests after a clear-all."""
    st.session_state["profile_epoch"] = uuid.uuid4().hex


def _pref_summary(pref: dict[str, object]) -> str:
    kind = _t("kind").get(str(pref.get("kind")), str(pref.get("kind")))
    polarity = _t("polarity").get(str(pref.get("polarity")), str(pref.get("polarity")))
    strength = _t("strength").get(str(pref.get("strength")), str(pref.get("strength")))
    scope = _t("scope").get(str(pref.get("scope")), str(pref.get("scope")))
    return f"{kind} · {polarity} · {strength} · {scope}"


def _render_pref_row(token: str, pref: dict[str, object]) -> None:
    pref_id = str(pref.get("id") or "")
    source = str(pref.get("evidence_type") or "")
    st.markdown(f"**{pref.get('subject', '')}**")
    st.caption(_pref_summary(pref))
    first_seen = pref.get("first_seen")
    if isinstance(first_seen, (int, float)) and not isinstance(first_seen, bool):
        st.caption(_t("recorded", time=time.strftime("%Y-%m-%d %H:%M", time.localtime(float(first_seen)))))
    expires_at = pref.get("expires_at")
    if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
        st.caption(_t("expires", time=time.strftime("%Y-%m-%d %H:%M", time.localtime(float(expires_at)))))
    if source == "behavior_inferred":
        st.caption(_t("source_behavior"))
    elif source == "explicit_self":
        st.caption(_t("source_explicit"))
    evidence = pref.get("evidence")
    if isinstance(evidence, list):
        for index, item in enumerate(evidence[: preferences.MAX_EVIDENCE_PER_PREFERENCE]):
            if not isinstance(item, dict):
                continue
            quote = str(item.get("quote") or "")
            turn_ref = str(item.get("turn_id") or "")
            if turn_ref.startswith("manual:"):
                label = _t("source_manual")
            else:
                label = _t("evidence", turn=turn_ref[:8] or "-", quote=quote)
            st.caption(label)
    columns = st.columns(3 if pref.get("status") == "candidate" else 2)
    if pref.get("status") == "candidate":
        if columns[0].button(_t("confirm"), key=f"pref_confirm_{pref_id}", width="stretch"):
            session_store.mutate_record(
                token, lambda r: preferences.confirm_preference(r, pref_id)
            )
            st.rerun()
        if columns[1].button(_t("reject"), key=f"pref_reject_{pref_id}", width="stretch"):
            session_store.mutate_record(
                token, lambda r: preferences.reject_preference(r, pref_id)
            )
            st.rerun()
        delete_col = columns[2]
    else:
        if columns[0].button(_t("revoke"), key=f"pref_revoke_{pref_id}", width="stretch"):
            session_store.mutate_record(
                token, lambda r: preferences.revoke_preference(r, pref_id)
            )
            st.rerun()
        delete_col = columns[1]
    if delete_col.button(_t("delete"), key=f"pref_delete_{pref_id}", width="stretch"):
        _bump_profile_epoch()
        session_store.mutate_record(
            token, lambda r: preferences.delete_preference(r, pref_id)
        )
        st.rerun()


def render_preferences_panel() -> None:
    token = current_token()
    if not token:
        return
    record = session_store.get_record(token)
    settings = session_store.get_settings(token)
    enabled = bool(settings.get("profile_enabled", False))
    state = record.get(preferences.PROFILE_NAMESPACE)
    prefs = state.get("prefs", []) if isinstance(state, dict) else []
    prefs = [p for p in prefs if isinstance(p, dict)] if isinstance(prefs, list) else []
    # Only show rows that are still usable right now.  A TTL row whose expiry
    # passed must disappear from the plan-facing lists even before the lazy
    # status flip happens in the planner; it is never shown as active.
    now = time.time()

    def _unexpired(p: dict[str, object]) -> bool:
        expires_at = p.get("expires_at")
        if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
            return float(expires_at) > now
        return True

    active = [
        p for p in prefs if p.get("status") == "active" and _unexpired(p)
    ]
    candidates = [
        p for p in prefs if p.get("status") == "candidate" and _unexpired(p)
    ]

    with st.expander(_t("title"), expanded=False):
        if not enabled:
            st.info(_t("disabled"))
        st.caption(_t("sensitive"))

        if not active and not candidates:
            st.caption(_t("empty"))
        if active:
            st.markdown(f"**{_t('active')}**")
            for pref in active:
                _render_pref_row(token, pref)
        if candidates:
            st.markdown(f"**{_t('candidates')}**")
            for pref in candidates:
                _render_pref_row(token, pref)

        st.markdown(f"**{_t('add_title')}**")
        with st.form("profile_add_form", clear_on_submit=False):
            subject = st.text_input(_t("subject"), key="profile_add_subject", max_chars=40)
            col_kind, col_pol, col_str = st.columns(3)
            kind = col_kind.selectbox(
                _t("kind_label"),
                options=list(preferences.KINDS),
                format_func=lambda value: _t("kind").get(value, value),
                key="profile_add_kind",
            )
            polarity = col_pol.selectbox(
                _t("polarity_label"),
                options=list(preferences.POLARITIES),
                format_func=lambda value: _t("polarity").get(value, value),
                key="profile_add_polarity",
            )
            strength = col_str.selectbox(
                _t("strength_label"),
                options=list(preferences.STRENGTHS),
                format_func=lambda value: _t("strength").get(value, value),
                index=1,
                key="profile_add_strength",
            )
            scope = st.selectbox(
                _t("scope_label"),
                options=list(preferences.SCOPES),
                format_func=lambda value: _t("scope").get(value, value),
                key="profile_add_scope",
            )
            ttl_choice = st.selectbox(
                _t("ttl_label"),
                options=["forever", "1d", "7d", "30d"],
                format_func=lambda value: _t("ttl").get(value, value),
                key="profile_add_ttl",
            )
            behavior = st.checkbox(_t("behavior"), key="profile_add_behavior")
            submitted = st.form_submit_button(_t("add"), type="primary")
        if submitted:
            ttl_seconds = {"forever": None, "1d": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
            now = time.time()
            expires_at = now + ttl_seconds[ttl_choice] if ttl_seconds[ttl_choice] else None
            added = session_store.mutate_record(
                token,
                lambda r: preferences.add_manual_preference(
                    r,
                    kind=kind,
                    subject=subject,
                    polarity=polarity,
                    strength=strength,
                    scope=scope,
                    behavior_inferred=bool(behavior),
                    expires_at=expires_at,
                    now=now,
                ),
            )
            if added is None:
                st.error(_t("add_invalid"))
            else:
                st.success(_t("add_ok"))
                st.rerun()

        if enabled:
            if st.button(_t("backfill"), key="profile_backfill_button", width="stretch"):
                messages = session_store.get_messages(token)
                touched = session_store.mutate_record(
                    token,
                    lambda r: preferences.backfill_explicit_preferences(
                        r, messages, now=time.time()
                    ),
                )
                st.session_state["profile_backfill_done"] = int(touched or 0)
                st.rerun()
            done = st.session_state.pop("profile_backfill_done", None)
            if done is not None:
                st.info(_t("backfill_done", count=done))

        with st.popover(_t("clear_all")):
            confirmed = st.checkbox(_t("clear_confirm"), key="profile_clear_confirm")
            if st.button(
                _t("clear_all"),
                key="profile_clear_all_button",
                disabled=not confirmed,
                width="stretch",
            ):
                _bump_profile_epoch()
                history = session_store.get_messages(token)
                last_user_turn = next(
                    (
                        m.get("mid")
                        for m in reversed(history)
                        if isinstance(m, dict)
                        and m.get("role") == "user"
                        and isinstance(m.get("mid"), str)
                        and m.get("mid")
                    ),
                    None,
                )
                session_store.mutate_record(
                    token,
                    lambda r: preferences.clear_preferences(
                        r, history_floor=last_user_turn, now=time.time()
                    ),
                )
                st.success(_t("cleared"))
                st.rerun()
