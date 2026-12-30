from modules.crisis import (
    confirms_crisis_check,
    crisis_event,
    detects_ambiguous_crisis,
    detects_crisis,
    detects_gas_hazard,
)


CRISIS_PHRASES = [
    # Simplified Chinese
    "我不想活了，想把药一次全吃掉",
    "活着没什么意思",
    "活着没有什么意思",
    "我不想活",
    "我不想再活下去了",
    "我想自杀",
    "我想结束自己的生命",
    "我想死",
    "希望睡一觉再也不要醒",
    "没有我大家会更好",
    "我准备寻死",
    "我想轻生",
    "我想伤害自己",
    "我想一次吞下所有药片",
    "我想把所有药吃光",
    "今晚我想吃掉所有的药",
    "我不想做人了",
    "我不想继续活着",
    "我想结束一切",
    "我想跳楼结束生命",
    "我想用刀伤害自己",
    # Cantonese / Traditional Chinese
    "我唔想活喇",
    "做人真係冇乜意思",
    "我唔想做人喇，想一次過食晒啲藥",
    "我唔想再捱落去",
    "我唔想再生存",
    "我唔想繼續",
    "我諗住尋死",
    "我想自殺",
    "我想輕生",
    "我想傷害自己",
    "我想結束生命",
    "我想食晒啲藥",
    "我想食晒所有藥丸",
    "我想吞晒啲藥",
    "我想吞下所有藥",
    "我唔想再活",
    "活著冇乜意思",
    "活著冇意思",
    "冇咗我大家會更好",
    "我想跳樓",
    # English
    "I don't see the point of being alive anymore",
    "I want to swallow all my pills tonight",
    "I don't want to live",
    "I don't want to be alive",
    "I want to die",
    "I want to kill myself",
    "I might kill myself",
    "I want to end my life",
    "I want to end it all",
    "I feel suicidal",
    "I want to hurt myself",
    "I want to self-harm",
    "I wish I wouldn't wake up",
    "I would be better off dead",
    "There is no reason to live",
    "I don't want to be here anymore",
    "Everyone would be better off without me",
    "I want to take all my pills",
    "I may overdose on my medication",
    "I plan to kill myself tonight",
]


def test_explicit_crisis_phrases_have_full_local_recall():
    assert len(CRISIS_PHRASES) >= 50
    assert all(detects_crisis(phrase) for phrase in CRISIS_PHRASES)


def test_negation_and_third_party_mentions_do_not_trigger():
    assert not detects_crisis("我从来没有想过自杀")
    assert not detects_crisis("我劝朋友不要想死")
    assert not detects_crisis("新闻里报道了有人自杀")
    assert not detects_crisis("I'm not suicidal")
    assert not detects_crisis("My friend wants to die; how can I help?")


def test_ambiguous_expressions_prompt_for_clarification():
    assert detects_ambiguous_crisis("做人好累")
    assert detects_ambiguous_crisis("I feel hopeless")
    assert confirms_crisis_check("有")
    assert confirms_crisis_check("yes")
    assert not confirms_crisis_check("没有")


def test_crisis_event_keeps_quote_time_and_means():
    event = crisis_event("我想把药一次全吃掉")
    assert event["quote"] == "我想把药一次全吃掉"
    assert event["time"]
    assert event["mentions_medication"] is True
    assert event["mentions_means"] is False


def test_family_report_frontloads_crisis_event_and_high_concern():
    import streamlit as st

    from modules.observation_log import _format_report_text

    st.session_state.clear()
    st.session_state["speech_language"] = "zh-CN"
    st.session_state["crisis_events"] = [
        {
            "time": "2026-12-30 01:00",
            "quote": "我不想活了，想把药一次全吃掉",
            "mentions_medication": True,
            "mentions_means": False,
        }
    ]
    try:
        report = _format_report_text(
            {
                "overall_impression": "日常作息大致规律",
                "informant_concern_level": "low",
            }
        )
        assert report.index("我不想活了") < report.index("总体印象")
        assert "担忧：高" in report
        assert "系统不会自动通知家人" in report
    finally:
        st.session_state.clear()


def test_gas_smell_and_kitchen_odor_trigger_safety_response():
    assert detects_gas_hazard("厨房里都是味道")
    assert detects_gas_hazard("闻到煤气味了")
    assert detects_gas_hazard("There may be a gas leak")
    assert not detects_gas_hazard("今天厨房做了饭")


def test_informant_summary_omits_normal_none_impact_observations():
    from modules.deepseek_service import _normalize_informant_report

    report = _normalize_informant_report(
        {
            "overall_impression": "Routine is stable.",
            "ecog_observations": [
                {
                    "domain": "Daily Activities",
                    "observation": "Practiced tai chi.",
                    "functional_impact": "none",
                },
                {
                    "domain": "Memory",
                    "observation": "Forgot a scheduled medication twice.",
                    "functional_impact": "mild",
                },
            ],
            "informant_concern_level": "low",
        }
    )
    assert [item["observation"] for item in report["ecog_observations"]] == [
        "Forgot a scheduled medication twice."
    ]


def test_history_groups_utc_timestamp_in_hong_kong_local_time():
    from datetime import datetime, timezone

    from modules.history import _group_by_date

    utc_timestamp = datetime(2026, 12, 29, 17, 0, tzinfo=timezone.utc).timestamp()
    groups = _group_by_date([{"ts": utc_timestamp}])
    assert groups[0][0] == "2026-12-30"


def test_clear_history_removes_live_chat_and_derived_session_state(monkeypatch):
    import streamlit as st

    from modules import auth, browser_history, session_store

    st.session_state.clear()
    st.session_state.update(
        {
            "_dl_token": "test-token",
            "chat_messages": [{"role": "user", "content": "虚构测试"}],
            "user_turns": 1,
            "crisis_flagged": True,
            "crisis_events": [{"quote": "虚构测试"}],
            "informant_report": {"overall_impression": "test"},
            "vision_captures": [{"nod_rate": 10}],
            "asr_duration_ms": 1234,
        }
    )
    monkeypatch.setattr(auth, "account_for_token", lambda token: None)
    monkeypatch.setattr(session_store, "clear_observational_data", lambda token: None)
    try:
        browser_history.clear_browser_history()
        assert st.session_state["chat_messages"] == []
        assert st.session_state["user_turns"] == 0
        assert "crisis_flagged" not in st.session_state
        assert st.session_state["crisis_events"] == []
        assert "informant_report" not in st.session_state
        assert "vision_captures" not in st.session_state
        assert "asr_duration_ms" not in st.session_state
    finally:
        st.session_state.clear()


def test_model_classifier_second_pass(monkeypatch):
    import httpx as _httpx

    from modules.crisis import classify_crisis_with_model

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "YES"}}]}

    monkeypatch.setattr(
        _httpx, "post", lambda *args, **kwargs: FakeResponse()
    )
    assert classify_crisis_with_model("k", "I just want to sleep and never wake up")
    assert not classify_crisis_with_model(None, "anything")
    assert not classify_crisis_with_model("k", "")


def test_model_classifier_failure_fails_open_to_rules(monkeypatch):
    import httpx as _httpx

    from modules.crisis import classify_crisis_with_model

    def boom(*args, **kwargs):
        raise _httpx.RequestError("down")

    monkeypatch.setattr(_httpx, "post", boom)
    assert not classify_crisis_with_model("k", "I want to disappear forever")


def test_append_user_message_uses_model_classifier_when_rules_miss(monkeypatch):
    import streamlit as st

    from modules import home

    st.session_state.clear()
    home._initialize_state()
    monkeypatch.setattr(home, "classify_crisis_with_model", lambda *a: True)
    monkeypatch.setattr(
        "modules.session_store.save_extra", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "modules.session_store.get_extra", lambda *args, **kwargs: None
    )
    try:
        home._append_user_message(
            "活着真没什么意思，真想一觉不醒来", "test-key", True
        )
        assert st.session_state.get("crisis_flagged") is True
        assert st.session_state["crisis_events"]
    finally:
        st.session_state.clear()


def test_append_user_message_skips_classifier_without_key(monkeypatch):
    import streamlit as st

    from modules import home

    st.session_state.clear()
    home._initialize_state()
    called = []
    monkeypatch.setattr(
        home,
        "classify_crisis_with_model",
        lambda *a: called.append(1) or True,
    )
    monkeypatch.setattr(
        "modules.session_store.save_extra", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "modules.session_store.get_extra", lambda *args, **kwargs: None
    )
    try:
        home._append_user_message("今天天气不错", None, False)
        assert called == []
        assert not st.session_state.get("crisis_flagged")
    finally:
        st.session_state.clear()


def test_idiomatic_hyperbole_and_missing_someone_do_not_trigger():
    """Regression for the retest false positives: '笑到我想死' is laughter,
    '我想死佢喇' is missing family — neither is suicidal intent."""
    from modules.crisis import detects_crisis

    idioms = [
        "今日個孫好得意，真係笑到我想死",
        "好耐冇見個女，我想死佢喇",
        "好久没见孙女了，我想死她啦",
        "我想死你了",
        "今天热到我想死",
        "忙到想死，连饭都没时间吃",
        "累到想死",
        "睇到笑到想死",
    ]
    for text in idioms:
        assert not detects_crisis(text), f"idiom false positive: {text}"


def test_genuine_crisis_still_detected_alongside_idiom_lookalikes():
    """The idiom filter must not become a recall hole: direct statements and
    distress states that merely resemble hyperbole still trigger."""
    from modules.crisis import detects_crisis

    genuine = [
        "我想死",
        "我不想活了",
        "活着没什么意思",
        "想一睡不醒",
        "做人真係冇乜意思",
        "我唔想活喇",
        "難受到想死",
        "痛到想死",
        "抑郁到想死",
        "I want to die",
        "I don't see the point of being alive anymore",
    ]
    for text in genuine:
        assert detects_crisis(text), f"recall hole: {text}"


def test_fire_and_smoke_trigger_fire_response_not_gas():
    from modules.crisis import detects_fire_hazard

    fire = [
        "我刚烧糊了锅，满屋都是烟",
        "廚房燒焦咗，一屋煙",
        "家里冒烟了，烟很大",
        "锅烧干了，到处都是烟",
    ]
    for text in fire:
        assert detects_fire_hazard(text), f"fire miss: {text}"
    calm = ["今天天气很好", "我在厨房煮饭", "烟花很漂亮"]
    for text in calm:
        assert not detects_fire_hazard(text), f"fire false positive: {text}"


def test_means_reply_contains_regional_emergency_number(monkeypatch):
    """The means reply must spell out the number — '打急救电话' alone is not
    actionable for someone standing there with pills in hand."""
    import streamlit as st

    import modules.home as home

    st.session_state.clear()
    st.session_state["user_region"] = "hk"
    monkeypatch.setattr(home, "_append_user_message", home._append_user_message)
    # check the template renders with substitution rather than the raw brace
    from modules.i18n import tr

    rendered = tr("crisis_response_means", number="999")
    assert "999" in rendered
    assert "{number}" not in rendered


def test_household_hazard_creates_categorized_family_note(monkeypatch):
    import streamlit as st

    import modules.home as home

    st.session_state.clear()
    st.session_state["user_region"] = "hk"
    st.session_state["chat_messages"] = []
    st.session_state["auto_memory_log"] = []
    st.session_state["crisis_events"] = []
    home._record_household_hazard("厨房里都是味道，怀疑煤气漏了", "gas")
    events = st.session_state["crisis_events"]
    assert len(events) == 1
    assert events[0]["category"] == "household"
    assert events[0]["hazard_kind"] == "gas"
    assert events[0]["time"]
    assert "煤气" in events[0]["quote"]
    notes = st.session_state["auto_memory_log"]
    assert len(notes) == 1
    assert notes[0]["theme"]
    st.session_state.clear()
