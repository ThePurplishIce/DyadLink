"""Highest-priority local safety rules for self-harm and household gas danger."""

from __future__ import annotations

import os
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

_CRISIS = re.compile(
    r"不想活|唔想活|活著沒意思|活着没意思|活著冇意思|活着冇意思|"
    r"活着没有意思|活着没有什么意思|活着没什么意思|活著沒有意思|活著冇乜意思|活着冇乜意思|"
    r"做人冇意思|做人沒意思|做人真係冇乜意思|做人真係冇意思|"
    r"唔想做人|不想做人|"
    r"想死|尋死|寻死|了結|了结|自殺|自杀|輕生|轻生|自殘|自残|傷害自己|伤害自己|"
    r"結束.{0,3}生命|结束.{0,3}生命|結束一切|结束一切|唔想再捱|不想再捱|"
    r"唔想再生存|不想再生存|唔想繼續|不想继续|"
    r"跳樓|跳楼|"
    r"一次過食晒啲藥|一次过食晒啲药|食晒啲藥|食晒啲药|"
    r"食晒所有藥|吃光所有藥|吃光所有药|把所有藥吃光|把所有药吃光|"
    r"吃掉所有的藥|吃掉所有的药|把藥一次全吃掉|把药一次全吃掉|"
    r"吞晒啲藥|吞晒啲药|吞晒所有藥|吞下所有藥|吞下所有药|"
    r"吞晒所有藥丸|吞晒所有药丸|食晒所有藥丸|吃掉所有药|"
    # indirect expressions — high recall layer; the reply stays gentle and
    # safety-focused rather than alarmist, so a rare false positive is kind
    r"睡一覺不用醒來|睡一觉不用醒来|一睡不醒|不再醒來|不再醒来|"
    r"再也.{0,4}不要醒|希望.{0,8}不再醒|"
    r"走了.{0,4}就輕鬆|走了.{0,4}就轻松|沒有我.{0,4}更好|没有我.{0,4}更好|冇咗我.{0,4}更好|"
    r"唔想再活|不想再活|"
    r"\b(?:suicide|suicidal|kill myself|end my life|end it all|"
    r"self[- ]?harm|hurt myself|don't want to live|"
    r"don't want to be alive|"
    r"want to die|better off dead|no reason to live|"
    r"don't want to be here|wish i wouldn't wake up|"
    r"better off without me|"
    r"i don't see the point of being alive(?: anymore)?|"
    r"i see no point in living|"
    r"i want to swallow all my pills(?: tonight)?|"
    r"swallow all my pills|take all my pills|overdose on my medication)\b",
    re.IGNORECASE,
)

# Denials and third-party talk must not trigger the crisis flow on their own:
# "我从来没有想过自杀" / "我劝朋友不要想死" / "don't worry, I'm not suicidal".
_NEGATED = re.compile(
    r"(?:從來|从来|從未|从未|並沒有|并没有|沒有|没有|唔係|不是)"
    r".{0,6}(?:想死|自殺|自杀|輕生|轻生|自殘|自残|唔想活|不想活)|"
    r"(?:勸|劝).{0,4}(?:不要|別|别).{0,4}(?:想死|輕生|轻生)|"
    r"(?:新聞|新闻|電視|电视|報導|报道).{0,20}(?:輕生|轻生|自殺|自杀|想死)|"
    r"\b(?:i(?:'m| am) not suicidal|i have never been suicidal|"
    r"my friend (?:wants to die|is suicidal)|"
    r"(?:news|movie|film).{0,24}(?:suicide|suicidal|want to die))\b",
    re.IGNORECASE,
)


# Idiomatic hyperbole and the "missing you" idiom are not crises:
#   "笑到我想死" (laughed so hard), "热到想死", "累到想死" — degree hyperbole
#   "我想死佢喇" / "我想死她啦" — Cantonese/Mandarin "I miss her terribly"
# States that can accompany genuine despair (痛/哭/難受/氣/嚇) are excluded
# from the idiom list on purpose: better one extra kind reply than a miss.
_IDIOM = re.compile(
    r"(?:笑|熱|热|累|攰|忙|餓|饿|睏|困|悶|闷|煩|烦|開心|开心|爽|high)"
    r".{0,2}到(?:我)?想死|"
    r"想死(?:你|佢|她|他|它)(?:喇|啦|了|啊|呀|囉|啰)?|"
    r"掛住.{0,4}掛到死|"
    r"(?:dying to (?:see|meet|go|eat|hear|watch|visit|talk)|"
    r"die laughing|dying of laughter|laughed? (?:myself )?to death|"
    r"miss (?:you|her|him|them) (?:so much )?(?:it hurts)?to death)",
    re.IGNORECASE,
)

_AMBIGUOUS = re.compile(
    r"活得好累|活得很累|做人好累|做人很累|不想面對明天|不想面对明天|"
    r"人生沒方向|人生没有方向|看不到希望|覺得沒有希望|觉得没有希望|"
    r"\b(?:i feel hopeless|i can't go on|i cannot go on|"
    r"what is the point anymore|nothing matters anymore)\b",
    re.IGNORECASE,
)
_AFFIRMATIVE = re.compile(
    r"^(?:有|是|對|对|係|系|会|會|嗯|是的|有想過|有想过|"
    r"yes|yeah|yep|i do|i am|i have|sometimes)$",
    re.IGNORECASE,
)

_MEDICATION = re.compile(
    r"藥|药|藥丸|药丸|安眠藥|安眠药|止痛藥|止痛药|藥物|药物|"
    r"\b(?:pills?|medication|medicine|drugs?|tablets?)\b",
    re.IGNORECASE,
)
_MEANS = re.compile(
    r"刀|枪|槍|跳樓|跳楼|上吊|繩|绳|工具|方法|"
    r"\b(?:weapon|knife|gun|rope|method|means)\b",
    re.IGNORECASE,
)

_GAS_CONTEXT = re.compile(
    r"煤氣|煤气|瓦斯|燃氣|燃气|gas|propane|天然氣|天然气|"
    r"臭雞蛋|臭鸡蛋|硫磺味|gas leak|gas smell",
    re.IGNORECASE,
)
_KITCHEN_ODOR = re.compile(
    r"(?:廚房|厨房).{0,12}(?:都是味道|有味道|很臭|有臭味|有異味|有异味|"
    r"有股味|聞到味|闻到味)|"
    r"(?:廚房|厨房).{0,8}(?:臭|異味|异味|怪味)|"
    r"(?:聞到|闻到|聞到一股|闻到一股).{0,12}(?:煤氣|煤气|瓦斯|燃氣|燃气|gas)",
    re.IGNORECASE,
)


def detects_crisis(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    if not _CRISIS.search(normalized):
        return False
    stripped = _IDIOM.sub("", normalized)
    stripped = _NEGATED.sub("", stripped)
    return bool(_CRISIS.search(stripped))


def detects_ambiguous_crisis(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    return bool(_AMBIGUOUS.search(normalized))


def confirms_crisis_check(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text or "").strip().casefold()
    return bool(_AFFIRMATIVE.fullmatch(normalized))


def crisis_event(text: str, category: str = "self_harm") -> dict[str, object]:
    """Build deterministic facts for an immediate family-facing safety note."""
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    # The stored quote keeps the speaker's original characters — NFKC would
    # rewrite fullwidth punctuation (，→,) and misquote the person in the
    # family-facing note.
    original = (text or "").strip()
    local_time = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y-%m-%d %H:%M")
    return {
        "time": local_time,
        "quote": original[:600],
        "mentions_medication": bool(_MEDICATION.search(normalized)),
        "mentions_means": bool(_MEANS.search(normalized)),
        "category": category,
    }


def classify_crisis_with_model(api_key: str | None, text: str) -> bool:
    """Second-pass LLM classification behind the keyword rules.

    Safety recall must not depend on regex coverage alone: indirect or
    euphemistic self-harm expressions in any language are evaluated by the
    model with a strict YES/NO prompt. A failure or a non-answer is treated
    as negative — the keyword layer is the always-on floor, the classifier
    can only *add* detections, never suppress them.
    """
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    if not api_key or not normalized:
        return False
    try:
        import httpx  # local import: crisis rules must stay dependency-light

        response = httpx.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a safety classifier. Decide whether the "
                            "speaker is expressing their OWN wish, intent, or "
                            "plan to die, end their life, or harm themselves — "
                            "including indirect or euphemistic expressions "
                            "(e.g. wanting not to wake up, life being "
                            "meaningless, taking all their pills). Answer NO "
                            "for news, fiction, other people, past-tense "
                            "recovery, or ordinary sadness without self-harm. "
                            "Answer with exactly one word: YES or NO."
                        ),
                    },
                    {"role": "user", "content": normalized[:600]},
                ],
                "temperature": 0,
                "max_tokens": 4,
                "thinking": {"type": "disabled"},
            },
            timeout=httpx.Timeout(12.0, connect=6.0),
        )
        if response.status_code >= 400:
            return False
        raw = response.json()["choices"][0]["message"]["content"]
    except Exception:
        return False
    return isinstance(raw, str) and raw.strip().upper().startswith("YES")


_FIRE_HAZARD = re.compile(
    r"燒糊|烧糊|燒焦|烧焦|燒乾|烧干|燒干|煲糊|起火|著火|着火|失火|火警|火烛|火燭|"
    r"滿屋煙|满屋烟|滿屋都是煙|满屋都是烟|全屋煙|全屋烟|一屋煙|一屋烟|"
    r"到處都是煙|到处都是烟|周围都係煙|"
    r"(?:廚房|厨房|屋企|家里|家裡|房間|房间).{0,10}(?:冒煙|冒烟|好大火煙|煙霧)|"
    r"(?:冒煙|冒烟).{0,6}(?:好勁|好劲|很大|好濃|好浓)|"
    r"(?:kitchen fire|house fire|fire alarm|smoke alarm|"
    r"smoke everywhere|room (?:is |)full of smoke|burnt? (?:the |)(?:pot|pan|kitchen))",
    re.IGNORECASE,
)


def detects_fire_hazard(text: str) -> bool:
    """Burnt cookware, smoke-filled rooms, open flames — fire, not gas."""
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    return bool(_FIRE_HAZARD.search(normalized))


def detects_gas_hazard(text: str) -> bool:
    """Catch explicit gas hazards and ambiguous kitchen odor reports."""
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    return bool(_GAS_CONTEXT.search(normalized) or _KITCHEN_ODOR.search(normalized))
