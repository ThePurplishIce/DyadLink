import streamlit as st

from modules.i18n import get_ui_language, tr
from modules.research_data import (
    ACOUSTIC_PAPER_CITATION,
    ACOUSTIC_PAPER_DOI,
    PAPER_CITATION,
    PAPER_DOI,
    build_c_index_figure,
)
from modules.ui import render_brand


_USER_COPY = {
    "zh-Hant": {
        "title": "研究結果，用生活話來說",
        "slogan": "多一份熟悉的觀察，讓生活變化更容易被看見。",
        "story": (
            "研究團隊先看常見健康資料，再看看「有沒有取得熟悉者填寫的問卷」，"
            "最後再加入問卷分數。三種資料組合的研究表現依序提高。"
        ),
        "scale": "C-index 是研究用來衡量「分辨能力」的指標，0.5 等於隨機猜測，1.0 是完美分辨。以下是三種資料組合的原始數值（長條僅方便比較）。",
        "step_base": "常見健康資料｜C-index 0.680",
        "step_availability": "有無熟悉者問卷｜C-index 0.733",
        "step_ecog": "再加入問卷分數｜C-index 0.758",
        "caveat": "這些是群體研究結果，不是任何個人的分數，也不能用來判斷個人狀況。",
        "analogy_title": "多一份觀察，像多一個生活視角",
        "analogy": (
            "就像本人分享日常，再由熟悉你的人補上一份問卷，研究團隊便多一個角度。"
            "這項研究比較的是問卷資料是否取得。"
        ),
        "academic_toggle": "研究細節與出處（點擊展開）",
        "academic_heading": "研究依據",
        "academic_values": (
            "**M2：0.680 → 加入配對資料可得性：0.733 → M3：0.758**\n\n"
            "配對資料可得性增量：ΔC = 0.052（95% CI：0.023–0.082）  \n"
            "再加入 ECog 分數的增量：ΔC = 0.026（95% CI：0.007–0.045）"
        ),
        "acoustic_heading": "聲學指標依據",
        "acoustic_note": (
            "本產品語音面板計算的停頓比例、停頓時長與音調變異度（F0 標準差），"
            "沿用下列奠基性研究驗證的語音數位表型：敘事語音中的聲學與語言特徵"
            "可區分阿茲海默症患者，其中停頓與語速特徵是重要預測因子。"
        ),
    },
    "zh-Hans": {
        "title": "研究结果，用生活话来说",
        "slogan": "多一份熟悉的观察，让生活变化更容易被看见。",
        "story": (
            "研究团队先看常见健康资料，再看看“是否取得熟悉者填写的问卷”，"
            "最后再加入问卷分数。三种资料组合的研究表现依次提高。"
        ),
        "scale": "C-index 是研究用来衡量「分辨能力」的指标，0.5 等于随机猜测，1.0 是完美分辨。以下是三种资料组合的原始数值（长条仅方便比较）。",
        "step_base": "常见健康资料｜C-index 0.680",
        "step_availability": "有无熟悉者问卷｜C-index 0.733",
        "step_ecog": "再加入问卷分数｜C-index 0.758",
        "caveat": "这些是群体研究结果，不是任何个人的分数，也不能用来判断个人状况。",
        "analogy_title": "多一份观察，像多一个生活视角",
        "analogy": (
            "就像本人分享日常，再由熟悉你的人补上一份问卷，研究团队便多一个角度。"
            "这项研究比较的是问卷资料是否取得。"
        ),
        "academic_toggle": "研究细节与出处（点击展开）",
        "academic_heading": "研究依据",
        "academic_values": (
            "**M2：0.680 → 加入配对资料可得性：0.733 → M3：0.758**\n\n"
            "配对资料可得性增量：ΔC = 0.052（95% CI：0.023–0.082）  \n"
            "再加入 ECog 分数的增量：ΔC = 0.026（95% CI：0.007–0.045）"
        ),
        "acoustic_heading": "声学指标依据",
        "acoustic_note": (
            "本产品语音面板计算的停顿比例、停顿时长与音调变异度（F0 标准差），"
            "沿用下列奠基性研究验证的语音数字表型：叙事语音中的声学与语言特征"
            "可区分阿尔茨海默症患者，其中停顿与语速特征是重要预测因子。"
        ),
    },
    "en": {
        "title": "The research, in everyday language",
        "slogan": "A familiar perspective can help make everyday changes easier to see.",
        "story": (
            "Researchers first used common health information, then checked whether a "
            "paired questionnaire from someone familiar was available, and finally added "
            "the questionnaire scores. The group-level model results increased at each step."
        ),
        "scale": "C-index measures how well a model distinguishes outcomes: 0.5 is chance, 1.0 is perfect. Below are the raw values for the three data setups (bars only aid comparison).",
        "step_base": "Common health information · C-index 0.680",
        "step_availability": "Paired questionnaire available · C-index 0.733",
        "step_ecog": "Questionnaire scores added · C-index 0.758",
        "caveat": "These are group-level research results — not any individual's score, and cannot judge any person.",
        "analogy_title": "Another questionnaire adds another view of daily life",
        "analogy": (
            "Like hearing someone's own account and also having a questionnaire from someone "
            "who knows them, researchers get another perspective. The study compared whether "
            "paired data were available."
        ),
        "academic_toggle": "Study details and sources (expand)",
        "academic_heading": "Research basis",
        "academic_values": (
            "**M2: 0.680 → with paired-data availability: 0.733 → M3: 0.758**\n\n"
            "Availability increment: ΔC = 0.052 (95% CI: 0.023–0.082)  \n"
            "Additional increment from ECog scores: ΔC = 0.026 (95% CI: 0.007–0.045)"
        ),
        "acoustic_heading": "Basis for the acoustic metrics",
        "acoustic_note": (
            "The pause ratio, pause duration and pitch variability (F0 SD) shown in "
            "the speech panel follow the vocal digital phenotype validated in the "
            "landmark study below: acoustic and linguistic features of narrative "
            "speech distinguish Alzheimer's disease, with pause and speech-rate "
            "features among the strongest predictors."
        ),
    },
}


def _copy(key: str) -> str:
    return _USER_COPY[get_ui_language()][key]


def main() -> None:
    render_brand(tr("dashboard_brand"))
    st.page_link(
        "modules/home.py",
        label=tr("back_home"),
        icon=":material/chat:",
    )
    st.markdown(
        """
        <style>
        .research-hero {
            padding: clamp(1.4rem, 4vw, 2.6rem);
            border: 1px solid #8a5a34;
            border-radius: 1.4rem;
            background:
                radial-gradient(ellipse 60% 80% at 92% 40%, rgba(255, 203, 71, 0.25), transparent 70%),
                linear-gradient(135deg, #ffffff 0%, #fff8e4 100%);
            box-shadow: 0 24px 70px rgba(106, 66, 34, 0.2);
        }
        .research-hero h1 {
            margin: 0 0 0.8rem;
            color: #43291a;
            font-size: clamp(2rem, 5vw, 3.2rem);
            line-height: 1.15;
            letter-spacing: -0.03em;
        }
        .research-hero p {
            max-width: 850px;
            margin: 0;
            color: #6b4c36;
            font-size: clamp(1.05rem, 2vw, 1.25rem);
            line-height: 1.7;
        }
        .research-slogan {
            margin: 1.8rem 0 0.5rem;
            background: linear-gradient(100deg, #2a6115, #3f8a24 55%, #8a5a34);
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: clamp(1.65rem, 3.5vw, 2.4rem);
            font-weight: 800;
            line-height: 1.25;
        }
        .research-scale-note {
            color: #6b4c36;
            font-size: 1rem;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<section class="research-hero"><h1>{_copy("title")}</h1>'
        f'<p>{_copy("story")}</p></section>'
        f'<div class="research-slogan">{_copy("slogan")}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(_copy("scale"))
    for value, key in (
        (68, "step_base"),
        (73, "step_availability"),
        (76, "step_ecog"),
    ):
        st.progress(value, text=_copy(key))
    st.markdown(f'<p class="research-scale-note">{_copy("caveat")}</p>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(f"### {_copy('analogy_title')}")
        st.write(_copy("analogy"))

    with st.expander(_copy("academic_toggle"), expanded=False):
        st.markdown(f"### {_copy('academic_heading')}")
        st.markdown(PAPER_CITATION)
        st.markdown(f"[{tr('paper_link')}]({PAPER_DOI})")
        st.markdown(_copy("academic_values"))
        st.plotly_chart(
            build_c_index_figure(
                high_contrast=bool(
                    (st.session_state.get("a11y") or {}).get("contrast")
                )
            ),
            width="stretch",
            config={"displayModeBar": False, "responsive": True},
            key="c_index_decomposition",
        )
        st.caption(tr("rounding_note"))
        st.write(tr("paper_summary"))
        st.divider()
        st.markdown(f"### {_copy('acoustic_heading')}")
        st.markdown(ACOUSTIC_PAPER_CITATION)
        st.markdown(f"[{tr('paper_link')}]({ACOUSTIC_PAPER_DOI})")
        st.write(_copy("acoustic_note"))


if __name__ == "__main__":
    main()
