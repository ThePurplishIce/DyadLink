"""Contract tests for the video-call component (HTML <-> JS <-> i18n)."""

import inspect
import re
from pathlib import Path

from modules import i18n, vision_component

JS_DIR = Path(__file__).resolve().parents[1] / "components" / "vision"


def _main_js() -> str:
    return (JS_DIR / "main.js").read_text(encoding="utf-8")


def test_every_selector_main_js_queries_exists_in_html() -> None:
    block = re.search(r"for \(const sel of \[(.*?)\]\)", _main_js(), re.S)
    assert block, "selector list not found in main.js"
    selectors = re.findall(r'"(\.dlv-[a-z-]+)"', block.group(1))
    assert len(selectors) > 20
    for selector in selectors:
        css_class = selector[1:]
        assert re.search(
            rf'class="[^"]*\b{re.escape(css_class)}\b', vision_component._VISION_HTML
        ), f"{selector} is queried by main.js but missing from the HTML"


def test_call_controls_present() -> None:
    html = vision_component._VISION_HTML
    for css_class in (
        "dlv-mic",
        "dlv-cam",
        "dlv-spk",
        "dlv-start",
        "dlv-stop",
        "dlv-avatar",
        "dlv-self-tile",
        "dlv-timer",
    ):
        assert css_class in html


def test_personal_change_summary_is_opt_in_and_aggregate_only() -> None:
    source = _main_js()
    assert "cfg.personalChangeEnabled === true" in source
    assert "visual: turnFace || undefined" in source
    assert "function summarizeTurnFace" in source
    assert "frames: frames.length" in source
    assert "pose_ratio: r3(poseRatio)" in source
    assert "lighting_ratio: r3(lightingRatio)" in source
    assert "clipping_ratio:" in source
    assert "periodicity_ratio = r3(periodicityRatio)" in source
    assert "getImageData" in source
    assert "now - brightnessSampleAt < 1000" in source


def test_mobile_performance_metrics_are_local_and_face_inference_is_capped() -> None:
    source = _main_js()
    assert "const FACE_INFERENCE_HZ = 15" in source
    assert "t - lastFaceInferenceAt >= FACE_INFERENCE_INTERVAL_MS" in source
    assert "replyAudio.onplaying" in source
    assert "replyLatencySamples.length > 30" in source
    assert "P50" in source and "P95" in source
    assert not re.search(r'setStateValue\([^)]*(?:latency|performance|fps)', source, re.I)


def test_component_js_bundles_avatar_before_main() -> None:
    js = vision_component._load_js()
    assert js.index("function createAvatar") < js.index("export default")
    # avatar.js is concatenated into one module, so it must stay free of
    # static import/export statements.
    avatar = (JS_DIR / "avatar.js").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(export|import)\s", avatar, re.M)


def test_component_and_greeting_strings_exist_in_every_language() -> None:
    source = inspect.getsource(vision_component._component_strings)
    keys = set(re.findall(r'tr\("([a-z_]+)"\)', source))
    keys |= {"call_greeting", "daily_topics"}
    assert "call_hangup" in keys
    for language, table in i18n._TEXT.items():
        missing = sorted(key for key in keys if key not in table)
        assert not missing, f"{language} is missing {missing}"


def test_cantonese_greeting_exists() -> None:
    assert "call_greeting_yue" in i18n._TEXT["zh-Hant"]


STATIC = Path(__file__).resolve().parents[1] / "static"


def _glb_json(path: Path) -> dict:
    import json
    import struct

    data = path.read_bytes()
    magic, version, _ = struct.unpack("<4sII", data[:12])
    assert (magic, version) == (b"glTF", 2)
    length, chunk_type = struct.unpack("<I4s", data[12:20])
    assert chunk_type == b"JSON"
    return json.loads(data[20 : 20 + length])


def test_avatar_model_is_a_vrm_with_lipsync_and_blink() -> None:
    doc = _glb_json(STATIC / "avatar.vrm")
    groups = doc["extensions"]["VRM"]["blendShapeMaster"]["blendShapeGroups"]
    presets = {group["presetName"] for group in groups}
    # a/i/u/e/o are the VRM0 vowel visemes three-vrm exposes as aa/ih/ou/ee/oh
    assert {"a", "i", "u", "e", "o", "blink"} <= presets
    assert (STATIC / "avatar.vrm").stat().st_size < 8 * 1024 * 1024


def test_avatar_vendor_bundle_and_license_present() -> None:
    bundle = (STATIC / "avatar-vendor.js").read_text(encoding="utf-8")
    assert "VRMLoaderPlugin" in bundle and "GLTFLoader" in bundle
    assert "VRMUtils" in bundle
    assert "CC0" in (STATIC / "AVATAR_LICENSE.md").read_text(encoding="utf-8")


def test_static_serving_enabled_for_avatar_assets() -> None:
    config = (Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml")
    assert "enableStaticServing = true" in config.read_text(encoding="utf-8")


def test_avatar_js_uses_local_assets_not_a_cdn() -> None:
    source = (JS_DIR / "avatar.js").read_text(encoding="utf-8")
    assert "cdn.jsdelivr" not in source and "unpkg.com" not in source
    assert "avatar-vendor.js" in source and "avatar.vrm" in source
    # Asset URLs must carry the deployment mount prefix: Community Cloud
    # serves the app under "/~/+/", and plain relative or root-absolute
    # "app/static" paths miss that prefix and hit an auth redirect. The
    # component frame URL always contains "/component/", so the prefix is
    # whatever came before it.
    assert "dlMountPrefix" in source
    assert '"/component/"' in source
    assert "/app/static/" in source
