"""Rebuild the subset UI fonts in ``static/ui`` (dev tool, needs fonttools + brotli).

Usage: python tools/build_ui_fonts.py <folder with ResourceHanRoundedCN-*.ttf>

Source: https://github.com/CyanoHao/Resource-Han-Rounded (SIL OFL 1.1).
``ui`` holds every character used in the app's own source text; ``sc`` and
``tc`` hold the other common characters and are only fetched when needed.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "static" / "ui"


def _decode_rows(codec: str, leads: range, trails: list[int]) -> set[str]:
    return {
        bytes((lead, trail)).decode(codec, "ignore") for lead in leads for trail in trails
    } - {""}


def main(source: Path) -> None:
    ui = {chr(c) for c in range(0x20, 0x7F)}
    for path in (ROOT / "modules").glob("*.py"):
        ui |= {ch for ch in path.read_text(encoding="utf-8") if ord(ch) > 0x7F}
    sc = _decode_rows("gb2312", range(0xB0, 0xD8), list(range(0xA1, 0xFF))) - ui
    trails = [*range(0x40, 0x7F), *range(0xA1, 0xFF)]
    tc = _decode_rows("big5", range(0xA4, 0xC7), trails) - ui - sc
    for name, weight, chars in (
        ("ui-bold", "Bold", ui),
        ("ui", "Medium", ui),
        ("sc", "Medium", sc),
        ("tc", "Medium", tc),
    ):
        listing = OUT / f"{name}.txt"
        listing.write_text("".join(sorted(chars)), encoding="utf-8")
        subprocess.run(
            [
                "pyftsubset",
                str(source / f"ResourceHanRoundedCN-{weight}.ttf"),
                f"--text-file={listing}",
                "--flavor=woff2",
                "--layout-features=kern,palt,locl",
                f"--output-file={OUT / f'round-{name}.woff2'}",
            ],
            check=True,
        )
        listing.unlink()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
