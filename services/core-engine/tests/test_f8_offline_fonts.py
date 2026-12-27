import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
APP_DIR = REPO_ROOT / "apps" / "web" / "src" / "app"


def test_f8_layout_uses_local_fonts_only_and_woff2_assets_exist():
    layout = (APP_DIR / "layout.tsx").read_text(encoding="utf-8")
    assert "next/font/google" not in layout
    assert "next/font/local" in layout

    font_paths = re.findall(r'path:\s*["\'](\./fonts/[^"\']+\.woff2)["\']', layout)
    assert len(font_paths) >= 2, f"Expected at least 2 local woff2 font files in layout.tsx, found {font_paths}"
    for rel in font_paths:
        target = (APP_DIR / rel).resolve()
        assert target.is_file(), f"Missing bundled font file: {target}"
        assert target.stat().st_size > 1000
