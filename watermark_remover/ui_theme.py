"""Look of the Gradio UI: theme, stylesheet and page head."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path
from typing import Any
from urllib.parse import quote

ASSETS = Path(__file__).parent / "assets"

_ICONS = {
    "main": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M3 15h18M8 4v16M16 4v16"/>',
    "batch": '<rect x="3" y="8" width="13" height="12" rx="2"/><path d="M7 8V6a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-3"/>',
    "settings": '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M5.3 18.7l2.1-2.1M16.6 7.4l2.1-2.1"/>',
    "report": '<path d="M4 20V10M9 20V4M14 20v-8M19 20V7M2.5 20.5h19"/>',
    "about": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.5v.1"/>',
    "play": '<path d="M7 4.5v15l12-7.5z"/>',
    "test": '<path d="M9 3v6l-5 9.500A1.700 1.700 0 0 0 5.500 21h13a1.700 1.700 0 0 0 1.500-2.500L15 9V3M7.500 3h9M7 15h10"/>',
    "stop": '<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6M15 9l-6 6"/>',
    "check": '<path d="m4.5 12.5 5 5 10-11"/>',
    "brush": '<path d="M9.500 14.500 19.200 4.800a1.700 1.700 0 0 0-2.400-2.400L7 12.100M9.500 14.500a3.500 3.500 0 0 1-3.500 6c-1.500 0-3-.5-3.500-1 1.500-.3 1.500-1.500 1.500-2.500a3 3 0 0 1 3-4.900z"/>',
    "text": '<path d="M4 7V4.500h16V7M12 4.500v15M9 19.500h6"/>',
    "compare": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M12 2.500v19"/>',
    "find": '<circle cx="10.500" cy="10.500" r="6.500"/><path d="m15.500 15.500 5 5M10.500 7.500v6M7.500 10.500h6"/>',
    "reset": '<path d="M4 12a8 8 0 0 1 14-5.3L20 9M20 4v5h-5M20 12a8 8 0 0 1-14 5.3L4 15M4 20v-5h5"/>',
    "folder": '<path d="M3 6.5A1.5 1.5 0 0 1 4.500 5H9l2 2.500h8.500A1.500 1.500 0 0 1 21 9v9a1.500 1.500 0 0 1-1.500 1.500h-15A1.500 1.500 0 0 1 3 18z"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
    "file": '<path d="M6 2.500h8L19 7.500v14H6zM14 2.500v5h5"/>',
    "upload": '<path d="M12 15V4M7.500 8 12 3.500 16.500 8M4 14v5.500h16V14"/>',
    "github": '<path d="M9 19c-4 1.300-4-2-6-2.500M15 21v-3.500c0-1 .1-1.400-.5-2 2.800-.3 5.500-1.400 5.500-6a4.600 4.600 0 0 0-1.300-3.200 4.200 4.200 0 0 0-.1-3.200s-1.100-.3-3.500 1.300a12 12 0 0 0-6.200 0C6.500 2.800 5.400 3.100 5.400 3.100a4.200 4.200 0 0 0-.1 3.200A4.600 4.600 0 0 0 4 9.500c0 4.600 2.700 5.700 5.500 6-.6.6-.6 1.200-.5 2V21"/>',
}


def _mask(name: str) -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>'
    )
    return f'url("data:image/svg+xml,{quote(svg)}")'


def _icon_rules() -> str:
    rules = [f".i-{name}::before {{ --icon: {_mask(name)}; }}" for name in _ICONS]
    for position, name in enumerate(("main", "batch", "settings", "report", "about"), start=1):
        rules.append(
            f"#tabs > .tab-wrapper button[role=tab]:nth-of-type({position})::before "
            f"{{ --icon: {_mask(name)}; }}"
        )
    rules.append(f"#upload button::before {{ --icon: {_mask('upload')}; }}")
    rules.append(f"#preflight {{ --icon-check: {_mask('check')}; }}")
    return "\n".join(rules)


def _font_face(file_name: str, unicode_range: str) -> str:
    """Embed the typeface, so the UI needs no connection to a font service."""
    data = b64encode((ASSETS / file_name).read_bytes()).decode("ascii")
    return (
        '@font-face { font-family: "Instrument Sans"; font-weight: 400 700; font-display: swap; '
        f'src: url("data:font/woff2;base64,{data}") format("woff2"); '
        f"unicode-range: {unicode_range}; }}"
    )


APP_CSS = "\n".join(
    [
        _font_face("instrument-sans-latin.woff2", "U+0000-00FF, U+2000-206F, U+20AC, U+2122"),
        _font_face("instrument-sans-latin-ext.woff2", "U+0100-02BA, U+1E00-1E9F, U+20A0-20AB"),
        (ASSETS / "app.css").read_text(encoding="utf-8"),
        _icon_rules(),
    ]
)
COMPARE_JS = (ASSETS / "compare.js").read_text(encoding="utf-8")
COMPARE_HTML = """
<div class="comparison">
  <canvas></canvas>
  <span class="edge" aria-hidden="true"></span>
  <input class="divider-handle" type="range" min="0" max="100" step="0.1" value="50"
    aria-label="Divider between before and after">
</div>
<div class="comparison-sides" aria-hidden="true"><span>◂ Before</span><span>After ▸</span></div>
<div class="comparison-bar">
  <button type="button" class="toggle">Play</button>
  <input class="position" type="range" min="0" max="1000" value="0" aria-label="Position in the video">
</div>
"""
LOGO_SVG = (ASSETS / "logo.svg").read_text(encoding="utf-8")
FAVICON = ASSETS / "favicon.png"

# The design is light only, so do not let Gradio follow a dark system setting.
APP_HEAD = """
<script>
(() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url);
  }
})();
</script>
"""


def build_theme(gr: Any) -> Any:
    def fonts(*names: str) -> list[Any]:
        return [gr.themes.Font(name) for name in names]

    return gr.themes.Default(
        primary_hue="blue",
        neutral_hue="slate",
        font=fonts("Instrument Sans", "Segoe UI", "system-ui", "sans-serif"),
        font_mono=fonts("Cascadia Mono", "Consolas", "monospace"),
    ).set(slider_color="#2257e7", checkbox_background_color_selected="#2257e7")
