"""静态前端一致性测试：文件存在、DOM id 对齐、无 innerHTML、无假 Key。"""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

from agent.tools import build_registry
from tests.support import KNOWLEDGE_DIR, cleanup, make_temp_dir

WEB_DIR = Path(__file__).resolve().parent.parent / "agent" / "web"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.scripts: list[str] = []
        self.stylesheets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        if attr.get("id"):
            self.ids.add(str(attr["id"]))
        if tag == "script" and attr.get("src"):
            self.scripts.append(str(attr["src"]))
        if tag == "link" and attr.get("rel") == "stylesheet" and attr.get("href"):
            self.stylesheets.append(str(attr["href"]))


class WebAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        cls.js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        cls.css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
        parser = _IdCollector()
        parser.feed(cls.html)
        cls.parser = parser

    def test_assets_exist_and_are_referenced(self) -> None:
        self.assertIn("/static/app.js", self.parser.scripts)
        self.assertIn("/static/styles.css", self.parser.stylesheets)
        self.assertTrue((WEB_DIR / "app.js").is_file())
        self.assertTrue((WEB_DIR / "styles.css").is_file())
        self.assertTrue((WEB_DIR / "favicon.svg").is_file())

    def test_all_js_id_selectors_exist_in_html(self) -> None:
        selectors = set(re.findall(r'\$\("#([A-Za-z0-9_-]+)"\)', self.js))
        self.assertGreater(len(selectors), 20)
        missing = selectors - self.parser.ids
        self.assertEqual(missing, set())

    def test_js_avoids_innerhtml_and_uses_dom_text(self) -> None:
        # 教学注释里会提到 innerHTML 这个词，因此先去掉注释，再检查真正
        # 可执行代码中没有使用 innerHTML。
        without_comments = re.sub(r"/\*.*?\*/", "", self.js, flags=re.DOTALL)
        without_comments = re.sub(r"//[^\n]*", "", without_comments)
        self.assertNotIn("innerHTML", without_comments)
        self.assertIn("textContent", self.js)
        self.assertIn("createElement", self.js)

    def test_csp_meta_design_has_no_inline_script(self) -> None:
        self.assertNotRegex(self.html, r"<script(?![^>]*src=)[^>]*>")
        self.assertIn("[hidden]", self.css)

    def test_tool_labels_match_registry(self) -> None:
        tmp = make_temp_dir()
        self.addCleanup(cleanup, tmp)
        registry, _ = build_registry(tmp, KNOWLEDGE_DIR)
        names = set(registry.names)
        labels = set(re.findall(r"^\s{4}([a-z_]+): \{ glyph:", self.js, re.MULTILINE))
        self.assertEqual(labels, names)

    def test_no_real_api_key_like_secret_in_source(self) -> None:
        # A real-looking key would be sk- followed by 20+ characters.  The
        # .env.example only contains the literal placeholder.
        pattern = re.compile(r"sk-[A-Za-z0-9]{20,}")
        offenders = []
        for path in PROJECT_ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".py", ".js", ".html", ".md", ".toml", ".env", ".example"}:
                continue
            if any(part in {".git", "__pycache__", "data"} for part in path.parts):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if pattern.search(text):
                offenders.append(path.relative_to(PROJECT_ROOT).as_posix())
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
