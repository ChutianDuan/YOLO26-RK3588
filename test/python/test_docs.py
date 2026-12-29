"""Check the published Markdown without opening devices or running examples."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from urllib.parse import unquote, urlsplit

from edgevision import ROOT
from test.tools.distribution import GUIDES


# Stay out of local fixture, archive, build and media trees. An unpacked source
# distribution has the same documents and linked files but no Git metadata.
PAGES = ("README.md", "环境配置.md", "学习路线.md", "handbook/README.md",
         "yolo_run/README.md", "yolo_run/video/MULTI_VIDEO.md", "yolo_model_rknn/README.md")
PATTERNS = ("test/README.md", "test/analysis/*.md", "test/tools/trace/*.md", "handbook/*.md",
            "handbook/results/*.md", "yolo_run/deploy/*.md", "yolo_model_rknn/*/*.md", "model_lab/*.md")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*([^\s]*)")
LINK = re.compile(r'\]\(\s*(<[^>]+>|[^\s)]+)|^ {0,3}\[[^]]+\]:\s*(<[^>]+>|\S+)'
                  r'|<(?:img|a|source)\s+[^>]*?\b(?:src|href)=["\']([^"\']+)["\']', re.I)


def _read_page(path: Path) -> tuple[dict[int, str], list[tuple[int, str, str]]]:
    """Keep prose and fenced examples separate, retaining source line numbers."""
    prose, examples = {}, []
    marker = ""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if marker:
            if line.strip().startswith(marker) and not line.strip().strip(marker[0]):
                examples.append((start, language, "\n".join(body) + "\n"))
                marker = ""
            else:
                body.append(line)
        elif match := FENCE.match(line):
            marker, language = match[1], match[2].lower()
            start, body = number, []
        else:
            prose[number] = line
    if marker:
        raise AssertionError(f"{path.relative_to(ROOT)}:{start} unclosed {marker}")
    return prose, examples


def _anchors(prose: dict[int, str]) -> set[str]:
    """GitHub-style fragments for this project's ATX headings, including Chinese."""
    anchors = set()
    for line in prose.values():
        anchors.update(re.findall(r'<(?:a|h[1-6])\s+(?:id|name)=["\']([^"\']+)', line))
        if heading := re.match(r"^ {0,3}#{1,6}\s+(.+)", line):
            title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", heading[1]).strip().lower()
            base = re.sub(r"[^\w -]", "", title).replace(" ", "-")
            name, i = base, 0
            while name in anchors:
                i += 1
                name = f"{base}-{i}"
            anchors.add(name)
    return anchors


def _invalid_number(token: str) -> None:
    raise ValueError(f"invalid JSON number {token}")


class PublishedDocs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pages = {ROOT / name for name in (*PAGES, *GUIDES)}
        for pattern in PATTERNS:
            pages.update(ROOT.glob(pattern))
        cls.pages = {page: _read_page(page) for page in sorted(pages)}

    def test_distinct_pages_and_table_widths(self) -> None:
        seen = {}
        for page, (prose, _) in self.pages.items():
            content = page.read_bytes()
            self.assertNotIn(content, seen, f"duplicate pages: {page} and {seen.get(content)}")
            seen[content] = page
            width = 0
            for number, line in prose.items():
                if not line.startswith("|"):
                    width = 0
                    continue
                columns = len(re.findall(r"(?<!\\)\|", line))
                if width:
                    self.assertEqual(columns, width, f"{page.relative_to(ROOT)}:{number} table width")
                width = columns

    def test_local_links_and_distribution(self) -> None:
        references = {page.relative_to(ROOT): str(page.relative_to(ROOT)) for page in self.pages}
        links = {page: set() for page in self.pages}
        for page, (prose, _) in self.pages.items():
            for number, line in prose.items():
                # Inline code often documents optional board-local files.
                for match in LINK.finditer(re.sub(r"`[^`]*`", "", line)):
                    raw = next(s for s in match.groups() if s).strip("<>")
                    link = urlsplit(raw)
                    if link.scheme in {"https", "http", "mailto"} or link.netloc:
                        continue
                    where = f"{page.relative_to(ROOT)}:{number}"
                    with self.subTest(at=where, link=raw):
                        path = Path(unquote(link.path))
                        self.assertFalse(link.scheme or path.is_absolute(), "use a repository-relative link")
                        target = (page.parent / path).resolve() if link.path else page
                        self.assertTrue(target.is_relative_to(ROOT), "link escapes the repository")
                        self.assertTrue(target.exists(), f"missing file or directory {target.relative_to(ROOT)}")
                        references.setdefault(target.relative_to(ROOT), where)
                        if target in self.pages:
                            links[page].add(target)
                        if link.fragment and target.suffix.lower() == ".md":
                            headings = self.pages[target][0] if target in self.pages else _read_page(target)[0]
                            self.assertIn(unquote(link.fragment), _anchors(headings))

        # A valid link on an orphaned page should not hide an unreachable guide.
        visited, pending = set(), [ROOT / "README.md"]
        while pending:
            page = pending.pop()
            if page not in visited:
                visited.add(page)
                pending.extend(links[page] - visited)
        guides = {ROOT / name for name in GUIDES} | set((ROOT / "test/analysis").glob("*.md"))
        self.assertFalse(guides - visited, f"unreachable from README.md: {guides - visited}")

        # Check only referenced paths. Include new, not-yet-staged files while
        # rejecting ignored local files which happen to exist on the board.
        if (ROOT / ".git").exists() and shutil.which("git"):
            names = b"".join(str(name).encode() + b"\0" for name in references)
            result = subprocess.run(["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "-z", "--stdin"],
                                    cwd=ROOT, input=names, capture_output=True, timeout=10)
            self.assertIn(result.returncode, (0, 1), result.stderr.decode(errors="replace"))
            ignored = [Path(name.decode()) for name in result.stdout.split(b"\0") if name]
            self.assertFalse(ignored, "\n".join(f"{references[name]} links to ignored {name}" for name in ignored))

    def test_shell_and_json_examples(self) -> None:
        for page, (_, examples) in self.pages.items():
            for number, language, text in examples:
                with self.subTest(at=f"{page.relative_to(ROOT)}:{number}", language=language):
                    if language in {"bash", "sh"}:
                        # Parse each block independently. No inherited BASH_ENV,
                        # startup scripts, expansion or execution of commands.
                        result = subprocess.run(["/usr/bin/bash", "--noprofile", "--norc", "-n"],
                                                env={"PATH": "/usr/bin:/bin"}, input=text, text=True,
                                                capture_output=True, timeout=5)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertFalse(result.stderr, result.stderr)  # e.g. unterminated here-doc
                    elif language in {"json", "jsonl"}:
                        for value in (text.splitlines() if language == "jsonl" else [text]):
                            json.loads(value, parse_constant=_invalid_number)
