"""Parse an Azerbaijani law .docx from e-qanun.az into one JSON record per article (part, chapter, title, text).

Written for the Tax Code (Vergi Məcəlləsi), the only law so far; the article/chapter/part patterns follow
e-qanun.az layout. The "code" field is still fixed to "vergi".

Usage: python -m azqanun.corpus.parse_law [data/raw/vergi_mecellesi.docx] [data/clean/vergi_articles.jsonl]
"""
import re
import sys

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from azqanun.common.io import write_jsonl

ARTICLE_RE = re.compile(r"^Maddə\s+(\d+(?:-\d+)?)\.\s*(.*)$")
CHAPTER_RE = re.compile(r"^(?:([IVXLC]+)\s+fəsil|Fəsil\s+([IVXLC]+))\.?$")
PART_RE = re.compile(r"^(Ümumi|Xüsusi) hissə$")
END_MARKERS = ("İSTİFADƏ OLUNMUŞ MƏNBƏ SƏNƏDLƏRİNİN SİYAHISI",)


def iter_blocks(document):
    """Yield paragraphs and tables in document order."""
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


def table_to_text(table):
    rows = []
    for row in table.rows:
        cells = []
        for c in row.cells:
            t = " ".join(c.text.split())
            if not cells or cells[-1] != t:  # merged cells repeat their text
                cells.append(t)
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse(path):
    document = docx.Document(path)
    articles, cur = [], None
    part = chapter = chapter_title = None
    expect_chapter_title = False

    for block in iter_blocks(document):
        if isinstance(block, Table):
            if cur is not None:
                cur["lines"].append(table_to_text(block))
            continue
        text = " ".join(block.text.split())
        if not text:
            continue
        if text in END_MARKERS:
            break
        if PART_RE.match(text):
            part = text
            continue
        m = CHAPTER_RE.match(text)
        if m:
            chapter = m.group(1) or m.group(2)
            expect_chapter_title = True
            continue
        if expect_chapter_title:
            chapter_title = text
            expect_chapter_title = False
            continue
        m = ARTICLE_RE.match(text)
        if m:
            cur = {
                "code": "vergi",
                "article_id": m.group(1),
                "title": m.group(2).strip(),
                "part": part,
                "chapter": chapter,
                "chapter_title": chapter_title,
                "lines": [],
            }
            articles.append(cur)
            continue
        if cur is not None:
            cur["lines"].append(text)

    for a in articles:
        a["text"] = "\n".join(a.pop("lines"))
        a["repealed"] = bool(re.fullmatch(r"\(?\s*[Çç]ıxarılıb\.?\s*\)?\.?", a["title"] + a["text"].strip()) or (a["text"].strip() == "" and "ıxarılıb" in a["title"]))
        a["n_chars"] = len(a["text"])
    return articles


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    src = argv[0] if len(argv) > 0 else "data/raw/vergi_mecellesi.docx"
    dst = argv[1] if len(argv) > 1 else "data/clean/vergi_articles.jsonl"
    arts = parse(src)
    write_jsonl(dst, arts)
    print(f"{len(arts)} articles -> {dst}")


if __name__ == "__main__":
    main()
