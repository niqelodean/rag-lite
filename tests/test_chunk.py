import json
from pathlib import Path

from chunk import (build_chunks, clean_markdown, merge_small, should_skip,
                   split_into_sections, split_too_long)


# --- split_into_sections ---------------------------------------------------

def test_splits_on_h2_and_h3_headings():
    text = "## One\nbody one\n### Two\nbody two"
    sections = split_into_sections(text)
    assert sections == ["## One\nbody one", "### Two\nbody two"]


def test_does_not_split_on_h1_or_h4():
    text = "## One\n# not a split\n#### also not a split\nbody"
    sections = split_into_sections(text)
    assert len(sections) == 1


def test_keeps_text_before_first_heading_as_its_own_section():
    text = "intro line\n\n## First\nbody"
    sections = split_into_sections(text)
    assert len(sections) == 2
    assert sections[0].startswith("intro line")
    assert sections[1].startswith("## First")


def test_empty_text_gives_single_empty_section():
    assert split_into_sections("") == [""]


# --- split_too_long --------------------------------------------------------

def test_short_section_is_returned_unchanged():
    assert split_too_long("short text", max_chars=100) == ["short text"]


def test_long_section_splits_on_paragraph_boundaries():
    para = "x" * 40
    section = "\n\n".join([para] * 10)

    pieces = split_too_long(section, max_chars=100)

    assert len(pieces) > 1
    assert all(len(p) <= 100 for p in pieces)
    # No text is lost or reordered: pieces rejoin into the original section.
    assert "\n\n".join(pieces) == section


def test_oversized_paragraph_is_split_on_lines():
    block = "\n".join(["y" * 40] * 10)  # one paragraph, no blank lines
    pieces = split_too_long(block, max_chars=100)
    assert len(pieces) > 1
    assert all(len(p) <= 100 for p in pieces)
    assert "\n".join(pieces) == block


def test_single_oversized_line_is_kept_whole():
    line = "y" * 300
    assert split_too_long(line, max_chars=100) == [line]


def test_headings_inside_code_fences_do_not_split():
    text = "## Real\n```bash\n## not a heading\n```\n## Second\nbody"
    sections = split_into_sections(text)
    assert [s.split("\n")[0] for s in sections] == ["## Real", "## Second"]


# --- clean_markdown --------------------------------------------------------

def test_clean_markdown_removes_front_matter_includes_comments_and_images():
    text = (
        "---\ntitle: x\n---\n"
        "<!-- markdownlint-disable -->\n"
        "--8<-- [start:installation]\n"
        "Real prose\n"
        '--8<-- "docs/foo.inc.md:bar"\n'
        "![diagram](../assets/x.png)\n"
        "--8<-- [end:installation]\n"
    )
    assert clean_markdown(text) == "Real prose\n"


def test_clean_markdown_keeps_admonition_and_tab_words():
    text = '!!! warning "Careful"\n    body\n=== "CUDA"\n    pip install vllm\n'
    out = clean_markdown(text)
    assert "**Warning:** Careful" in out
    assert "**CUDA:**" in out
    assert "!!!" not in out and "===" not in out


# --- merge_small / should_skip ---------------------------------------------

def test_merge_small_folds_heading_only_piece_into_previous():
    big = "a" * 300
    assert merge_small([big, "### Tiny"], min_chars=50, max_chars=1000) == [big + "\n\n### Tiny"]


def test_merge_small_carries_leading_tiny_piece_forward():
    big = "b" * 300
    assert merge_small(["## Tiny", big], min_chars=50, max_chars=1000) == ["## Tiny\n\n" + big]


def test_should_skip_non_doc_folders_and_templates():
    assert should_skip("api/README.md")
    assert should_skip("community/sponsors.md")
    assert should_skip("README.md")
    assert should_skip("getting_started/installation/device.template.md")
    assert not should_skip("features/quantization/fp8.md")
    assert not should_skip("getting_started/installation/gpu.cuda.inc.md")


# --- build_chunks ----------------------------------------------------------

def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _run_build_chunks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build_chunks("data/docs")
    with open(tmp_path / "data" / "chunks.json", encoding="utf-8") as f:
        return json.load(f)


def test_build_chunks_sets_source_and_heading(tmp_path, monkeypatch):
    docs = tmp_path / "data" / "docs"
    _write(
        docs / "features" / "path-params.md",
        "Intro text " * 20 + "\n\n## Path Parameters\n\n" + "Some text " * 20
        + "\n\n### Types\n\n" + "More text " * 20 + "\n",
    )

    chunks = _run_build_chunks(tmp_path, monkeypatch)

    assert {c["source"] for c in chunks} == {"features/path-params.md"}
    # Text before the first heading falls back to the file name as its heading.
    assert [c["heading"] for c in chunks] == ["path-params", "Path Parameters", "Types"]
    assert all(set(c) == {"text", "source", "heading"} for c in chunks)


def test_build_chunks_skips_non_doc_folders(tmp_path, monkeypatch):
    docs = tmp_path / "data" / "docs"
    _write(docs / "features" / "keep.md", "## Keep me\n\n" + "real prose " * 30 + "\n")
    _write(docs / "community" / "sponsors.md", "## Sponsors\n\n" + "thanks " * 30 + "\n")
    _write(docs / "api" / "README.md", "## API\n\n" + "stub " * 30 + "\n")

    chunks = _run_build_chunks(tmp_path, monkeypatch)

    assert {c["source"] for c in chunks} == {"features/keep.md"}


def test_build_chunks_splits_long_sections(tmp_path, monkeypatch):
    docs = tmp_path / "data" / "docs"
    long_body = "\n\n".join(["word " * 100] * 10)  # well over 1500 chars
    _write(docs / "big.md", "## Big\n\n" + long_body + "\n")

    chunks = _run_build_chunks(tmp_path, monkeypatch)

    assert len(chunks) > 1
    assert all(c["source"] == "big.md" for c in chunks)
