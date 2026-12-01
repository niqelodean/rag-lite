import json
import re
from pathlib import Path, PurePosixPath

MAX_CHARS = 1500
MIN_CHARS = 150  # smaller pieces are merged into a neighbour

# vLLM docs folders that are not documentation prose: auto-generated API
# stubs, community/governance pages, and the mkdocs build helpers.
SKIP_TOP_DIRS = {"api", "community", "governance", "examples", "mkdocs", "assets"}


def should_skip(rel_path):
    parts = PurePosixPath(rel_path).parts
    if parts[0] in SKIP_TOP_DIRS:
        return True
    if rel_path == "README.md":
        return True
    return rel_path.endswith(".template.md")


_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_SNIPPET_LINE = re.compile(r"^\s*(#\s*)?--8<--.*$", re.MULTILINE)
_IMAGE_LINE = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)\s*$", re.MULTILINE)
_ADMONITION = re.compile(r'^(\s*)(?:!!!|\?\?\?\+?)\s+(\w+)(?:\s+"([^"]*)")?\s*$', re.MULTILINE)
_TAB = re.compile(r'^(\s*)===\s+"([^"]*)"\s*$', re.MULTILINE)


def clean_markdown(text):
    """Remove mkdocs-only syntax that would otherwise end up in the index.

    Front matter, include directives (`--8<--`), HTML comments and image-only
    lines carry no searchable prose. Admonition and tab markers are rewritten
    as plain labels ("Note: Title", "CUDA:") so the words stay searchable.
    """
    text = _FRONT_MATTER.sub("", text, count=1)
    text = _HTML_COMMENT.sub("", text)
    text = _SNIPPET_LINE.sub("", text)
    text = _IMAGE_LINE.sub("", text)

    def admonition(m):
        label = m.group(2).capitalize()
        title = m.group(3)
        return f"{m.group(1)}**{label}:** {title}" if title else f"{m.group(1)}**{label}:**"

    text = _ADMONITION.sub(admonition, text)
    text = _TAB.sub(lambda m: f"{m.group(1)}**{m.group(2)}:**", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def split_into_sections(text):
    lines = text.split("\n")
    sections = []
    current = []
    in_fence = False

    for line in lines:
        if line.lstrip().startswith("```"):
            in_fence = not in_fence

        is_heading = (not in_fence) and (line.startswith("## ") or line.startswith("### "))

        if is_heading and len(current) > 0:
            sections.append("\n".join(current))
            current = []

        current.append(line)

    if len(current) > 0:
        sections.append("\n".join(current))

    return sections


def _pack(parts, separator, max_chars):
    pieces = []
    current = ""
    for part in parts:
        if current == "":
            current = part
        elif len(current) + len(separator) + len(part) > max_chars:
            pieces.append(current)
            current = part
        else:
            current = current + separator + part
    if current != "":
        pieces.append(current)
    return pieces


def split_too_long(section, max_chars=MAX_CHARS):
    """Split on blank lines; a paragraph that is still too long (a big code
    block or table) is split on single lines. A single line longer than
    max_chars is kept whole."""
    if len(section) <= max_chars:
        return [section]

    pieces = []
    for block in _pack(section.split("\n\n"), "\n\n", max_chars):
        if len(block) <= max_chars:
            pieces.append(block)
        else:
            pieces.extend(_pack(block.split("\n"), "\n", max_chars))
    return pieces


def merge_small(pieces, min_chars=MIN_CHARS, max_chars=MAX_CHARS):
    """Fold tiny pieces (e.g. a heading with no body) into the previous piece,
    or into the next one when they come first, as long as the result fits."""
    merged = []
    carry = ""
    for piece in pieces:
        if carry:
            piece = carry + "\n\n" + piece
            carry = ""
        if len(piece) < min_chars:
            if merged and len(merged[-1]) + 2 + len(piece) <= max_chars:
                merged[-1] = merged[-1] + "\n\n" + piece
            else:
                carry = piece
            continue
        merged.append(piece)
    if carry:
        if merged and len(merged[-1]) + 2 + len(carry) <= max_chars:
            merged[-1] = merged[-1] + "\n\n" + carry
        else:
            merged.append(carry)
    return merged


def build_chunks(docs_dir="data/docs"):
    all_chunks = []

    for path in sorted(Path(docs_dir).rglob("*.md")):
        rel = path.relative_to(docs_dir).as_posix()
        if should_skip(rel):
            continue

        text = clean_markdown(path.read_text(encoding="utf-8"))

        pieces = []
        for section in split_into_sections(text):
            if section.strip() == "":
                continue
            pieces.extend(split_too_long(section))

        for piece in merge_small(pieces):
            first_line = piece.split("\n")[0]

            if first_line.startswith("#"):
                heading = first_line.replace("#", "").strip()
            else:
                heading = path.stem

            all_chunks.append({
                "text": piece,
                "source": rel,
                "heading": heading,
            })

    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print("made", len(all_chunks), "chunks")
    return all_chunks


if __name__ == "__main__":
    build_chunks()
