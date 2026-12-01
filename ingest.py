import argparse
from pathlib import Path

VLLM_REPO = "https://api.github.com/repos/vllm-project/vllm"
RAW_REPO = "https://raw.githubusercontent.com/vllm-project/vllm"
# Pin the corpus by default so repeated ingests use the same documentation.
DEFAULT_DOCS_REF = "203b1554d011d6cc8c7ea07c8a413340f149b70a"
TIMEOUT = 30


def select_doc_paths(tree):
    """Pick the Markdown files to download from a git tree listing.

    `tree` is the "tree" list from the GitHub API for the `docs` subtree, so
    paths are already relative to vllm's docs/ folder. Template files are
    skipped because they are mkdocs scaffolding, not documentation. `*.inc.md`
    files are kept: pages like gpu.md only contain include directives, and the
    real installation text lives in those fragments.
    """
    paths = []
    for item in tree:
        if item.get("type") != "blob":
            continue
        path = item["path"]
        if not path.endswith(".md") or path.endswith(".template.md"):
            continue
        paths.append(path)
    return sorted(paths)


def main():
    import requests  # imported here so tests can import this module without it

    parser = argparse.ArgumentParser(description="Download vLLM Markdown docs.")
    parser.add_argument("--ref", default=DEFAULT_DOCS_REF,
                        help="vLLM git ref or commit SHA (default: pinned commit)")
    args = parser.parse_args()
    docs_ref = args.ref

    # One API call for the file list. Asking for the `docs` subtree (instead of
    # the whole repo) keeps the answer far below GitHub's truncation limit.
    tree_url = f"{VLLM_REPO}/git/trees/{docs_ref}:docs?recursive=1"
    response = requests.get(tree_url, timeout=TIMEOUT)
    if response.status_code != 200:
        print("Tree call returned status", response.status_code)
        print(response.text[:500])
        raise SystemExit(1)

    body = response.json()
    if body.get("truncated"):
        print("GitHub truncated the file list; refusing to build a partial corpus.")
        raise SystemExit(1)

    out_dir = Path("data/docs")
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for path in select_doc_paths(body["tree"]):
        raw = requests.get(f"{RAW_REPO}/{docs_ref}/docs/{path}", timeout=TIMEOUT)
        raw.raise_for_status()

        local_path = out_dir / path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(raw.text, encoding="utf-8")

        count += 1
        if count % 20 == 0:
            print("downloaded", count, "files so far...")

    # Record which revision this corpus is, so eval reports can cite it.
    Path("data/docs_ref.txt").write_text(docs_ref + "\n", encoding="utf-8")

    print(f"done. total files: {count}; vLLM ref: {docs_ref}")


if __name__ == "__main__":
    main()
