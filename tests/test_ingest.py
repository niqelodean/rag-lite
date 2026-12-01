from ingest import select_doc_paths


def test_select_doc_paths_keeps_markdown_incl_fragments_and_drops_the_rest():
    tree = [
        {"path": "features", "type": "tree"},
        {"path": "features/lora.md", "type": "blob"},
        {"path": "getting_started/installation/gpu.cuda.inc.md", "type": "blob"},
        {"path": "getting_started/installation/device.template.md", "type": "blob"},
        {"path": "assets/logo.png", "type": "blob"},
        {"path": "pre_run_check.sh", "type": "blob"},
    ]
    assert select_doc_paths(tree) == [
        "features/lora.md",
        "getting_started/installation/gpu.cuda.inc.md",
    ]
