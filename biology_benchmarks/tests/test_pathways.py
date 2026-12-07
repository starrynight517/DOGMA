from pathlib import Path

from dogma_bio_bench.pathways import select_reactome_panel


def test_reactome_panel_is_root_stratified_and_excludes_disease():
    root = Path(__file__).resolve().parents[1] / "resources" / "reactome_v97"
    universe = set()
    for line in (root / "ReactomePathways.gmt").read_text(encoding="utf-8").splitlines():
        universe.update(field.upper() for field in line.split("\t")[2:])
    panel = select_reactome_panel(
        gmt_path=root / "ReactomePathways.gmt",
        relations_path=root / "ReactomePathwaysRelation.txt",
        names_path=root / "ReactomePathways.txt",
        gene_universe=universe,
    )
    assert 40 <= len(panel) <= 60
    assert all(pathway.top_level_name not in {"Disease", "Drug ADME"} for pathway in panel)
    assert all(15 <= len(pathway.genes) <= 80 for pathway in panel)
    assert len({pathway.stable_id for pathway in panel}) == len(panel)
