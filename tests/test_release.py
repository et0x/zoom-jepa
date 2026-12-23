"""Check published counts against the archived per-trial data, without training."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _summary(suite, name):
    return json.loads((ROOT / "results" / suite / name / "summary.json").read_bytes())


def _paper_texts():
    for file in ("PAPER.md", "main.tex", "paper.html"):
        yield (ROOT / "paper" / file).read_text(encoding="utf-8")


def test_cube_veto_denominator():
    runs = [_summary("zoom_cube", f"cube_shorthops_adapt_k8_trueveto_s{s}") for s in (42, 43, 44)]
    decisions = sum(run["telemetry"]["veto_count"] for run in runs)
    eligible = sum(run["telemetry"]["veto_opportunities"] for run in runs)
    assert (decisions, eligible) == (400, 441)
    assert sum(sum(r["episode_successes"]) for r in runs) == 8
    for text in _paper_texts():
        assert f"{decisions}/{eligible}" in text
        assert f"{100 * decisions / eligible:.1f}" in text


def test_appendix_reports_dataset_episode_ids():
    for env, count in (("pusht", 12), ("tworoom", 7)):
        ids = _summary("zoom_jepa", f"zoom_jepa_{env}_v1")["eval_episodes"]
        trials = [
            _summary("zoom_jepa", f"harden_{env}_zoom_v2_unified_s{s}")["results"]["h75"]["episode_successes"]
            for s in (42, 43, 44)
        ]
        failed = [str(i) for i, *values in zip(ids, *trials, strict=True) if not any(values)]
        assert len(failed) == count
        for text in _paper_texts():
            assert ", ".join(failed[:-1]) + " and " + failed[-1] in text


def test_public_assets_match_sources():
    for folder, pattern, mirror in (("paper", "paper.html", ""),
                                    ("paper", "*.pdf", ""),
                                    ("paper/figures", "*.png", "figures"),
                                    ("assets/gifs", "*.gif", "gifs")):
        files = list((ROOT / folder).glob(pattern))
        assert files
        for path in files:
            assert path.read_bytes() == (ROOT / "docs" / mirror / path.name).read_bytes()
