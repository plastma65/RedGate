from redgate.gen_manifest import generate
from redgate.validate import run, score


def test_clean_data_has_no_findings(tmp_path):
    df, truth = generate(rows=500, vuln_rate=0.0, seed=1)
    assert truth.empty
    p = tmp_path / "m.csv"
    df.to_csv(p, index=False)
    assert run(p).empty


def test_rules_catch_all_planted_vulns(tmp_path):
    df, truth = generate(rows=3000, vuln_rate=0.2, seed=7)
    p = tmp_path / "m.csv"
    df.to_csv(p, index=False)
    s = score(run(p), truth)
    assert (s["recall"] == 1.0).all(), s
