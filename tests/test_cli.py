import re

import pytest
import yaml

from probetune.cli import main


def squash(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text)


@pytest.fixture(scope="module")
def datadir(tmp_path_factory):
    out = tmp_path_factory.mktemp("traces")
    assert main(["synth", "--seed", "11", "--out", str(out)]) == 0
    return out


@pytest.fixture
def deployments(fixtures_dir):
    return str(fixtures_dir / "deployments.yaml")


def test_synth_writes_one_directory_per_service(datadir):
    assert sorted(p.name for p in datadir.iterdir()) == [
        "ledger-batch",
        "payments-api",
        "quotes-svc",
    ]


def test_analyze_prints_both_tables(capsys, datadir, deployments):
    assert main(["analyze", "--deployments", deployments, "--data", str(datadir)]) == 0
    out = squash(capsys.readouterr().out)
    assert "payments-api 80 s 0.1200 [0.1013, 0.1416]" in out
    assert "MC zero-lat (20000)" in out and "MC recorded-lat (20000)" in out
    assert "quotes-svc period 10 timeout 1 fail 1 81 9" in out
    assert "ledger-batch 290 s 0.0000" in out


def test_recommend_prints_patched_yaml(capsys, datadir, deployments):
    args = ["recommend", "payments-api", "--deployments", deployments, "--data", str(datadir)]
    assert main(args + ["--max-kill-prob", "0.005"]) == 0
    out = capsys.readouterr().out
    doc = yaml.safe_load(out)
    startup = doc["containers"][0]["startupProbe"]
    assert (startup["failureThreshold"] - 1) * startup["periodSeconds"] >= 240
    assert out.startswith("# probetune recommendation for payments-api")


def test_recommend_is_byte_identical_across_runs(capsys, datadir, deployments):
    args = ["recommend", "quotes-svc", "--deployments", deployments, "--data", str(datadir)]
    main(args)
    first = capsys.readouterr().out
    main(args)
    assert capsys.readouterr().out == first


def test_frontier_lists_tradeoff_rows(capsys, datadir, deployments):
    args = ["frontier", "quotes-svc", "--deployments", deployments, "--data", str(datadir)]
    assert main(args) == 0
    out = squash(capsys.readouterr().out)
    assert "Readiness frontier for quotes-svc" in out and "worst detect s" in out


def test_validation_error_prints_the_field_path(capsys, tmp_path, datadir):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "kind: Deployment\nmetadata: {name: broken}\n"
        "spec:\n  template:\n    spec:\n      containers:\n"
        "        - name: app\n          livenessProbe: {successThreshold: 2}\n"
    )
    code = main(["analyze", "--deployments", str(bad), "--data", str(datadir)])
    err = squash(capsys.readouterr().err)
    assert code == 2
    assert "spec.template.spec.containers[0].livenessProbe.successThreshold" in err


def test_unknown_service_and_infeasible_target_exit_with_error(capsys, datadir, deployments):
    base = ["--deployments", deployments, "--data", str(datadir)]
    assert main(["recommend", "nope", *base]) == 2
    assert "no Deployment named 'nope'" in capsys.readouterr().err
    assert main(["recommend", "payments-api", *base, "--max-kill-prob", "0.0001"]) == 2
    assert "recorded starts" in squash(capsys.readouterr().err)
