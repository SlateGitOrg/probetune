from pathlib import Path

import pytest

from probetune.spec import load_deployments
from probetune.synth import generate

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def data():
    return generate(11)


@pytest.fixture(scope="session")
def specs():
    return {s.name: s for s in load_deployments(FIXTURES / "deployments.yaml")}


@pytest.fixture(scope="session")
def fixtures_dir():
    return FIXTURES
