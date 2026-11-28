import numpy as np

from probetune.data import load_service_data
from probetune.synth import STARTS, TRACE_SECONDS, generate, write_all


def test_shapes_and_labelled_outages(data):
    assert set(data) == {"payments-api", "quotes-svc", "ledger-batch"}
    for d in data.values():
        assert len(d.startup_times) == STARTS
        assert len(d.latency) == len(d.unresponsive) == TRACE_SECONDS
    assert [e - s for s, e in data["quotes-svc"].outages] == [45, 45]
    assert [e - s for s, e in data["payments-api"].outages] == [60, 60]
    assert [e - s for s, e in data["ledger-batch"].outages] == [90]


def test_outage_seconds_are_the_unresponsive_ones(data):
    d = data["quotes-svc"]
    mask = np.zeros(TRACE_SECONDS, dtype=bool)
    for s, e in d.outages:
        mask[s:e] = True
    assert (d.unresponsive == mask).all()
    assert np.isinf(d.effective_latency()[mask]).all()


def test_payments_tail_is_exactly_twelve_percent_above_85_seconds(data):
    times = data["payments-api"].startup_times
    assert int((times >= 85).sum()) == 120
    assert abs(np.median(times) - 52) < 4
    assert 0.10 <= (times > 80).mean() <= 0.14


def test_quotes_has_nine_gc_pauses_of_two_to_six_seconds(data):
    lat = data["quotes-svc"].latency
    slow = np.flatnonzero(lat > 0.5)
    runs = np.split(slow, np.flatnonzero(np.diff(slow) > 1) + 1)
    assert len(runs) == 9
    assert all(1 <= len(r) <= 6 for r in runs)
    assert lat.max() < 6.5
    assert (data["payments-api"].latency <= 0.4).all()


def test_same_seed_same_data_different_seed_different_data():
    a, b, c = generate(11), generate(11), generate(12)
    assert (a["quotes-svc"].latency == b["quotes-svc"].latency).all()
    assert (a["payments-api"].startup_times == b["payments-api"].startup_times).all()
    assert not (a["payments-api"].startup_times == c["payments-api"].startup_times).all()


def test_csv_round_trip_is_lossless_and_byte_stable(tmp_path, data):
    write_all(11, tmp_path / "one")
    write_all(11, tmp_path / "two")
    for name, d in data.items():
        for file in ("startup_times.csv", "health_latency.csv", "outages.csv"):
            assert (tmp_path / "one" / name / file).read_bytes() == (
                tmp_path / "two" / name / file
            ).read_bytes()
        loaded = load_service_data(tmp_path / "one" / name)
        assert (loaded.startup_times == d.startup_times).all()
        assert (loaded.latency == d.latency).all()
        assert (loaded.unresponsive == d.unresponsive).all()
        assert loaded.outages == d.outages
