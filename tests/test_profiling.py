import pytest

from cardReader.profiling import cpu_seconds, peak_memory_mb, run_environment, stage_statistics


def test_stage_statistics_give_mean_median_p95_worst_and_share_of_the_frame():
    samples = {"detect": [float(ms) for ms in range(1, 21)], "frame": [40.0] * 20, "never": []}
    table = stage_statistics(samples)
    assert set(table) == {"detect", "frame"}
    detect = table["detect"]
    assert (detect["mean"], detect["median"], detect["p95"], detect["max"]) == (10.5, 10.5, 19.0, 20.0)
    assert detect["share"] == pytest.approx(10.5 / 40) and table["frame"]["share"] == 1.0
    assert stage_statistics({"detect": [5.0]})["detect"]["share"] is None   # no frame stage to share


def test_the_environment_names_the_revision_machine_and_libraries():
    environment = run_environment()
    assert {"revision", "os", "machine", "python", "torch", "opencv", "numpy"} <= set(environment)
    assert peak_memory_mb() > 0 and cpu_seconds() > 0
