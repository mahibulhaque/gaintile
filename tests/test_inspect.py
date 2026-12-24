from gaintile.inspect_data import cache_gigabytes, inspect


def test_cache_projection_for_4k_rain13k():
    assert cache_gigabytes(10000, 2160, 3840, 8) == 17.85


def test_report_covers_what_stage_0_asks(config):
    report = inspect(config)
    assert report["train"]["pairs"] == 8 and report["test"]["pairs"] == 2
    assert report["crop_cache"]["images"] == 8
    assert report["memory"]["main_process_ram_gb"] > 0
