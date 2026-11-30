"""Setup data registries: formats, lookup, add, initialization."""
from __future__ import annotations

import json

import pytest

from openlifu_verification import paths, setup_data
from openlifu_verification.acceptance import SUPPORTED_FREQUENCIES_KHZ
from openlifu_verification.setup_data import (
    CONSOLES,
    HYDROPHONES,
    TESTERS,
    CONSOLE_SN,
    TXM_FREQUENCY_KHZ_BY_MODEL,
    TXM_SN,
    SetupData,
    describe_lifu_sn,
    txm_frequency_kHz,
)


@pytest.fixture
def setup(tmp_path) -> SetupData:
    s = SetupData(tmp_path / "setup")
    s.initialize()
    return s


@pytest.mark.parametrize("fmt, good, bad", [
    # TXM: W + LM2/LM4 + stage + year + month + 4 digits (Qisda naming rule)
    (TXM_SN, "WLM44Q80012", ["WLM44Q8001", "WLM44Q800123", "wlm44q80012",
                              "WLM34Q80012", "WLM4Q80012", "XWLM44Q80012",
                              "WLM44Q8001A", "WLM4X5Q8001", "WLM44q80012"]),
    (TXM_SN, "WLM24Q80002", ["WLM24Q8000", "WL024Q80002"]),
    (TXM_SN, "WLM25R10001", []),       # PVT, 2027-01
    (TXM_SN, "WLM46QA0123", []),       # MP, month code A
    (CONSOLE_SN, "WL134Q80019", ["WL134Q8001", "XWL134Q80019", "WL154Q80019",
                                 "WL104Q80019", "WLM44Q80012", "wl134q80019"]),
    (CONSOLE_SN, "WL114Q00007", []),
    (CONSOLE_SN, "WL124Q80001", []),
    (CONSOLE_SN, "WL144Q80001", []),
    (CONSOLE_SN, "WL015S30001", []),   # L01 = console in the naming rule
    (HYDROPHONES.id_format, "HYDRO2246", ["HYDRO224", "HYDRO22460", "2246"]),
    (TESTERS.id_format, "Jane Doe 7", [""]),
])
def test_id_formats(fmt, good, bad):
    assert fmt.matches(good)
    assert not any(fmt.matches(b) for b in bad)


def test_consoles_registry_uses_console_format():
    assert CONSOLES.id_format is CONSOLE_SN


@pytest.mark.parametrize("sn, freq", [
    ("WLM24Q80002", 155.0), ("WLM25Q80002", 155.0), ("WLM26T90002", 155.0),
    ("WLM44Q80012", 400.0), ("WLM45R10012", 400.0), ("WLM46QB0012", 400.0),
    ("WLM44Q8001", None), ("WLM34Q80012", None), ("WL134Q80019", None),
])
def test_txm_frequency_from_category(sn, freq):
    """The frequency is the LM2 / LM4 category, not the stage digit
    after it (DVT 4, PVT 5, MP 6)."""
    assert txm_frequency_kHz(sn) == freq


def test_frequency_codes_cover_supported_frequencies():
    assert sorted(TXM_FREQUENCY_KHZ_BY_MODEL.values()) \
        == sorted(SUPPORTED_FREQUENCIES_KHZ)


@pytest.mark.parametrize("sn, text", [
    ("WLM44Q80012", "400 kHz module, DVT, 2026-08"),
    ("WLM25R10001", "155 kHz module, PVT, 2027-01"),
    ("WLM46QB0123", "400 kHz module, MP, 2026 (month code B)"),
    ("WLM47Q80001", "400 kHz module, stage 7, 2026-08"),
    ("WL134Q80019", "Console, DVT, 2026-08"),
    ("HYDRO2246", ""),
])
def test_describe_lifu_sn(sn, text):
    assert describe_lifu_sn(sn) == text


def test_initialize_copies_template_without_overwriting(tmp_path):
    s = SetupData(tmp_path / "setup")
    assert not s.is_initialized()
    s.initialize()
    assert s.is_initialized()
    assert s.lookup(TESTERS, "anyone") == (False, None)
    for key in ("HYDRO2246", "HYDRO2581", "HYDRO2585"):
        assert s.calibration_path(key).is_file()
    for n in (1, 2):
        assert s.transducer_path(n).is_file()

    s.add(TESTERS, "T1", "Jane Doe")
    assert s.initialize() == []
    assert s.lookup(TESTERS, "T1") == (True, {"Name": "Jane Doe"})


def test_initialize_adds_new_template_files_to_existing_folder(setup):
    """A folder made before a template file existed gets it on the
    next initialize, e.g. the transducer pinmaps."""
    setup.transducer_path(2).unlink()
    assert not setup.is_initialized()
    assert [p.as_posix() for p in setup.initialize()] \
        == ["transducers/openlifu_2x.json"]
    assert setup.is_initialized()


def test_active_defaults_then_follows_make_active(tmp_path):
    assert SetupData.active().root == paths.DEFAULT_SETUP_DATA_DIR
    other = SetupData(tmp_path / "lab_setup")
    other.make_active()
    assert SetupData.active().root == other.root.resolve()


def test_cli_initializes_and_activates_folder(tmp_path, capsys):
    folder = tmp_path / "lab_setup"
    assert setup_data.main([str(folder)]) == 0
    assert SetupData(folder).is_initialized()
    assert SetupData.active().root == folder.resolve()
    assert "transducers/openlifu_1x.json" in capsys.readouterr().out

    # Re-running on the active folder copies nothing.
    assert setup_data.main([]) == 0
    assert "added" not in capsys.readouterr().out


def test_template_transducer_loads(setup):
    from openlifu_verification.verificationtank import _TransducerData
    arr = _TransducerData.from_file(str(setup.transducer_path(1)))
    assert arr.numelements() == 64


def test_verification_tank_state_defaults_to_setup_data(tmp_path):
    from openlifu_verification import VerificationTank
    active = SetupData(tmp_path / "lab_setup")
    active.make_active()
    tank = VerificationTank(use_picoscope=False)
    assert tank.setup_data.root == active.root.resolve()
    assert tank.calibration_path == tank.setup_data.hydrophone_state_path

    other = tmp_path / "other"
    tank = VerificationTank(use_picoscope=False, setup_data=other)
    assert tank.calibration_path == other / "hydrophone.json"
    assert VerificationTank(use_picoscope=False,
                            calibration_path=None).calibration_path is None


def test_bundled_template_matches_calibrations():
    s = SetupData(paths.BUNDLED_SETUP_DATA_DIR)
    assert s.is_initialized()
    for key in s.load(HYDROPHONES):
        assert s.calibration_path(key).is_file(), key


def test_add_rejects_bad_format(setup):
    with pytest.raises(ValueError, match="not a valid console ID .WL01/WL11-WL14"):
        setup.add(CONSOLES, "WL134Q1", "abc")
    assert setup.load(CONSOLES) == {}


def test_add_console_and_lookup(setup):
    setup.add(CONSOLES, "WL134Q00007", "4ZGd1kX")
    assert setup.lookup(CONSOLES, "WL134Q00007") == (True, {"HWID": "4ZGd1kX"})
    on_disk = json.loads(setup.registry_path(CONSOLES).read_text())
    assert on_disk == {"WL134Q00007": {"HWID": "4ZGd1kX"}}


def test_malformed_registry_raises(setup):
    setup.registry_path(TESTERS).write_text('{"T1": "Jane"}')
    with pytest.raises(ValueError):
        setup.lookup(TESTERS, "T1")


def test_add_hydrophone_copies_calibration(setup, tmp_path):
    src = next(paths.BUNDLED_CALIBRATIONS_DIR.glob("HNR0500-2246*.txt"))
    copy = tmp_path / src.name
    copy.write_bytes(src.read_bytes())
    setup.add_hydrophone("HYDRO9999", copy)
    assert setup.calibration_path("HYDRO9999") == setup.calibrations_dir / src.name

    other = tmp_path / "other" / src.name
    other.parent.mkdir()
    other.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(FileExistsError):
        setup.add_hydrophone("HYDRO9998", other)
    assert setup.lookup(HYDROPHONES, "HYDRO9998") == (False, None)


def test_add_hydrophone_rejects_non_calibration(setup, tmp_path):
    bogus = tmp_path / "notes.txt"
    bogus.write_text("not a calibration")
    with pytest.raises(ValueError, match="no FREQ_MHz"):
        setup.add_hydrophone("HYDRO9999", bogus)
    assert not (setup.calibrations_dir / "notes.txt").exists()
    assert setup.lookup(HYDROPHONES, "HYDRO9999") == (False, None)


def test_last_setup_round_trip(setup):
    assert setup.load_last_setup() == {}
    ids = {"tester": "T1", "console": "WL134Q00007", "hydrophone": "HYDRO2246"}
    setup.save_last_setup(ids)
    assert setup.load_last_setup() == ids


def test_replace_hydrophone_calibration(setup, tmp_path):
    old = setup.calibration_path("HYDRO2246")
    src = tmp_path / "HNR0500-2246_new_20261101.txt"
    src.write_bytes(old.read_bytes())
    setup.replace_hydrophone_calibration("HYDRO2246", src)
    assert setup.calibration_path("HYDRO2246") == setup.calibrations_dir / src.name
    assert (setup.calibrations_dir / src.name).read_bytes() == src.read_bytes()
    assert old.is_file()  # earlier reports still name it


def test_replace_calibration_requires_registered_hydrophone(setup, tmp_path):
    src = next(paths.BUNDLED_CALIBRATIONS_DIR.glob("HNR0500-2246*.txt"))
    with pytest.raises(KeyError, match="HYDRO9999"):
        setup.replace_hydrophone_calibration("HYDRO9999", src)
    assert setup.lookup(HYDROPHONES, "HYDRO9999") == (False, None)


def test_gui_settings_template_defaults_off(setup):
    assert setup.gui_settings_path.is_file()
    assert setup.load_gui_settings() == setup_data.GuiSettings(add_items=False)


def test_gui_settings_added_to_existing_folder(tmp_path):
    """Folders set up before gui_settings.json existed get it on the
    next initialize()."""
    s = SetupData(tmp_path / "old")
    s.initialize()
    s.gui_settings_path.unlink()
    assert not s.is_initialized()
    assert s.initialize() == [s.gui_settings_path.relative_to(s.root)]


def test_gui_settings_reads_add_items(setup):
    setup.gui_settings_path.write_text('{"add_items": true}')
    assert setup.load_gui_settings().add_items is True


@pytest.mark.parametrize("text", [
    None,                                   # file missing
    "not json",
    "[true]",
    '{"add_items": "yes"}',
    '{"add_items": 1}',
])
def test_gui_settings_bad_or_missing_default_off(setup, text, caplog):
    if text is None:
        setup.gui_settings_path.unlink()
    else:
        setup.gui_settings_path.write_text(text)
    assert setup.load_gui_settings().add_items is False
    assert bool(caplog.records) is (text is not None)


def test_gui_settings_ignores_unknown_keys(setup, caplog):
    setup.gui_settings_path.write_text('{"add_items": true, "theme": "Dark"}')
    assert setup.load_gui_settings().add_items is True
    assert "theme" in caplog.text
