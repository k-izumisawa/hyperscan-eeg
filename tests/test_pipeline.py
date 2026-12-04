from __future__ import annotations

from unittest.mock import Mock
import json

import mne
import numpy as np
import pytest

from hyperscan_eeg import pipeline
from hyperscan_eeg.config import ICAConfig, MontageConfig, PathConfig, MarkerConfig


def test_missing_digitizer_file_uses_standard_montage(
    tmp_path, caplog, monkeypatch
) -> None:
    raw = Mock()
    paths = PathConfig(digitizer_dir=tmp_path / "digitizer")
    montage_cfg = MontageConfig(channel_labels=("Cz",))
    standard_montage = Mock()
    make_standard_montage = Mock(return_value=standard_montage)
    monkeypatch.setattr(
        pipeline.mne.channels,
        "make_standard_montage",
        make_standard_montage,
    )

    pipeline._register_digitizer_montage(
        raw,
        subject=99,
        condition="speaking",
        paths=paths,
        montage_cfg=montage_cfg,
        save_montage_figures=False,
    )

    make_standard_montage.assert_called_once_with("standard_1020")
    raw.set_montage.assert_called_once_with(
        standard_montage, match_case=False, on_missing="warn"
    )
    assert "using MNE standard montage 'standard_1020'" in caplog.text


def test_session_paths_and_discovery(tmp_path) -> None:
    paths = PathConfig(
        raw_dir=tmp_path / "raw",
        marker_dir=tmp_path / "markers",
        preprocessed_dir=tmp_path / "preprocessed",
    )
    speaking_dir = paths.raw_dir / "speaking"
    speaking_dir.mkdir(parents=True)
    (speaking_dir / "sub07_session02.bdf").touch()
    (speaking_dir / "sub07_session01.bdf").touch()

    assert paths.raw_sessions(7, "speaking") == (1, 2)
    assert paths.raw_file(7, "speaking", 2).name == "sub07_session02.bdf"
    assert paths.marker_file(7, "speaking", 2).name == "sub07_session02_speaking.csv"
    assert (
        paths.preprocessed_file(7, "speaking", 2).name
        == "sub07_session02_speaking_preprocessed_raw.fif"
    )


def test_average_reference_is_independent_of_iclabel() -> None:
    raw = Mock()

    pipeline._apply_analysis_reference(
        raw,
        apply_average_reference=True,
        ica_cfg=ICAConfig(use_iclabel=False),
    )

    raw.set_eeg_reference.assert_called_once_with(
        "average", projection=False, verbose=False
    )


def test_native_reference_without_iclabel_is_allowed() -> None:
    raw = Mock()

    pipeline._apply_analysis_reference(
        raw,
        apply_average_reference=False,
        ica_cfg=ICAConfig(use_iclabel=False),
    )

    raw.set_eeg_reference.assert_not_called()


def test_iclabel_requires_average_reference() -> None:
    with pytest.raises(ValueError, match="requires apply_average_reference=True"):
        pipeline._apply_analysis_reference(
            Mock(),
            apply_average_reference=False,
            ica_cfg=ICAConfig(use_iclabel=True),
        )


def test_bad_channel_review_precedes_reference_and_ica_and_saves_metadata(tmp_path, monkeypatch) -> None:
    names = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
    rng = np.random.default_rng(3)
    data = rng.normal(0, 1e-6, (len(names), 500))
    data[0] += 1e-3  # Bad channel must not contaminate the average reference.
    raw = mne.io.RawArray(data, mne.create_info(names, 100, "eeg"), verbose=False)
    original = raw.get_data().copy()
    calls = []

    def fake_plot(inst, **kwargs):
        calls.append("review")
        assert kwargs["n_channels"] == len(names)
        assert kwargs["block"] is True
        inst.info["bads"] = ["Fp1"]

    def fake_fit(inst, cfg):
        calls.append("ica")
        assert inst.info["bads"] == ["Fp1"]
        expected = original[1:] - original[1:].mean(axis=0)
        np.testing.assert_allclose(inst.get_data()[1:], expected, atol=1e-15)
        return Mock(exclude=[1])

    monkeypatch.setattr(mne.io.BaseRaw, "plot", fake_plot)
    monkeypatch.setattr(pipeline.io, "load_raw_eeg", lambda path: raw)
    monkeypatch.setattr(pipeline.io, "get_marker_events", lambda *args, **kwargs: np.empty((0, 3), int))
    monkeypatch.setattr(pipeline.preprocessing, "crop_to_task_window", lambda inst, *args: inst.copy())
    monkeypatch.setattr(pipeline.preprocessing, "fit_ica", fake_fit)
    monkeypatch.setattr(pipeline.preprocessing, "apply_ica", lambda inst, ica: inst.copy())
    monkeypatch.setattr(pipeline.preprocessing, "apply_bandpass_notch", lambda inst, cfg: inst.copy())
    monkeypatch.setattr(pipeline.visualization, "plot_ica_overlay", lambda *args, **kwargs: Mock())
    monkeypatch.setattr(pipeline.plt, "close", lambda *args: None)
    paths = PathConfig(raw_dir=tmp_path, digitizer_dir=tmp_path / "missing", preprocessed_dir=tmp_path)
    result = pipeline.run_subject_preprocessing(
        subject=7, condition="speaking", paths=paths, marker_cfg=MarkerConfig(start_marker=1, end_marker=3),
        montage_cfg=MontageConfig(channel_labels=tuple(names)), session=1,
        ica_cfg=ICAConfig(interactive=False, use_iclabel=False), review_bad_channels=True,
    )
    saved = mne.io.read_raw_fif(result, preload=True, verbose=False)
    metadata = json.loads(result.with_name(result.name.replace("_raw.fif", "_qc.json")).read_text())
    assert calls == ["review", "ica"]
    assert saved.ch_names == names and saved.info["bads"] == []
    assert metadata["permanent_bad_channels_interpolated"] == ["Fp1"]
    assert metadata["bad_channel_review_performed"] is True
    assert metadata["ica_excluded_components"] == [1]
