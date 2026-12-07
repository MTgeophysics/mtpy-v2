"""Tests for the Panel MT data loader application (MTDataApp)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


panel = pytest.importorskip("panel")

import panel as pn

from mtpy.core.mt_data import MTData
from mtpy.imaging.bokeh_plots.panel_mt_data_app import (
    _build_station_summary,
    _PLOT_TYPES,
    _STATION_TABLE_COLUMNS,
    DAT_FORMAT_MODEM,
    DAT_FORMAT_OCCAM2D,
    MTDataApp,
    SUPPORTED_TF_SUFFIXES,
)


_EDIT_CLS = "mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab.EditMTResponse"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_app() -> MTDataApp:
    """Return a freshly constructed MTDataApp (auto plot update off so tests
    control exactly when a plot is generated)."""
    app = MTDataApp()
    app._plot_auto_widget.value = False
    return app


# ── Smoke tests ───────────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_app_instantiates():
    """MTDataApp should instantiate without error."""
    app = _make_app()
    assert app is not None
    assert app.mt_data is None
    assert app.mt_data_loaded is False


@pytest.mark.plotting
def test_view_returns_panel_object():
    """app.view should return a Panel viewable."""
    app = _make_app()
    view = app.view
    assert view is not None
    assert hasattr(view, "servable")


@pytest.mark.plotting
def test_servable_returns_panel_object():
    """app.servable() should not raise."""
    app = _make_app()
    result = app.servable()
    assert result is not None


# ── Widget state ──────────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_file_pattern_change_updates_selector():
    """Changing file type filter updates the FileSelector pattern."""
    app = _make_app()
    new_pattern = "*.edi"
    app._file_pattern_widget.value = new_pattern
    assert app._file_selector.file_pattern == new_pattern


@pytest.mark.plotting
def test_all_mt_files_filter_lists_only_advertised_types(tmp_path):
    names = [
        "station.EDI",
        "station.xml",
        "station.avg",
        "station.zmm",
        "station.zss",
        "station.zrr",
        "station.h5",
        "station.dat",
        "station.data",
        "notes.txt",
        "station.edix",
        "no_extension",
    ]
    for name in names:
        (tmp_path / name).touch()
    app = MTDataApp(data_directory=str(tmp_path))

    assert set(app._file_selector._listing["name"]) == set(names[:9])
    app._file_pattern_widget.value = "*.edi"
    assert list(app._file_selector._listing["name"]) == ["station.EDI"]
    app._file_pattern_widget.value = app._file_pattern_widget.options[
        "All MT Files (*.edi *.xml *.avg *.z* *.h5 *.dat *.data)"
    ]
    assert set(app._file_selector._listing["name"]) == set(names[:9])


@pytest.mark.plotting
def test_load_with_no_selection_shows_warning():
    """Clicking Load with no files selected shows a warning status."""
    app = _make_app()
    app._file_selector.value = []
    app._on_load_clicked(None)

    assert "No files selected" in app._status.object
    assert app.mt_data is None
    assert app.mt_data_loaded is False


@pytest.mark.plotting
@pytest.mark.parametrize(
    ("datum_crs", "expected"),
    [
        (None, "_MTData datum CRS not set_"),
        ("EPSG:4326", "✅ MTData datum CRS set to EPSG:4326"),
        ("custom CRS", "✅ MTData datum CRS set to custom CRS"),
    ],
)
def test_load_updates_datum_crs_status(datum_crs, expected):
    app = _make_app()
    data = MTData()
    if datum_crs is not None:
        data.datum_crs = datum_crs
    app._crs_status.object = "stale status"

    with patch.object(app, "_begin_load", return_value=["station.edi"]), patch.object(
        app, "_load_files", return_value=data
    ):
        app._on_load_clicked(None)

    assert app.mt_data_loaded
    assert app._crs_status.object == expected


@pytest.mark.plotting
def test_append_reports_merged_data_datum_crs():
    app = _make_app()
    app._mt_data = MTData(datum_crs="EPSG:4326")
    app._append_toggle.value = True
    new_data = MTData(datum_crs="EPSG:4269")

    with patch.object(app, "_begin_load", return_value=["station.edi"]), patch.object(
        app, "_load_files", return_value=new_data
    ):
        app._on_load_clicked(None)

    assert app.mt_data_loaded
    assert app._crs_status.object == "✅ MTData datum CRS set to EPSG:4326"


@pytest.mark.plotting
def test_set_crs_persists_in_status_after_append():
    app = _make_app()
    app._mt_data = MTData()
    app._crs_widget.value = "4326"
    app._on_set_crs_clicked(None)
    app._append_toggle.value = True

    with patch.object(app, "_begin_load", return_value=["station.edi"]), patch.object(
        app, "_load_files", return_value=MTData()
    ):
        app._on_load_clicked(None)

    assert app.mt_data_loaded
    assert app._crs_status.object == "✅ MTData datum CRS set to EPSG:4326"


@pytest.mark.plotting
def test_failed_load_clears_previous_datum_crs_status():
    app = _make_app()
    app._crs_status.object = "✅ MTData datum CRS set to EPSG:4326"
    app._file_selector.value = ["example.py"]
    app._on_load_clicked(None)

    assert app.mt_data is None
    assert app._crs_status.object == "_MTData datum CRS not set_"


@pytest.mark.plotting
def test_save_button_disabled_before_load():
    """Save button should be disabled before any data is loaded."""
    app = _make_app()
    assert app._save_button.disabled is True


# ── Unsupported file types ─────────────────────────────────────────────────────


@pytest.mark.plotting
def test_unsupported_file_raises_in_load_files():
    """_load_files should raise ValueError for unsupported file types."""
    app = _make_app()
    with pytest.raises(ValueError, match="Unsupported file type"):
        app._load_files(["example.py"])


@pytest.mark.plotting
def test_unsupported_file_sets_error_status():
    """Selecting an unsupported file shows an error in the status display."""
    app = _make_app()
    app._file_selector.value = ["example.py"]
    app._on_load_clicked(None)

    assert "Error" in app._status.object
    assert app.mt_data is None
    assert app.mt_data_loaded is False


# ── TF file loading ───────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_tf_files_loaded_via_add_stations():
    """TF files should be passed to MTData.add_stations."""
    app = _make_app()

    mock_mt_data = MagicMock(spec=MTData)
    mock_mt_data.station_paths = ["/surveys/s/stations/a", "/surveys/s/stations/b"]
    mock_mt_data.add_stations = MagicMock()

    with patch(
        "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
        return_value=mock_mt_data,
    ):
        result = app._load_files(["a.edi", "b.edi"])

    mock_mt_data.add_stations.assert_called_once_with(["a.edi", "b.edi"])
    assert result is mock_mt_data


@pytest.mark.plotting
def test_all_tf_suffixes_accepted():
    """Every supported TF suffix should be accepted without error."""
    app = _make_app()

    for suffix in SUPPORTED_TF_SUFFIXES:
        fake_file = f"station{suffix}"
        mock_mt_data = MagicMock(spec=MTData)
        mock_mt_data.station_paths = []
        mock_mt_data.add_stations = MagicMock()

        with patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ):
            # Should not raise
            app._load_files([fake_file])


# ── MTH5 loading ──────────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_mth5_file_opens_collection():
    """An .h5 file should open an MTCollection and use its mt_data."""
    app = _make_app()

    mock_mt_data = MagicMock()
    mock_collection = MagicMock()
    mock_collection.__enter__ = MagicMock(return_value=mock_collection)
    mock_collection.__exit__ = MagicMock(return_value=False)
    mock_collection.to_mt_data.return_value = mock_mt_data

    with (
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTCollection",
            return_value=mock_collection,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.Path.is_file", return_value=True
        ),
    ):
        app._load_files(["my_survey.h5"])

    mock_collection.open_collection.assert_called_once()
    mock_collection.to_mt_data.assert_called_once()


@pytest.mark.plotting
def test_previous_collection_closed_on_new_load():
    """Loading new files should not error even if a previous collection object exists."""
    app = _make_app()
    # With the `with`-statement pattern the app no longer keeps a live collection
    # reference between calls; this test simply verifies _load_files succeeds
    # for a plain TF file without raising.
    mock_mt_data = MagicMock()

    with patch(
        "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
        return_value=mock_mt_data,
    ):
        app._load_files(["a.edi"])

    mock_mt_data.add_stations.assert_called_once_with(["a.edi"])


# ── Mixed MTH5 + TF loading ───────────────────────────────────────────────────


@pytest.mark.plotting
def test_mixed_mth5_and_tf_files():
    """Selecting both .h5 and TF files should open MTH5 then add TF stations."""
    app = _make_app()

    mock_mt_data = MagicMock()
    mock_mt_data.__iadd__ = MagicMock(return_value=mock_mt_data)
    mock_collection = MagicMock()
    mock_collection.__enter__ = MagicMock(return_value=mock_collection)
    mock_collection.__exit__ = MagicMock(return_value=False)
    mock_collection.to_mt_data.return_value = mock_mt_data

    with (
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTCollection",
            return_value=mock_collection,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.Path.is_file", return_value=True
        ),
    ):
        app._load_files(["archive.h5", "extra.edi"])

    mock_collection.open_collection.assert_called_once()
    mock_mt_data.add_stations.assert_called_once_with(["extra.edi"])


@pytest.mark.plotting
def test_multiple_mth5_files_warns_and_uses_first():
    """Selecting multiple .h5 files shows a warning and only uses the first."""
    app = _make_app()

    mock_mt_data = MagicMock()
    mock_collection = MagicMock()
    mock_collection.__enter__ = MagicMock(return_value=mock_collection)
    mock_collection.__exit__ = MagicMock(return_value=False)
    mock_collection.to_mt_data.return_value = mock_mt_data

    with (
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTCollection",
            return_value=mock_collection,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.Path.is_file", return_value=True
        ),
    ):
        app._load_files(["first.h5", "second.h5"])

    # Both files should be opened (no longer limited to first only)
    assert mock_collection.open_collection.call_count == 2


# ── .dat / .data format loading ───────────────────────────────────────────────


@pytest.mark.plotting
def test_modem_dat_file_calls_from_modem():
    """A .dat file with format=ModEM should call MTData.from_modem."""
    app = _make_app()
    app._dat_format_widget.value = DAT_FORMAT_MODEM

    mock_mt_data = MagicMock()
    with (
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.Path.is_file", return_value=True
        ),
    ):
        app._load_files(["survey.dat"])

    mock_mt_data.from_modem.assert_called_once()
    call_args = mock_mt_data.from_modem.call_args[0]
    assert str(call_args[0]).endswith("survey.dat")


@pytest.mark.plotting
def test_occam2d_dat_file_calls_from_occam2d():
    """A .dat file with format=Occam2D should call MTData.from_occam2d."""
    app = _make_app()
    app._dat_format_widget.value = DAT_FORMAT_OCCAM2D

    mock_mt_data = MagicMock()
    with (
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.Path.is_file", return_value=True
        ),
    ):
        app._load_files(["profile.data"])

    mock_mt_data.from_occam2d.assert_called_once()
    call_args = mock_mt_data.from_occam2d.call_args[0]
    assert str(call_args[0]).endswith("profile.data")


@pytest.mark.plotting
def test_dat_format_widget_hidden_by_default():
    """The .dat format widget should be hidden until .dat files are selected."""
    app = _make_app()
    assert app._dat_format_widget.visible is False


@pytest.mark.plotting
def test_dat_format_widget_shown_on_dat_selection():
    """The .dat format widget should become visible when a .dat file is selected."""
    app = _make_app()
    app._file_selector.value = ["some_dir/data.dat"]
    assert app._dat_format_widget.visible is True


@pytest.mark.plotting
def test_dat_format_widget_hidden_when_only_edi_selected():
    """The .dat format widget should be hidden when only TF files are selected."""
    app = _make_app()
    app._file_selector.value = ["some_dir/data.dat"]
    app._file_selector.value = ["station1.edi"]
    assert app._dat_format_widget.visible is False


# ── Append mode and reset ─────────────────────────────────────────────────────


@pytest.mark.plotting
def test_append_toggle_off_by_default():
    """Append checkbox should be unchecked by default."""
    app = _make_app()
    assert app._append_toggle.value is False


@pytest.mark.plotting
def test_reset_button_disabled_before_load():
    """Reset button should be disabled until data is loaded."""
    app = _make_app()
    assert app._reset_button.disabled is True


@pytest.mark.plotting
def test_reset_clears_data_and_table():
    """Clicking Reset should clear mt_data and reset UI state."""
    app = _make_app()
    app._mt_data = MagicMock()
    app.mt_data_loaded = True
    app._save_button.disabled = False
    app._reset_button.disabled = False
    app._append_toggle.value = True

    app._on_reset_clicked(None)

    assert app._mt_data is None
    assert app.mt_data_loaded is False
    assert app._save_button.disabled is True
    assert app._reset_button.disabled is True
    assert app._append_toggle.value is False
    assert app._station_table.value.empty


@pytest.mark.plotting
def test_append_mode_merges_into_existing_data():
    """When append is checked and data exists, new data should be merged via +=."""
    app = _make_app()

    existing = MagicMock()
    app._mt_data = existing
    app._append_toggle.value = True

    new_data = MagicMock()
    new_data.station_paths = ["/surveys/s/stations/b"]

    with patch.object(app, "_load_files", return_value=new_data):
        app._file_selector.value = ["station.edi"]
        app._on_load_clicked(None)

    existing.__iadd__.assert_called_once_with(new_data)


@pytest.mark.plotting
def test_replace_mode_overwrites_existing_data():
    """When append is unchecked, new data should replace existing data."""
    app = _make_app()

    app._mt_data = MagicMock()
    app._append_toggle.value = False

    new_data = MagicMock()
    new_data.station_paths = ["/surveys/s/stations/b"]

    with patch.object(app, "_load_files", return_value=new_data):
        app._file_selector.value = ["station.edi"]
        app._on_load_clicked(None)

    assert app._mt_data is new_data


# ── Table editing and update ──────────────────────────────────────────────────


@pytest.mark.plotting
def test_edit_toggle_off_by_default():
    """Table editing should be disabled by default."""
    app = _make_app()
    assert app._edit_table_toggle.value is False
    # All editors should be None (read-only)
    assert all(v is None for v in app._station_table.editors.values())


@pytest.mark.plotting
def test_edit_toggle_enables_editors():
    """Turning on edit toggle should set numeric/text editors on editable columns."""
    app = _make_app()
    app._edit_table_toggle.value = True
    editable_cols = {"latitude", "longitude", "elevation", "survey"}
    for col in editable_cols:
        assert app._station_table.editors.get(col) is not None


@pytest.mark.plotting
def test_edit_toggle_off_disables_editors():
    """Turning off edit toggle should restore None editors."""
    app = _make_app()
    app._edit_table_toggle.value = True
    app._edit_table_toggle.value = False
    assert all(v is None for v in app._station_table.editors.values())


@pytest.mark.plotting
def test_update_button_disabled_before_load():
    """Update button should be disabled until editing is enabled and data is loaded."""
    app = _make_app()
    assert app._update_table_button.disabled is True


@pytest.mark.plotting
def test_update_writes_lat_lon_elev_to_mt_data():
    """_on_update_table_clicked should write edited lat/lon/elevation back to MTData."""
    import pandas as pd

    app = _make_app()

    mock_mt_obj = MagicMock()
    mock_mt_data = MagicMock()
    mock_mt_data.get_station.return_value = mock_mt_obj

    app._mt_data = mock_mt_data
    app._station_table.value = pd.DataFrame(
        [
            {
                "survey": "s1",
                "station": "MT01",
                "latitude": 35.123456,
                "longitude": -110.654321,
                "elevation": 1200.5,
                "n_periods": 10,
                "has_impedandance": True,
                "has_tipper": False,
            }
        ]
    )

    app._on_update_table_clicked(None)

    assert mock_mt_obj.latitude == pytest.approx(35.123456)
    assert mock_mt_obj.longitude == pytest.approx(-110.654321)
    assert mock_mt_obj.elevation == pytest.approx(1200.5)


@pytest.mark.plotting
def test_update_uses_pre_edit_snapshot_for_rename():
    """When station/survey names change, the original path from the snapshot is used."""
    import pandas as pd

    app = _make_app()

    row = {
        "survey": "s1",
        "station": "MT01",
        "latitude": 35.0,
        "longitude": -110.0,
        "elevation": 1000.0,
        "n_periods": 5,
        "has_impedandance": True,
        "has_tipper": False,
    }
    original_df = pd.DataFrame([row])

    # Simulate having edited survey and station names
    edited_row = dict(row, survey="s1_renamed", station="MT01_new")
    edited_df = pd.DataFrame([edited_row])

    mock_mt_obj = MagicMock()
    mock_mt_data = MagicMock()
    mock_mt_data.get_station.return_value = mock_mt_obj
    mock_mt_data.SURVEYS_NODE = "surveys"
    mock_mt_data.STATIONS_NODE = "stations"

    app._mt_data = mock_mt_data
    app._pre_edit_station_df = original_df
    app._station_table.value = edited_df

    from mtpy.core.mt_data import MTData

    app._on_update_table_clicked(None)

    # get_station must be called with the *original* path
    orig_path = f"/{MTData.SURVEYS_NODE}/s1/{MTData.STATIONS_NODE}/MT01"
    mock_mt_data.get_station.assert_called_once_with(orig_path, as_mt=True)
    # Old entry should be removed
    mock_mt_data.remove_station.assert_called_once_with(orig_path)
    # MT object should receive the new names
    assert mock_mt_obj.station == "MT01_new"
    assert mock_mt_obj.survey == "s1_renamed"


@pytest.mark.plotting
def test_reset_disables_update_button():
    """Reset should disable the update button."""
    app = _make_app()
    app._update_table_button.disabled = False
    app._on_reset_clicked(None)
    assert app._update_table_button.disabled is True


@pytest.mark.plotting
def test_build_station_summary_none_returns_empty():
    """_build_station_summary(None) should return an empty DataFrame."""
    df = _build_station_summary(None)
    assert isinstance(df, pd.DataFrame)
    assert df.empty
    assert list(df.columns) == _STATION_TABLE_COLUMNS


@pytest.mark.plotting
def test_build_station_summary_empty_mt_data():
    """_build_station_summary on an empty MTData returns an empty DataFrame."""
    mt_data = MTData()
    df = _build_station_summary(mt_data)
    assert isinstance(df, pd.DataFrame)
    assert df.empty


@pytest.mark.plotting
def test_station_table_populated_after_load():
    """Station table should be updated after a successful load."""
    app = _make_app()

    mock_mt_data = MagicMock(spec=MTData)
    mock_mt_data.station_paths = ["/surveys/survey1/stations/sta1"]
    mock_mt_data.add_stations = MagicMock()
    mock_mt_data.station_locations = pd.DataFrame(
        [
            {
                "survey": "survey1",
                "station": "sta1",
                "latitude": 45.0,
                "longitude": -110.0,
                "elevation": 1500.0,
            }
        ]
    )

    with (
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTData",
            return_value=mock_mt_data,
        ),
        patch(
            "mtpy.imaging.bokeh_plots.panel_mt_data_app._build_station_summary",
            return_value=pd.DataFrame(
                [
                    {
                        "survey": "survey1",
                        "station": "sta1",
                        "latitude": 45.0,
                        "longitude": -110.0,
                        "elevation": 1500.0,
                        "n_periods": 10,
                    }
                ],
                columns=_STATION_TABLE_COLUMNS,
            ),
        ),
    ):
        app._file_selector.value = ["a.edi"]
        app._on_load_clicked(None)

    assert app._station_table.value is not None
    assert not app._station_table.value.empty


# ── Save to MTH5 ─────────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_save_no_data_shows_warning():
    """Clicking save with no data loaded should show a warning."""
    app = _make_app()
    app._on_save_clicked(None)
    assert "No data to save" in app._status.object


@pytest.mark.plotting
def test_save_writes_mt_data_to_mth5(tmp_path):
    """Save button should open a new MTCollection and call from_mt_data."""
    app = _make_app()

    mock_mt_data = MagicMock(spec=MTData)
    mock_mt_data.station_paths = ["/surveys/s/stations/a"]
    app._mt_data = mock_mt_data
    app._save_button.disabled = False

    output_file = tmp_path / "output.h5"
    app._save_folder_selector.directory = str(tmp_path)
    app._save_filename_widget.value = output_file.name

    mock_collection = MagicMock()

    with patch(
        "mtpy.imaging.bokeh_plots.panel_mt_data_app.MTCollection",
        return_value=mock_collection,
    ):
        app._on_save_clicked(None)

    mock_collection.open_collection.assert_called_once_with(
        filename=output_file, mode="w"
    )
    mock_collection.from_mt_data.assert_called_once_with(mock_mt_data)
    mock_collection.close_collection.assert_called_once()
    assert "Saved" in app._status.object


@pytest.mark.plotting
def test_save_path_follows_data_file_selector_directory(tmp_path):
    """Browsing to a folder in the data file selector retargets the save path."""
    app = _make_app()
    app._save_filename_widget.value = "keep_name.h5"

    other = tmp_path / "sub"
    other.mkdir()
    app._file_selector.directory = str(other)
    assert app._save_filename_widget.value == "keep_name.h5"
    assert Path(app._save_folder_selector.directory) == other


@pytest.mark.plotting
def test_save_browser_folder_and_filename(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (output / "existing.h5").touch()
    app = MTDataApp(data_directory=str(source))
    app._save_filename_widget.value = "new.h5"

    app._save_folder_selector.directory = str(tmp_path)
    assert "output" in app._save_folder_selector._subdirs.options
    app._save_folder_selector._subdirs.value = "output"
    assert Path(app._save_folder_selector.directory) == output
    assert app._save_filename_widget.value == "new.h5"
    assert app._save_folder_selector._table not in app.sidebar.select()
    app._file_selector.directory = str(tmp_path)
    assert Path(app._save_folder_selector.directory) == output

    app._mt_data = MagicMock(spec=MTData)
    app._mt_data.station_paths = ["station"]
    with patch.object(app, "_save_to_mth5") as save:
        app._on_save_clicked(None)
    save.assert_called_once_with(output / "new.h5")

    app._save_format_widget.value = "ModEM (*.dat)"
    assert app._save_filename_widget.value == "new.dat"
    with patch.object(app, "_save_to_modem") as save:
        app._on_save_clicked(None)
    save.assert_called_once_with(output / "new.dat")

    app._save_filename_widget.value = "another"
    with patch.object(app, "_save_to_modem") as save:
        app._on_save_clicked(None)
    save.assert_called_once_with(output / "another.dat")
    assert str(output / "another.dat") in app._status.object


@pytest.mark.plotting
def test_save_rejects_remote_or_empty_destination(tmp_path):
    app = MTDataApp(data_directory=str(tmp_path))
    app._mt_data = MagicMock(spec=MTData)
    app._save_folder_selector.directory = "memory://bucket"
    assert "remote" in app._status.object

    with patch.object(app, "_save_to_mth5") as save:
        app._on_save_clicked(None)
        assert "local save folder" in app._status.object
        app._save_folder_selector.directory = str(tmp_path / "missing")
        app._on_save_clicked(None)
        assert "local save folder" in app._status.object
        app._save_folder_selector.directory = str(tmp_path)
        for path in ("", "s3://bucket/output.h5", "../output.h5", r"..\output.h5"):
            app._save_filename_widget.value = path
            app._on_save_clicked(None)
            assert "filename without a path" in app._status.object
    save.assert_not_called()


# ── Integration test with real EDI file ──────────────────────────────────────


@pytest.mark.plotting
def test_load_real_edi_file():
    """Load a real EDI file and verify MTData is populated."""
    mt_metadata = pytest.importorskip("mt_metadata")
    from mt_metadata import TF_EDI_CGG

    app = _make_app()
    app._file_selector.value = [str(TF_EDI_CGG)]
    app._on_load_clicked(None)

    assert app.mt_data_loaded is True
    assert app.mt_data is not None
    assert len(app.mt_data.station_paths) >= 1
    assert "✅" in app._status.object
    assert app._save_button.disabled is False


# ── Plot Tab ──────────────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_view_has_tabs():
    """view() should return a Column containing a pn.Tabs with expected tabs."""
    app = _make_app()
    v = app.view
    assert isinstance(v, pn.Column)
    tabs = [obj for obj in v.objects if isinstance(obj, pn.Tabs)]
    assert len(tabs) == 1
    tab_names = tabs[0]._names
    assert "📂 Data" in tab_names
    assert "📊 Plots" in tab_names
    assert "✏️ TF Editor" in tab_names
    assert "🧪 Modeling" in tab_names


@pytest.mark.plotting
def test_mt_data_loaded_populates_tf_editor_and_plots_data():
    """When MTData loads, TF editor receives station options and can plot data."""
    app = _make_app()

    mock_mt_obj = MagicMock()
    mock_mt_obj.station = "MT01"

    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(
        side_effect=lambda: iter(["/surveys/s/stations/MT01"])
    )
    mock_mt.get_station.return_value = mock_mt_obj

    app._mt_data = mock_mt
    app.mt_data_loaded = True

    assert app._tf_editor_app._station_widget.options == ["/surveys/s/stations/MT01"]
    assert app._tf_editor_app._load_button.disabled is False

    mock_plot_obj = MagicMock()
    mock_plot_obj.panel.return_value = pn.pane.Markdown("mock response editor")

    with patch(
        "mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab.EditMTResponse",
        return_value=mock_plot_obj,
    ) as mock_edit_cls:
        app._tf_editor_app._on_load_clicked(None)

    mock_edit_cls.assert_called_once_with(
        z_object=mock_mt_obj.Z,
        t_object=mock_mt_obj.Tipper,
        responses=[],
        station=mock_mt_obj.station,
        save_edits_callback=mock_edit_cls.call_args.kwargs["save_edits_callback"],
        plot_model_error=False,
        show_plot=False,
    )
    assert app._tf_editor_app._display.objects == [mock_plot_obj.panel.return_value]


@pytest.mark.plotting
def test_tf_editor_multi_response_selector_and_loading():
    """Selector lists same-name stations from any survey; selected ones load."""
    app = _make_app()

    objs = {
        "/surveys/a/stations/MT01": MagicMock(station="MT01"),
        "/surveys/b/stations/MT01": MagicMock(station="MT01"),
        "/surveys/c/stations/MT01": MagicMock(station="MT01"),
        "/surveys/a/stations/MT02": MagicMock(station="MT02"),
    }
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(side_effect=lambda: iter(list(objs)))
    mock_mt.get_station.side_effect = lambda path, as_mt=True: objs[path]

    app._mt_data = mock_mt
    app.mt_data_loaded = True

    tf_tab = app._tf_editor_app
    # Primary can be any survey, not only "data"
    tf_tab._station_widget.value = "/surveys/b/stations/MT01"
    widget = tf_tab._plot_response_widget
    assert widget.visible is True
    assert widget.options == {
        "a/MT01": "/surveys/a/stations/MT01",
        "c/MT01": "/surveys/c/stations/MT01",
    }

    widget.value = ["/surveys/a/stations/MT01", "/surveys/c/stations/MT01"]
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel.return_value = pn.pane.Markdown("mock response editor")

    with patch(
        "mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab.EditMTResponse",
        return_value=mock_plot_obj,
    ) as mock_edit_cls:
        tf_tab._on_load_clicked(None)

    primary = objs["/surveys/b/stations/MT01"]
    a_obj = objs["/surveys/a/stations/MT01"]
    c_obj = objs["/surveys/c/stations/MT01"]
    mock_edit_cls.assert_called_once_with(
        z_object=primary.Z,
        t_object=primary.Tipper,
        responses=[
            ("a/MT01", a_obj.Z, a_obj.Tipper),
            ("c/MT01", c_obj.Z, c_obj.Tipper),
        ],
        station="MT01",
        save_edits_callback=mock_edit_cls.call_args.kwargs["save_edits_callback"],
        plot_model_error=False,
        show_plot=False,
    )

    # Station with no same-name sibling hides the selector
    tf_tab._station_widget.value = "/surveys/a/stations/MT02"
    assert widget.visible is False
    assert tf_tab._plot_response_all_widget.visible is False
    assert widget.value == []

    # 'Plot Response' selects everything and persists across stations
    tf_tab._station_widget.value = "/surveys/a/stations/MT01"
    all_box = tf_tab._plot_response_all_widget
    assert all_box.visible is True
    assert widget.value == []
    all_box.value = True
    assert widget.value == [
        "/surveys/b/stations/MT01",
        "/surveys/c/stations/MT01",
    ]
    tf_tab._station_widget.value = "/surveys/c/stations/MT01"
    assert widget.value == [
        "/surveys/a/stations/MT01",
        "/surveys/b/stations/MT01",
    ]
    all_box.value = False
    assert widget.value == []

    # Clearing data hides it too
    tf_tab.set_mt_data(None)
    assert widget.visible is False


@pytest.mark.plotting
def test_edit_mt_response_plots_multiple_responses():
    """EditMTResponse draws one response line per response (res/phase/tipper)."""
    import numpy as np

    from mtpy.imaging.bokeh_plots.edit_mt_response import EditMTResponse

    class _Z:
        period = np.array([0.1, 1.0, 10.0])

    class _T:
        frequency = np.array([10.0, 1.0, 0.1])
        tipper = np.ones((3, 1, 2), dtype=complex)

    plot = EditMTResponse.__new__(EditMTResponse)
    plot.Z_response = None
    plot.Tipper_response = None
    plot._get_values = lambda z, attr, comp: np.array([1.0, 2.0, 3.0])
    plot._valid_for_log = lambda x, y: np.isfinite(x) & (x > 0) & (y > 0)

    s1 = plot._response_component_source("xy", kind="res", z_response=_Z())
    s2 = plot._response_component_source("xy", kind="phase", z_response=_Z())
    t1 = plot._response_tipper_component_source(0, "real", t_response=_T())
    assert list(s1.data["period"]) == [0.1, 1.0, 10.0]
    assert list(s2.data["value"]) == [1.0, 2.0, 3.0]
    assert len(t1.data["period"]) == 3
    assert plot._response_component_source("xy") is None

    single = EditMTResponse(z_object=None, t_object=None, show_plot=False)
    assert single.responses == []
    z, t = _Z(), _T()
    single = EditMTResponse(
        z_object=None, t_object=None, z_response=z, t_response=t, show_plot=False
    )
    assert single.responses == [("response", z, t)]
    multi = EditMTResponse(
        z_object=None,
        t_object=None,
        responses=[("a", z, t), ("b", z, None)],
        show_plot=False,
    )
    assert [r[0] for r in multi.responses] == ["a", "b"]


@pytest.mark.plotting
def test_tf_editor_save_edits_replaces_station_and_refreshes_table():
    """Save Edits writes edited Z/Tipper back via add_station(overwrite=True)."""
    app = _make_app()

    mt_obj = MagicMock(station="MT01")
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(
        side_effect=lambda: iter(["/surveys/a/stations/MT01"])
    )
    mock_mt.get_station.return_value = mt_obj
    app._mt_data = mock_mt
    app.mt_data_loaded = True

    saved = []
    app._tf_editor_app.on_station_saved = saved.append
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel.return_value = pn.pane.Markdown("mock")
    with patch(
        "mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab.EditMTResponse",
        return_value=mock_plot_obj,
    ) as mock_edit_cls:
        app._tf_editor_app._on_load_clicked(None)

    callback = mock_edit_cls.call_args.kwargs["save_edits_callback"]
    new_z, new_t = MagicMock(), MagicMock()
    callback(new_z, new_t)

    assert mt_obj.Z is new_z
    assert mt_obj.Tipper is new_t
    mock_mt.add_station.assert_called_once_with(mt_obj, overwrite=True)
    assert saved == ["/surveys/a/stations/MT01"]
    assert "Saved edits" in app._tf_editor_app._status.object


@pytest.mark.plotting
def test_tf_editor_save_edits_updates_real_mtdata():
    """End-to-end: edited data (even with new periods) replaces the station."""
    import numpy as np

    from mtpy.core.mt import MT
    from mtpy.imaging.bokeh_plots.edit_mt_response import EditMTResponse

    frequency = np.logspace(2, -2, 9)
    mt = MT(station="MT01", survey="a", frequency=frequency)
    z = np.zeros((9, 2, 2), dtype=complex)
    z[:, 0, 1] = np.linspace(1, 9, 9) * (1 + 1j)
    z[:, 1, 0] = -z[:, 0, 1]
    mt.impedance = z
    mt.impedance_error = np.full((9, 2, 2), 0.1)
    mt_data = MTData()
    path = mt_data.add_station(mt)

    from mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab import (
        MTResponseEditorTab,
    )

    tab = MTResponseEditorTab()
    tab.set_mt_data(mt_data)
    station_mt = mt_data.get_station(path, as_mt=True)
    editor = EditMTResponse(
        z_object=station_mt.Z,
        t_object=station_mt.Tipper,
        station="MT01",
        save_edits_callback=lambda z, t: tab._save_edits(path, station_mt, z, t),
        show_plot=False,
    )
    editor.flip_phase(zxy=True)
    editor.masked_tf_indices = {"xy": {4}}
    editor.interpolate(np.logspace(-2, 2, 5), extrapolate=True)
    editor.save_edits()

    saved = mt_data.get_station(path, as_mt=True)
    assert saved.Z.z.shape[0] == 5
    assert saved.Z.z[0, 0, 1].real < 0
    assert editor._data_manipulated is False
    assert editor.masked_tf_indices == {}


def _editor_tab_with_stations(paths):
    from mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab import (
        MTResponseEditorTab,
    )

    objs = {p: MagicMock(station=p.split("/")[-1]) for p in paths}
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(side_effect=lambda: iter(list(objs)))
    mock_mt.get_station.side_effect = lambda path, as_mt=True: objs[path]
    tab = MTResponseEditorTab()
    with patch(_EDIT_CLS):
        tab.set_mt_data(mock_mt)
    tab._reset_plot()
    return tab, objs


def test_tf_editor_error_type_is_global_and_passed_to_plot():
    tab, _ = _editor_tab_with_stations(["/surveys/a/stations/MT01"])
    assert tab._error_type_widget.value == "data"
    for value, expected in (("model", True), ("data", False)):
        tab._error_type_widget.value = value
        tab._reset_plot()
        with patch(_EDIT_CLS) as edit_cls:
            edit_cls.return_value.panel.return_value = pn.pane.Markdown("x")
            tab._on_load_clicked(None)
        assert edit_cls.call_args.kwargs["plot_model_error"] is expected


def test_tf_editor_reuses_plot_object_across_stations():
    tab, _ = _editor_tab_with_stations(
        ["/surveys/a/stations/MT01", "/surveys/a/stations/MT02"]
    )
    with patch(_EDIT_CLS) as edit_cls:
        edit_cls.return_value.panel.return_value = pn.pane.Markdown("x")
        tab._station_widget.value = "/surveys/a/stations/MT02"
        tab._station_widget.value = "/surveys/a/stations/MT01"
        tab._on_load_clicked(None)
    edit_cls.assert_called_once()
    plot_obj = edit_cls.return_value
    plot_obj.panel.assert_called_once()
    assert plot_obj.set_data.call_count == 2
    assert plot_obj.set_data.call_args.kwargs["station"] == "MT01"
    assert tab._display.objects == [plot_obj.panel.return_value]


def test_tf_editor_set_data_failure_rebuilds_plot_object():
    tab, _ = _editor_tab_with_stations(
        ["/surveys/a/stations/MT01", "/surveys/a/stations/MT02"]
    )
    with patch(_EDIT_CLS) as edit_cls:
        edit_cls.return_value.panel.return_value = pn.pane.Markdown("x")
        tab._station_widget.value = "/surveys/a/stations/MT02"
        edit_cls.return_value.set_data.side_effect = [RuntimeError("boom"), None]
        tab._station_widget.value = "/surveys/a/stations/MT01"
    assert edit_cls.call_count == 2
    assert "Loaded" in tab._status.object


def test_tf_editor_set_mt_data_drops_plot_object():
    tab, _ = _editor_tab_with_stations(["/surveys/a/stations/MT01"])
    with patch(_EDIT_CLS) as edit_cls:
        edit_cls.return_value.panel.return_value = pn.pane.Markdown("x")
        tab._on_load_clicked(None)
    assert tab._plot_obj is not None
    tab.set_mt_data(None)
    assert tab._plot_obj is None
    assert tab._display.objects == []


def test_tf_editor_station_selection_autoplots():
    tab, _ = _editor_tab_with_stations(
        ["/surveys/a/stations/MT01", "/surveys/a/stations/MT02"]
    )
    with patch(_EDIT_CLS) as edit_cls:
        edit_cls.return_value.panel.return_value = pn.pane.Markdown("x")
        tab._station_widget.value = "/surveys/a/stations/MT02"
    edit_cls.assert_called_once()
    assert edit_cls.call_args.kwargs["station"] == "MT02"
    assert len(tab._display.objects) == 1


def test_tf_editor_station_selection_without_data_does_not_plot():
    from mtpy.imaging.bokeh_plots.panel_mt_response_editor_tab import (
        MTResponseEditorTab,
    )

    tab = MTResponseEditorTab()
    with patch(_EDIT_CLS) as edit_cls:
        tab._station_widget.options = ["/surveys/a/stations/MT01"]
        tab._station_widget.value = "/surveys/a/stations/MT01"
    edit_cls.assert_not_called()


def test_tf_editor_load_clears_rms_pane_without_responses():
    path_a = "/surveys/a/stations/MT01"
    tab, objs = _editor_tab_with_stations([path_a])
    objs[path_a].station = "MT01"
    tab._station_widget.value = path_a
    with patch(_EDIT_CLS) as edit_cls:
        edit_cls.return_value.panel.return_value = pn.pane.Markdown("x")
        edit_cls.return_value.rms_summary.return_value = []
        tab._on_load_clicked(None)
    assert tab._rms_pane.object == ""


@pytest.mark.plotting
def test_generate_button_disabled_initially():
    """Generate Plot button should be disabled before any data is loaded."""
    app = _make_app()
    assert app._plot_generate_button.disabled is True


@pytest.mark.plotting
def test_generate_plot_no_data_shows_warning():
    """Clicking Generate Plot with no data loaded should show a warning status."""
    app = _make_app()
    app._plot_generate_button.disabled = False  # bypass the guard
    app._on_generate_plot_clicked(None)
    assert "No data" in app._plot_status.object or "⚠️" in app._plot_status.object


@pytest.mark.plotting
def test_station_picker_hidden_for_non_station_plots():
    """Station picker should not be visible for plot types that need no station."""
    app = _make_app()
    non_station_labels = [
        label for label, (_, needs) in _PLOT_TYPES.items() if not needs
    ]
    assert non_station_labels, "Expected at least one non-station plot type"
    # Simulate selecting each non-station plot type
    for label in non_station_labels:
        app._plot_type_widget.value = label
    # After the last one station widget should be hidden
    assert app._plot_station_widget.visible is False


@pytest.mark.plotting
def test_station_picker_visible_for_single_station_plots():
    """Station picker should be visible when a single-station plot type is chosen."""
    app = _make_app()
    station_labels = [label for label, (_, needs) in _PLOT_TYPES.items() if needs]
    assert station_labels, "Expected at least one station-picker plot type"
    app._plot_type_widget.value = station_labels[0]
    assert app._plot_station_widget.visible is True


@pytest.mark.plotting
def test_mt_data_loaded_enables_generate_button():
    """Setting mt_data_loaded=True should enable the Generate Plot button."""
    app = _make_app()
    assert app._plot_generate_button.disabled is True

    # Simulate a successful load
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(
        return_value=iter(["/surveys/s/stations/MT01"])
    )
    app._mt_data = mock_mt
    app.mt_data_loaded = True  # triggers _on_mt_data_loaded_changed

    assert app._plot_generate_button.disabled is False


@pytest.mark.plotting
def test_mt_data_loaded_false_disables_generate_button():
    """Setting mt_data_loaded=False should re-disable the Generate Plot button."""
    app = _make_app()
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter([]))
    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app.mt_data_loaded = False

    assert app._plot_generate_button.disabled is True


@pytest.mark.plotting
def test_station_picker_populated_after_load():
    """Station picker options should reflect loaded station paths."""
    app = _make_app()
    paths = ["/surveys/survey1/stations/MT01", "/surveys/survey1/stations/MT02"]
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter(paths))
    app._mt_data = mock_mt
    app.mt_data_loaded = True

    assert set(app._plot_station_widget.options) == set(paths)


@pytest.mark.plotting
def test_generate_plot_calls_correct_method():
    """Generate Plot should call the MTData method matching the selected plot type."""
    app = _make_app()

    mock_fig = MagicMock()
    mock_fig.plot = MagicMock(return_value=mock_fig)

    # Use a non-station plot type so no station picker is needed
    label = "Station Map"
    method_name, _ = _PLOT_TYPES[label]
    mock_mt = MagicMock(spec=MTData)
    getattr(mock_mt, method_name).return_value = mock_fig
    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_type_widget.value = label

    app._on_generate_plot_clicked(None)

    getattr(mock_mt, method_name).assert_called_once()


@pytest.fixture
def strike_cache_app(monkeypatch):
    from mt_metadata import TF_EDI_CGG

    from mtpy import MT
    from mtpy.imaging.bokeh_plots.plot_strike import PlotStrike

    station = MT(TF_EDI_CGG)
    station.read()
    data = MTData()
    data.add_station(station)
    second = station.copy()
    second.station = "CACHE02"
    data.add_station(second)

    app = _make_app()
    app._complete_load(data)
    app._plot_type_widget.value = "Strike"
    builds = []
    original = PlotStrike.make_strike_df

    def build(plotter):
        builds.append(plotter)
        return original(plotter)

    monkeypatch.setattr(PlotStrike, "make_strike_df", build)
    return app, builds


def _render_strike(app):
    app._plot_type_widget.value = "Strike"
    app._on_generate_plot_clicked(None)
    assert app._plot_status.object.startswith("✅")
    assert app._strike_cache is not None
    return app._strike_cache[-1]


@pytest.mark.plotting
def test_strike_cache_reuses_dataframe_and_tracks_selection(strike_cache_app):
    app, builds = strike_cache_app
    all_data = _render_strike(app)
    assert len(builds) == 1
    assert _render_strike(app) is all_data
    assert len(builds) == 1
    app._plot_type_widget.value = "Station Map"
    app._on_generate_plot_clicked(None)
    assert _render_strike(app) is all_data
    assert len(builds) == 1

    app._apply_selection([app.mt_data.station_paths[0]], origin="test")
    selected_data = _render_strike(app)
    assert len(builds) == 2
    assert len(selected_data) < len(all_data)
    assert _render_strike(app) is selected_data
    assert len(builds) == 2

    app._plot_selected_only_widget.value = False
    pd.testing.assert_frame_equal(_render_strike(app), all_data)
    assert len(builds) == 3


@pytest.mark.plotting
def test_strike_selection_auto_update_rebuilds_before_rendering(strike_cache_app):
    app, builds = strike_cache_app
    all_data = _render_strike(app)
    app._plot_auto_widget.value = True
    app._apply_selection([app.mt_data.station_paths[0]], origin="test")
    assert len(builds) == 2
    assert len(app._strike_cache[-1]) < len(all_data)


@pytest.mark.plotting
def test_strike_cache_detects_programmatic_in_place_edits(strike_cache_app):
    app, builds = strike_cache_app
    original = _render_strike(app).copy()
    dataset = app.mt_data.get_station(app.mt_data.station_paths[0])
    dataset.transfer_function.values[0, 0, 3] += 100 + 50j

    updated = _render_strike(app)
    assert len(builds) == 2
    assert not updated.equals(original)
    fresh = app.mt_data.plot_strike(backend="bokeh", show_plot=False)
    fresh.make_strike_df()
    pd.testing.assert_frame_equal(updated, fresh.strike_df)


@pytest.mark.plotting
@pytest.mark.parametrize("selected_only", [False, True])
def test_strike_cache_invalidated_by_rotation(strike_cache_app, selected_only):
    app, builds = strike_cache_app
    if selected_only:
        app._apply_selection([app.mt_data.station_paths[0]], origin="test")
    _render_strike(app)

    rotation = next(
        widget
        for widget in app._plot_display.select(pn.widgets.TextInput)
        if widget.name == "Rotation Angle"
    )
    rotation.value = "15"
    assert app._strike_cache is None
    assert len(builds) == 2

    updated = _render_strike(app)
    assert len(builds) == 3
    fresh = app._plot_source().plot_strike(backend="bokeh", show_plot=False)
    fresh.make_strike_df()
    pd.testing.assert_frame_equal(updated, fresh.strike_df)


@pytest.mark.plotting
def test_strike_cache_not_reused_after_failed_rotation(strike_cache_app, monkeypatch):
    app, builds = strike_cache_app
    _render_strike(app)
    rotate = app.mt_data.rotate

    def rotate_then_fail(angle, inplace=True):
        rotate(angle, inplace=inplace)
        raise ValueError("rotation failed")

    monkeypatch.setattr(app.mt_data, "rotate", rotate_then_fail)
    rotation = next(
        widget
        for widget in app._plot_display.select(pn.widgets.TextInput)
        if widget.name == "Rotation Angle"
    )
    rotation.value = "15"
    assert any(
        "Rotation Error" in str(pane.object)
        for pane in app._plot_display.select(pn.pane.Markdown)
    )
    updated = _render_strike(app)
    assert len(builds) == 2
    fresh = app.mt_data.plot_strike(backend="bokeh", show_plot=False)
    fresh.make_strike_df()
    pd.testing.assert_frame_equal(updated, fresh.strike_df)


@pytest.mark.plotting
def test_strike_cache_invalidated_by_editor_and_table_edits(strike_cache_app):
    app, builds = strike_cache_app
    original = _render_strike(app).copy()
    path = app.mt_data.station_paths[0]
    station = app.mt_data.get_station(path, as_mt=True)
    z = station.Z
    impedance = z.z
    impedance[0, 0, 1] += 100 + 50j
    z.z = impedance
    app._tf_editor_app._save_edits(path, station, z, station.Tipper)
    assert app._strike_cache is None
    updated = _render_strike(app)
    assert len(builds) == 2
    assert not updated.equals(original)

    app._edit_table_toggle.value = True
    table = app._station_table.value.copy()
    table.loc[0, "latitude"] += 0.01
    app._station_table.value = table
    app._on_update_table_clicked(None)
    assert app._strike_cache is None
    _render_strike(app)
    assert len(builds) == 3


@pytest.mark.plotting
def test_strike_cache_invalidated_on_load_and_reset(strike_cache_app):
    app, builds = strike_cache_app
    _render_strike(app)
    data = app.mt_data
    app._complete_load(data)
    assert app._strike_cache is None
    _render_strike(app)
    assert len(builds) == 2

    app._append_toggle.value = True
    app._complete_load(MTData())
    assert app._strike_cache is None
    _render_strike(app)
    assert len(builds) == 3
    app._on_reset_clicked(None)
    assert app._strike_cache is None


@pytest.mark.plotting
def test_multiple_responses_initially_render_in_plot_tab():
    """The embedded multiple-response panel displays its first station."""
    from mt_metadata import TF_EDI_CGG

    app = _make_app()
    app._file_selector.value = [str(TF_EDI_CGG)]
    app._on_load_clicked(None)
    assert app.mt_data_loaded

    app._plot_type_widget.value = "MT Responses (multiple stations)"
    app._on_generate_plot_clicked(None)

    station = next(
        widget
        for widget in app._plot_display.select(pn.widgets.CheckBoxGroup)
        if widget.name == "Stations"
    )
    assert station.value == [station.options[0]]
    assert app._plot_display.select(pn.pane.Bokeh)
    assert any(
        "1 station(s) rendered" in str(pane.object)
        for pane in app._plot_display.select(pn.pane.Markdown)
    )


@pytest.mark.plotting
def test_generate_plot_station_required_but_none_selected():
    """If station picker has no selection, generate should show a warning."""
    app = _make_app()
    label = "MT Response (single station)"
    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter([]))
    app._mt_data = mock_mt
    app.mt_data_loaded = True

    app._plot_type_widget.value = label
    # Station widget is empty
    app._plot_station_widget.options = []
    app._plot_station_widget.value = None

    app._on_generate_plot_clicked(None)

    assert "⚠️" in app._plot_status.object


@pytest.mark.plotting
def test_plot_types_registry_completeness():
    """_PLOT_TYPES should expose all MTData plot methods in the app."""
    expected_methods = {
        "plot_stations",
        "plot_strike",
        "plot_mt_response",
        "plot_mt_responses",
        "plot_phase_tensor",
        "plot_phase_tensor_map",
        "plot_phase_tensor_pseudosection",
        "plot_penetration_depth_1d",
        "plot_penetration_depth_map",
        "plot_resistivity_phase_maps",
        "plot_resistivity_phase_pseudosections",
    }
    registered_methods = {method for method, _ in _PLOT_TYPES.values()}
    assert registered_methods == expected_methods


@pytest.mark.plotting
def test_backend_widget_default_is_bokeh():
    """Backend radio button should default to 'bokeh'."""
    app = _make_app()
    assert app._plot_backend_widget.value == "bokeh"


@pytest.mark.plotting
def test_backend_widget_options():
    """Backend selector must offer both backends."""
    app = _make_app()
    assert set(app._plot_backend_widget.options) == {"bokeh", "matplotlib"}


@pytest.mark.plotting
def test_generate_plot_passes_backend_to_method():
    """Generate Plot should forward the selected backend to the MTData method."""
    app = _make_app()

    mock_fig = MagicMock()
    mock_fig.plot = MagicMock(return_value=mock_fig)

    label = "Station Map"
    method_name, _ = _PLOT_TYPES[label]
    mock_mt = MagicMock(spec=MTData)
    getattr(mock_mt, method_name).return_value = mock_fig
    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_type_widget.value = label
    app._plot_backend_widget.value = "matplotlib"

    app._on_generate_plot_clicked(None)

    _, call_kwargs = getattr(mock_mt, method_name).call_args
    assert call_kwargs.get("backend") == "matplotlib"


@pytest.mark.plotting
def test_generate_plot_embeds_panel_when_available():
    """When the returned plot object has a panel() method, MTDataApp should
    embed the panel() output rather than calling .plot() directly."""
    app = _make_app()

    # Build a mock plot object that has a panel() method
    mock_panel_app = pn.Column()
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel = MagicMock(return_value=mock_panel_app)
    mock_plot_obj.plot = MagicMock()

    label = "Station Map"
    method_name, _ = _PLOT_TYPES[label]
    mock_mt = MagicMock(spec=MTData)
    getattr(mock_mt, method_name).return_value = mock_plot_obj
    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_type_widget.value = label
    app._plot_backend_widget.value = "bokeh"

    app._on_generate_plot_clicked(None)

    # panel() should have been called, .plot() should NOT have been called
    mock_plot_obj.panel.assert_called_once()
    mock_plot_obj.plot.assert_not_called()

    # The display should contain the panel app
    assert mock_panel_app in app._plot_display.objects


@pytest.mark.plotting
def test_generate_plot_falls_back_to_plot_when_no_panel_method():
    """When the plot object has no panel() method, MTDataApp falls back to
    calling .plot() as before."""
    app = _make_app()

    mock_fig = MagicMock()
    # plot object WITHOUT a panel() method
    mock_plot_obj = MagicMock(spec=["plot", "fig"])
    mock_plot_obj.plot = MagicMock(return_value=mock_fig)

    label = "Station Map"
    method_name, _ = _PLOT_TYPES[label]
    mock_mt = MagicMock(spec=MTData)
    getattr(mock_mt, method_name).return_value = mock_plot_obj
    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_type_widget.value = label

    app._on_generate_plot_clicked(None)

    mock_plot_obj.plot.assert_called_once()
    assert "✅" in app._plot_status.object


@pytest.mark.plotting
def test_generate_phase_tensor_plot_uses_panel_and_station_key():
    """Phase Tensor (single station) should forward station_key and embed panel()."""
    app = _make_app()

    station_path = "/surveys/survey1/stations/MT01"
    mock_panel_app = pn.Column()
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel = MagicMock(return_value=mock_panel_app)

    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter([station_path]))
    mock_mt.plot_phase_tensor.return_value = mock_plot_obj

    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_backend_widget.value = "bokeh"
    app._plot_type_widget.value = "Phase Tensor (single station)"
    app._plot_station_widget.value = station_path

    app._on_generate_plot_clicked(None)

    mock_mt.plot_phase_tensor.assert_called_once()
    _, kwargs = mock_mt.plot_phase_tensor.call_args
    assert kwargs.get("station_key") == station_path
    assert kwargs.get("backend") == "bokeh"
    mock_plot_obj.panel.assert_called_once()
    assert mock_panel_app in app._plot_display.objects


@pytest.mark.plotting
def test_generate_phase_tensor_plot_without_uncertainties():
    import numpy as np
    from mt_metadata import TF_EDI_CGG

    from mtpy import MT

    station = MT(TF_EDI_CGG)
    station.read()
    station.impedance_error = np.zeros_like(station.impedance_error)
    data = MTData()
    path = data.add_station(station)
    assert data.get_station(path, as_mt=True).pt.phimin_error is None

    app = _make_app()
    app._complete_load(data)
    app._plot_type_widget.value = "Phase Tensor (single station)"
    app._plot_station_widget.value = path
    app._on_generate_plot_clicked(None)

    assert app._plot_status.object.startswith("✅")
    assert app._plot_display.select(pn.pane.Bokeh)


@pytest.mark.plotting
def test_generate_phase_tensor_pseudosection_uses_panel_app():
    """Phase Tensor Pseudosection should embed plot_obj.panel()."""
    app = _make_app()

    mock_panel_app = pn.Column()
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel = MagicMock(return_value=mock_panel_app)

    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter([]))
    mock_mt.plot_phase_tensor_pseudosection.return_value = mock_plot_obj

    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_backend_widget.value = "bokeh"
    app._plot_type_widget.value = "Phase Tensor Pseudosection"

    app._on_generate_plot_clicked(None)

    mock_mt.plot_phase_tensor_pseudosection.assert_called_once()
    _, kwargs = mock_mt.plot_phase_tensor_pseudosection.call_args
    assert kwargs.get("backend") == "bokeh"
    mock_plot_obj.panel.assert_called_once()
    assert mock_panel_app in app._plot_display.objects


@pytest.mark.plotting
def test_generate_res_phase_maps_uses_panel_app():
    """Resistivity / Phase Maps should embed plot_obj.panel() in the Plots tab."""
    app = _make_app()

    mock_panel_app = pn.Column()
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel = MagicMock(return_value=mock_panel_app)

    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter([]))
    mock_mt.plot_resistivity_phase_maps.return_value = mock_plot_obj

    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_backend_widget.value = "bokeh"
    app._plot_type_widget.value = "Resistivity / Phase Maps"

    app._on_generate_plot_clicked(None)

    mock_mt.plot_resistivity_phase_maps.assert_called_once()
    _, kwargs = mock_mt.plot_resistivity_phase_maps.call_args
    assert kwargs.get("backend") == "bokeh"
    mock_plot_obj.panel.assert_called_once()
    assert mock_panel_app in app._plot_display.objects


@pytest.mark.plotting
def test_generate_res_phase_pseudosection_uses_panel_app():
    """Resistivity / Phase Pseudosection should embed plot_obj.panel()."""
    app = _make_app()

    mock_panel_app = pn.Column()
    mock_plot_obj = MagicMock()
    mock_plot_obj.panel = MagicMock(return_value=mock_panel_app)

    mock_mt = MagicMock(spec=MTData)
    mock_mt._iter_station_paths = MagicMock(return_value=iter([]))
    mock_mt.plot_resistivity_phase_pseudosections.return_value = mock_plot_obj

    app._mt_data = mock_mt
    app.mt_data_loaded = True
    app._plot_backend_widget.value = "bokeh"
    app._plot_type_widget.value = "Resistivity / Phase Pseudosection"

    app._on_generate_plot_clicked(None)

    mock_mt.plot_resistivity_phase_pseudosections.assert_called_once()
    _, kwargs = mock_mt.plot_resistivity_phase_pseudosections.call_args
    assert kwargs.get("backend") == "bokeh"
    mock_plot_obj.panel.assert_called_once()
    assert mock_panel_app in app._plot_display.objects


def _real_editor(**kwargs):
    import numpy as np

    from mtpy.core.mt import MT
    from mtpy.imaging.bokeh_plots.edit_mt_response import EditMTResponse

    frequency = np.logspace(2, -2, 9)
    mt = MT(station="MT01", survey="a", frequency=frequency)
    z = np.zeros((9, 2, 2), dtype=complex)
    z[:, 0, 1] = np.linspace(1, 9, 9) * (1 + 1j)
    z[:, 1, 0] = -z[:, 0, 1]
    mt.impedance = z
    mt.impedance_error = np.full((9, 2, 2), 0.1)
    mt.impedance_model_error = np.full((9, 2, 2), 0.1)
    t = np.zeros((9, 1, 2), dtype=complex)
    t[:, 0, 0] = 0.1 + 0.05j
    mt.tipper = t
    mt.tipper_error = np.full((9, 1, 2), 0.02)
    other = mt.copy()
    editor = EditMTResponse(
        z_object=mt.Z,
        t_object=mt.Tipper,
        responses=[("b/MT01", other.Z, other.Tipper)],
        station="MT01",
        show_plot=False,
        **kwargs,
    )
    return editor


def _find_button(root, name):
    return next(
        w for w in root.select(pn.widgets.Button) if getattr(w, "name", None) == name
    )


@pytest.mark.plotting
def test_reset_to_original_nothing_to_reset():
    editor = _real_editor()
    assert editor.reset_to_original() is False


@pytest.mark.plotting
def test_reset_to_original_reverts_model_error_and_mask():
    import numpy as np

    editor = _real_editor()
    before = editor.Z.z_model_error.copy()
    editor.add_model_error_to_indices({"xy": {2, 3}}, z_value=5.0)
    assert not np.allclose(editor.Z.z_model_error, before)
    editor.masked_tf_indices = {"xy": {1}}
    editor.plot_model_error = True

    assert editor.reset_to_original() is True
    np.testing.assert_allclose(editor.Z.z_model_error, before)
    assert editor.masked_tf_indices == {}
    assert editor.plot_model_error is False
    assert editor._model_error_edited is False
    # model-error-only edits don't trigger the gray original overlay
    assert editor.reset_to_original() is False


@pytest.mark.plotting
def test_reset_to_original_reverts_add_model_error_by_component():
    import numpy as np

    editor = _real_editor()
    before = editor.Z.z_model_error.copy()
    editor.add_model_error("zxy", z_value=3.0)
    assert not np.allclose(editor.Z.z_model_error, before)
    assert editor.reset_to_original() is True
    np.testing.assert_allclose(editor.Z.z_model_error, before)


@pytest.mark.plotting
def test_reset_to_original_reverts_data_edits_and_keeps_initial_error_type():
    import numpy as np

    editor = _real_editor(plot_model_error=True)
    before = editor.Z.z.copy()
    editor.flip_phase(zxy=True)
    editor.static_shift(ss_x=2.0, ss_y=0.5)
    assert not np.allclose(editor.Z.z, before)

    assert editor.reset_to_original() is True
    np.testing.assert_allclose(editor.Z.z, before)
    assert editor._data_manipulated is False
    assert editor.plot_model_error is True


@pytest.mark.plotting
def test_reset_after_interpolation_restores_periods():
    import numpy as np

    editor = _real_editor()
    periods = editor.Z.period.copy()
    editor.interpolate(np.logspace(-2, 2, 5), extrapolate=True)
    assert editor.Z.z.shape[0] == 5
    assert editor.reset_to_original() is True
    np.testing.assert_allclose(editor.Z.period, periods)


@pytest.mark.plotting
def test_reset_button_reverts_and_replots_with_responses():
    import numpy as np

    editor = _real_editor()
    original = editor.Z.z.copy()
    original_err = editor.Z.z_model_error.copy()
    layout = editor.panel()
    reset_button = _find_button(layout, "Reset")

    # Nothing edited yet: clicking is a harmless no-op
    reset_button.clicks += 1
    np.testing.assert_allclose(editor.Z.z, original)

    editor.flip_phase(zxy=True)
    editor.add_model_error_to_indices({"xy": {0}}, z_value=4.0)
    editor.masked_tf_indices = {"xy": {2}}
    reset_button.clicks += 1

    np.testing.assert_allclose(editor.Z.z, original)
    np.testing.assert_allclose(editor.Z.z_model_error, original_err)
    assert editor.masked_tf_indices == {}
    assert editor._data_manipulated is False
    # responses are preserved and still plotted
    assert [r[0] for r in editor.responses] == ["b/MT01"]
    assert editor.figures


@pytest.mark.plotting
def test_save_edits_clears_model_error_flag():
    editor = _real_editor()
    editor.save_edits_callback = lambda z, t: None
    editor.add_model_error("zxy", z_value=2.0)
    editor.save_edits()
    assert editor._model_error_edited is False
    assert editor.reset_to_original() is False


# ── Shared selection, map, auto-update, template ──────────────────────────────


def _app_with_stations() -> MTDataApp:
    app = _make_app()
    app._mt_data = MagicMock(spec=MTData)
    app._update_penetration_depth = MagicMock()
    app._station_table.value = pd.DataFrame(
        {
            "survey": ["s", "s", "s"],
            "station": ["MT01", "MT02", "MT03"],
            "latitude": [40.0, 40.1, 40.2],
            "longitude": [-120.0, -120.1, -120.2],
            "elevation": [1.0, 2.0, 3.0],
            "n_periods": [10, 10, 10],
            "has_impedandance": [True] * 3,
            "has_tipper": [True] * 3,
        }
    )
    app._update_station_map(app._mt_data)
    return app


@pytest.mark.plotting
def test_station_map_populated_from_table():
    app = _app_with_stations()
    assert app._station_source.data["station"] == ["MT01", "MT02", "MT03"]
    assert app._station_source.data["path"][0].endswith("/MT01")


@pytest.mark.plotting
def test_table_selection_updates_map_and_shared_selection():
    app = _app_with_stations()
    app._station_table.selection = [0, 2]
    assert app._station_source.selected.indices == [0, 2]
    assert [p.rsplit("/", 1)[1] for p in app.selected_station_paths] == [
        "MT01",
        "MT03",
    ]


@pytest.mark.plotting
def test_map_selection_updates_table_and_shared_selection():
    app = _app_with_stations()
    app._station_source.selected.indices = [1]
    assert app._station_table.selection == [1]
    assert len(app.selected_station_paths) == 1
    assert app.selected_station_paths[0].endswith("/MT02")


@pytest.mark.plotting
def test_single_selection_sets_plot_station_picker():
    app = _app_with_stations()
    paths = list(app._station_source.data["path"])
    app._plot_station_widget.options = paths
    app._station_table.selection = [2]
    assert app._plot_station_widget.value == paths[2]


@pytest.mark.plotting
def test_clear_selection_button_clears_everything():
    app = _app_with_stations()
    app._station_table.selection = [0]
    app._clear_selection_button.clicks += 1
    assert app.selected_station_paths == []
    assert app._station_table.selection == []
    assert list(app._station_source.selected.indices) == []


@pytest.mark.plotting
def test_multi_station_plot_uses_selected_subset():
    app = _app_with_stations()
    subset = MagicMock()
    app._mt_data.get_subset.return_value = subset
    app._station_table.selection = [0, 1]
    app._plot_type_widget.value = "Station Map"
    app.mt_data_loaded = True
    app._on_generate_plot_clicked(None)
    app._mt_data.get_subset.assert_called_once()
    subset.plot_stations.assert_called_once()
    app._mt_data.plot_stations.assert_not_called()


@pytest.mark.plotting
def test_selected_only_unchecked_plots_all_stations():
    app = _app_with_stations()
    app._station_table.selection = [0]
    app._plot_selected_only_widget.value = False
    app.mt_data_loaded = True
    app._on_generate_plot_clicked(None)
    app._mt_data.get_subset.assert_not_called()
    app._mt_data.plot_stations.assert_called_once()


@pytest.mark.plotting
def test_auto_update_rerenders_on_plot_input_change():
    app = _app_with_stations()
    app.mt_data_loaded = True
    app._plot_auto_widget.value = True
    app._plot_backend_widget.value = "matplotlib"
    # Outside a server pn.state.execute runs the task immediately.
    assert app._plot_status.object.startswith("✅") or "⚠️" in app._plot_status.object
    app._mt_data.plot_stations.assert_called()


@pytest.mark.plotting
def test_auto_update_off_does_not_render():
    app = _app_with_stations()
    app.mt_data_loaded = True
    app._plot_auto_widget.value = False
    app._on_generate_plot_clicked = MagicMock()
    app._plot_backend_widget.value = "matplotlib"
    app._on_generate_plot_clicked.assert_not_called()


@pytest.mark.plotting
def test_threaded_load_populates_app():
    import threading

    app = _make_app()
    new_data = MagicMock(spec=MTData)
    new_data.station_paths = []
    app._file_selector.value = []
    with patch.object(app, "_load_files", return_value=new_data), patch.object(
        app, "_begin_load", return_value=["x.edi"]
    ), patch.object(app, "_complete_load") as complete:
        app._on_load_clicked_threaded(None)
        for t in threading.enumerate():
            if t is not threading.current_thread() and t.daemon:
                t.join(timeout=5)
    complete.assert_called_once_with(new_data)


@pytest.mark.plotting
def test_template_has_sidebar_and_tabs():
    app = _make_app()
    template = app.template
    assert isinstance(template, pn.template.FastListTemplate)
    assert len(template.sidebar) == 1
    assert len(template.main) == 1


# ── Rotation ──────────────────────────────────────────────────────────────────


def _app_with_real_data() -> MTDataApp:
    from mt_metadata import TF_EDI_CGG

    from mtpy import MT

    mt = MT(TF_EDI_CGG)
    mt.read()
    data = MTData()
    data.add_stations([mt])
    app = _make_app()
    app._complete_load(data)
    return app


def _first_z(mt_data):
    return mt_data.get_station(mt_data.station_paths[0], as_mt=True).Z.z.copy()


@pytest.mark.plotting
def test_rotate_controls_disabled_before_load():
    app = _make_app()
    assert app._rotate_button.disabled is True
    assert app._rotate_undo_button.disabled is True


@pytest.mark.plotting
def test_rotate_without_data_warns():
    app = _make_app()
    app._on_rotate_clicked(None)
    assert "No data loaded" in app._rotate_status.object


@pytest.mark.plotting
def test_rotate_sidebar_section_after_crs():
    app = _make_app()
    objs = list(app.sidebar.objects)
    assert app._rotate_button in app.sidebar.select(pn.widgets.Button)
    crs_idx = objs.index(app._crs_status)
    rotate_row = next(o for o in objs if app._rotate_button in o.select())
    assert objs.index(rotate_row) > crs_idx


@pytest.mark.plotting
def test_rotate_and_undo_restore_original_data():
    import numpy as np

    app = _app_with_real_data()
    assert app._rotate_button.disabled is False
    original = _first_z(app._mt_data)

    app._rotate_angle_widget.value = 30.0
    app._on_rotate_clicked(None)
    rotated = _first_z(app._mt_data)
    assert not np.allclose(rotated, original)
    assert app._rotation_angle == pytest.approx(30.0)
    assert "30" in app._rotate_status.object
    assert app._rotate_undo_button.disabled is False
    assert app._unrotated_mt_data is not None

    # rotations accumulate and the backup stays the original
    app._on_rotate_clicked(None)
    assert app._rotation_angle == pytest.approx(60.0)
    assert np.allclose(_first_z(app._unrotated_mt_data), original)

    app._on_undo_rotation_clicked(None)
    assert np.allclose(_first_z(app._mt_data), original)
    assert app._unrotated_mt_data is None
    assert app._rotation_angle == 0.0
    assert app._rotate_undo_button.disabled is True
    assert "undone" in app._rotate_status.object


@pytest.mark.plotting
def test_rotate_invalidates_strike_cache_and_updates_editor():
    app = _app_with_real_data()
    app._strike_cache = object()
    app._rotate_angle_widget.value = 10.0
    app._on_rotate_clicked(None)
    assert app._strike_cache is None


@pytest.mark.plotting
def test_failed_rotation_restores_data(monkeypatch):
    import numpy as np

    app = _app_with_real_data()
    original = _first_z(app._mt_data)

    def boom(*args, **kwargs):
        raise RuntimeError("bad rotate")

    monkeypatch.setattr(app._mt_data, "rotate", boom)
    app._on_rotate_clicked(None)

    assert "bad rotate" in app._rotate_status.object
    assert np.allclose(_first_z(app._mt_data), original)
    assert app._rotation_angle == 0.0


@pytest.mark.plotting
def test_undo_without_rotation_warns():
    app = _app_with_real_data()
    app._on_undo_rotation_clicked(None)
    assert "Nothing to undo" in app._rotate_status.object


@pytest.mark.plotting
def test_reset_and_new_load_clear_rotation_backup():
    app = _app_with_real_data()
    app._rotate_angle_widget.value = 20.0
    app._on_rotate_clicked(None)
    app._on_reset_clicked(None)
    assert app._unrotated_mt_data is None
    assert app._rotate_button.disabled is True
    assert app._rotate_undo_button.disabled is True

    app = _app_with_real_data()
    app._on_rotate_clicked(None)
    app._complete_load(app._mt_data.copy())
    assert app._unrotated_mt_data is None
    assert app._rotation_angle == 0.0


# ── Model errors ──────────────────────────────────────────────────────────────


@pytest.mark.plotting
def test_model_error_controls_disabled_before_load():
    app = _make_app()
    assert app._model_error_button.disabled is True
    app._on_compute_model_error_clicked(None)
    assert "No data loaded" in app._model_error_status.object


@pytest.mark.plotting
def test_model_error_sidebar_section_after_rotation():
    app = _make_app()
    objs = list(app.sidebar.objects)
    assert objs.index(app._model_error_status) > objs.index(app._rotate_status)
    assert app._model_error_button in app.sidebar.select(pn.widgets.Button)
    assert list(app._t_error_type_widget.options) == ["absolute", "percent"]


@pytest.mark.plotting
def test_compute_model_error_uses_widget_values():
    import numpy as np

    app = _app_with_real_data()
    assert app._model_error_button.disabled is False

    app._z_error_type_widget.value = "percent"
    app._z_error_value_widget.value = 10.0
    app._z_floor_widget.value = False
    app._t_error_type_widget.value = "percent"
    app._t_error_value_widget.value = 5.0
    app._t_floor_widget.value = False
    app._on_compute_model_error_clicked(None)

    z_err = app._mt_data.z_model_error
    t_err = app._mt_data.t_model_error
    assert (z_err.error_type, z_err.error_value, z_err.floor) == ("percent", 0.1, False)
    assert (t_err.error_type, t_err.error_value, t_err.floor) == (
        "percent",
        0.05,
        False,
    )
    assert "Model errors computed" in app._model_error_status.object

    mt_obj = app._mt_data.get_station(app._mt_data.station_paths[0], as_mt=True)
    assert np.any(mt_obj.impedance_model_error != 0)
    assert app._model_error_button.disabled is False


@pytest.mark.plotting
def test_compute_model_error_failure_reports_error(monkeypatch):
    app = _app_with_real_data()

    def boom(**kwargs):
        raise RuntimeError("bad errors")

    monkeypatch.setattr(app._mt_data, "compute_model_errors", boom)
    app._on_compute_model_error_clicked(None)
    assert "bad errors" in app._model_error_status.object
    assert app._model_error_button.disabled is False


@pytest.mark.plotting
def test_reset_disables_model_error_button():
    app = _app_with_real_data()
    app._on_reset_clicked(None)
    assert app._model_error_button.disabled is True
