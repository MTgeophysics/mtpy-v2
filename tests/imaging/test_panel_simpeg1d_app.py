"""Tests for the Simpeg1D Panel modeling app."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


panel = pytest.importorskip("panel")

from mtpy.imaging.bokeh_plots.panel_simpeg1d_app import (
    _layered_forward_response,
    Simpeg1DPanelApp,
)


@pytest.fixture
def sample_station_df() -> pd.DataFrame:
    freq = np.array([100.0, 10.0, 1.0, 0.1], dtype=float)
    res = np.array([10.0, 20.0, 30.0, 40.0], dtype=float)
    phase = np.array([45.0, 40.0, 35.0, 30.0], dtype=float)
    return pd.DataFrame(
        {
            "frequency": freq,
            "res_xy": res,
            "res_xy_error": res * 0.1,
            "phase_xy": phase,
            "phase_xy_error": np.ones_like(phase) * 2.5,
            "res_yx": res * 1.1,
            "res_yx_error": res * 0.12,
            "phase_yx": phase * 0.95,
            "phase_yx_error": np.ones_like(phase) * 2.8,
        }
    )


def _mock_mt_data(sample_station_df: pd.DataFrame):
    mt_obj = MagicMock()
    mt_obj.to_dataframe.return_value = SimpleNamespace(
        dataframe=sample_station_df.copy()
    )

    mt_data = MagicMock()
    mt_data._iter_station_paths.return_value = iter(["/surveys/s1/stations/MT01"])
    mt_data.get_station.return_value = mt_obj
    return mt_data


@pytest.fixture
def patch_fake_simpeg(monkeypatch):
    class FakeSimpeg1D:
        def __init__(
            self, mt_dataframe, mode, resistivity_error=10.0, phase_error=2.5, **kwargs
        ):
            self.mt_dataframe = mt_dataframe
            self.mode = mode
            self.resistivity_error = resistivity_error
            self.phase_error = phase_error
            self.output_dict = {}
            self.n_layers = 50
            self.dz = 5.0
            self.z_factor = 1.2
            self.rho_initial = 100.0
            self.rho_reference = 100.0

            if mode == "tm":
                res_col, res_err_col = "res_yx", "res_yx_error"
                phase_col, phase_err_col = "phase_yx", "phase_yx_error"
            else:
                res_col, res_err_col = "res_xy", "res_xy_error"
                phase_col, phase_err_col = "phase_xy", "phase_xy_error"

            self._sub_df = pd.DataFrame(
                {
                    "frequency": mt_dataframe["frequency"].to_numpy(dtype=float),
                    "res": mt_dataframe[res_col].to_numpy(dtype=float),
                    "res_error": np.maximum(
                        mt_dataframe[res_err_col].to_numpy(dtype=float),
                        mt_dataframe[res_col].to_numpy(dtype=float)
                        * resistivity_error
                        / 100,
                    ),
                    "phase": mt_dataframe[phase_col].to_numpy(dtype=float),
                    "phase_error": np.maximum(
                        mt_dataframe[phase_err_col].to_numpy(dtype=float), phase_error
                    ),
                }
            )

        @property
        def periods(self):
            return 1.0 / self._sub_df["frequency"]

        @staticmethod
        def _phase_for_plotting(values):
            arr = np.asarray(values, dtype=float)
            return np.where(arr < 0.0, arr + 180.0, arr)

        @property
        def _plot_z(self):
            return np.arange(self.n_layers + 1, dtype=float) * 0.1

        def run_fixed_layer_inversion(self, **kwargs):
            n = len(self._sub_df)
            dpred = np.column_stack(
                [
                    self._sub_df["res"].to_numpy(dtype=float),
                    self._sub_df["phase"].to_numpy(dtype=float),
                ]
            ).reshape((n * 2,))
            self.output_dict = {}
            for iteration in (11, 2, 7):
                predicted = dpred.reshape((n, 2)).copy()
                predicted[:, 0] *= iteration
                predicted[:, 1] -= iteration
                resistivity = np.linspace(10.0, 100.0, self.n_layers + 1) * iteration
                self.output_dict[iteration] = {
                    "dpred": predicted.ravel(),
                    "m": np.log(1.0 / resistivity),
                    "phi_d": float(iteration + 1),
                    "phi_m": float(iteration + 2),
                    "beta": float(iteration + 3),
                }

    monkeypatch.setattr(
        "mtpy.imaging.bokeh_plots.panel_simpeg1d_app.Simpeg1D",
        FakeSimpeg1D,
    )


@pytest.mark.plotting
def test_parameter_cards_keep_action_buttons_accessible():
    app = Simpeg1DPanelApp()
    view = app.view
    cards = {card.title: card for card in view.select(panel.Card)}

    forward = cards["Error Floors and Forward Model Parameters"]
    inversion = cards["1D Inversion Parameters"]
    assert forward.collapsed and inversion.collapsed

    forward_widgets = forward.select(panel.widgets.Widget)
    for widget in (
        app._res_model_error_widget,
        app._phase_model_error_widget,
        app._selected_res_error_widget,
        app._selected_phase_error_widget,
        app._manual_layers_widget,
        app._manual_thickness_widget,
        app._manual_max_depth_widget,
        app._manual_rho_widget,
        app._reset_model_button,
    ):
        assert any(item is widget for item in forward_widgets)

    inversion_widgets = inversion.select(panel.widgets.Widget)
    for widget in (
        app._n_layers_widget,
        app._dz_widget,
        app._z_factor_widget,
        app._rho_initial_widget,
        app._rho_reference_widget,
        app._max_iter_widget,
        app._max_iter_cg_widget,
        app._alpha_s_widget,
        app._alpha_z_widget,
        app._beta0_ratio_widget,
        app._cooling_factor_widget,
        app._cooling_rate_widget,
        app._chi_factor_widget,
        app._use_irls_widget,
        app._p_s_widget,
        app._p_z_widget,
    ):
        assert any(item is widget for item in inversion_widgets)

    all_widgets = view.select(panel.widgets.Widget)
    for button in (
        app._apply_error_button,
        app._mask_selected_button,
        app._unmask_selected_button,
        app._run_button,
    ):
        assert any(item is button for item in all_widgets)
        assert not any(item is button for item in forward_widgets + inversion_widgets)
    view.get_root()


@pytest.mark.plotting
def test_model_visibility_buttons_control_both_plots(
    sample_station_df, patch_fake_simpeg
):
    from bokeh.models import GlyphRenderer, PointDrawTool

    app = Simpeg1DPanelApp()
    view = app.view
    view.get_root()
    buttons = app._model_visibility_buttons
    assert set(buttons) == {"forward", "inversion", "editable"}
    assert all(
        button.value and button.button_type == "success" for button in buttons.values()
    )
    assert all(
        button in view.select(panel.widgets.Toggle) for button in buttons.values()
    )

    buttons["inversion"].value = False
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._n_layers_widget.value = 3
    app._on_run_clicked()
    sim = app._simpeg
    manual = app._manual_resistivity.copy()
    editable = app._inversion_copy_resistivity.copy()

    def assert_visibility(name, visible, counts):
        figures = [app._model_plot.object, *app._response_plot.object.children]
        for fig, count in zip(figures, counts):
            renderers = [
                renderer
                for renderer in fig.renderers
                if isinstance(renderer, GlyphRenderer) and renderer.name == name
            ]
            assert len(renderers) == count
            assert all(renderer.visible == visible for renderer in renderers)
            for legend in fig.legend:
                for item in legend.items:
                    if any(renderer.name == name for renderer in item.renderers):
                        assert item.visible == visible

    assert_visibility("inversion", False, [1, 1, 1])
    assert_visibility("forward", True, [3, 1, 1])
    assert_visibility("editable", True, [3, 1, 1])

    app._manual_rho_source.selected.indices = [0]
    original_model_plot = app._model_plot.object
    original_response_plot = app._response_plot.object
    original_model_plot.x_range.start = 2
    buttons["forward"].value = False
    assert buttons["forward"].button_type == "default"
    assert_visibility("forward", False, [3, 1, 1])
    assert_visibility("editable", True, [3, 1, 1])
    drag = original_model_plot.select_one(PointDrawTool)
    assert {renderer.name for renderer in drag.renderers} == {"editable"}
    assert not app._manual_rho_source.selected.indices
    assert app._model_plot.object is original_model_plot
    assert app._response_plot.object is original_response_plot
    assert original_model_plot.x_range.start == 2

    buttons["editable"].value = False
    assert_visibility("editable", False, [3, 1, 1])
    assert not drag.renderers
    app._iteration_widget.value = 2
    assert_visibility("forward", False, [3, 1, 1])
    assert_visibility("editable", False, [3, 1, 1])
    assert_visibility("inversion", False, [1, 1, 1])

    buttons["forward"].value = True
    buttons["inversion"].value = True
    buttons["editable"].value = True
    assert all(button.button_type == "success" for button in buttons.values())
    assert_visibility("forward", True, [3, 1, 1])
    assert_visibility("inversion", True, [1, 1, 1])
    assert_visibility("editable", True, [3, 1, 1])
    assert app._simpeg is sim
    np.testing.assert_allclose(app._manual_resistivity, manual)
    assert not np.array_equal(app._inversion_copy_resistivity, editable)
    np.testing.assert_allclose(
        app._inversion_copy_resistivity, 1 / np.exp(sim.output_dict[2]["m"][::-1])
    )


@pytest.mark.plotting
def test_set_mt_data_populates_station_options(sample_station_df, patch_fake_simpeg):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))

    assert app._station_widget.options == ["/surveys/s1/stations/MT01"]
    assert app._station_widget.value == "/surveys/s1/stations/MT01"


@pytest.mark.plotting
def test_forward_response_matches_layered_earth_solution():
    from scipy.constants import mu_0

    frequencies = np.array([100.0, 1.0, 0.01])
    halfspace = _layered_forward_response(frequencies, [100.0], [])
    np.testing.assert_allclose(halfspace[:, 0], 100.0)
    np.testing.assert_allclose(halfspace[:, 1] + 180.0, 45.0)

    with np.errstate(over="raise"):
        deep = _layered_forward_response(
            np.r_[frequencies, 10000.0],
            [100.0] * 4,
            [100.0, np.sqrt(1e7), 100000.0],
        )
    np.testing.assert_allclose(deep[:, 0], 100.0)
    np.testing.assert_allclose(deep[:, 1] + 180.0, 45.0)

    omega = 2 * np.pi * frequencies
    z_top = np.sqrt(1j * omega * mu_0 * 10.0)
    z_bottom = np.sqrt(1j * omega * mu_0 * 100.0)
    propagation = np.sqrt(1j * omega * mu_0 / 10.0)
    tangent = np.tanh(propagation * 1000.0)
    impedance = z_top * (z_bottom + z_top * tangent) / (z_top + z_bottom * tangent)
    expected_rho = abs(impedance) ** 2 / (omega * mu_0)
    expected_phase = np.angle(impedance, deg=True)
    result = _layered_forward_response(frequencies, [10.0, 100.0], [1000.0])
    np.testing.assert_allclose(result[:, 0], expected_rho, rtol=1e-6)
    np.testing.assert_allclose(result[:, 1] + 180.0, expected_phase, rtol=1e-6)

    impedance = np.sqrt(1j * omega * mu_0 * 100.0)
    for resistivity, thickness in [(50.0, 1300.0), (10.0, 300.0)]:
        characteristic = np.sqrt(1j * omega * mu_0 * resistivity)
        propagation = np.sqrt(1j * omega * mu_0 / resistivity)
        tangent = np.tanh(propagation * thickness)
        impedance = (
            characteristic
            * (impedance + characteristic * tangent)
            / (characteristic + impedance * tangent)
        )
    result = _layered_forward_response(
        frequencies, [10.0, 50.0, 100.0], [300.0, 1600.0]
    )
    np.testing.assert_allclose(
        result[:, 0], abs(impedance) ** 2 / (omega * mu_0), rtol=1e-6
    )
    np.testing.assert_allclose(
        result[:, 1] + 180.0, np.angle(impedance, deg=True), rtol=1e-6
    )


@pytest.mark.plotting
def test_depth_model_grid_uses_clamped_logarithmic_plasma(
    sample_station_df, patch_fake_simpeg
):
    from bokeh.models import ColumnDataSource, LogColorMapper
    from bokeh.palettes import Plasma256

    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    fig = app._model_plot.object
    source = fig.select_one({"type": ColumnDataSource, "name": "resistivity_grid"})
    renderer = next(
        renderer for renderer in fig.renderers if renderer.data_source is source
    )
    mapper = renderer.glyph.line_color.transform

    assert fig.xgrid[0].grid_line_color is None
    assert renderer.level == "underlay"
    assert isinstance(mapper, LogColorMapper)
    assert (mapper.low, mapper.high) == (0.1, 10000)
    assert (mapper.low_color, mapper.high_color) == (Plasma256[-1], Plasma256[0])
    assert list(mapper.palette) == list(reversed(Plasma256))
    assert source.data["x"] == [0.1, 1, 10, 100, 1000, 10000]
    for axis_range in (fig.x_range, fig.y_range):
        for endpoint in ("start", "end"):
            callback = axis_range.js_property_callbacks[f"change:{endpoint}"][0]
            assert callback.args["source"] is source
            assert callback.args["ticker"] is fig.xaxis[0].ticker


@pytest.mark.plotting
def test_manual_model_updates_response_without_inversion(
    sample_station_df, patch_fake_simpeg
):
    from bokeh.models import PointDrawTool

    app = Simpeg1DPanelApp()
    app.view.get_root()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    assert app._simpeg is None
    assert app._model_plot.object.select_one(PointDrawTool) is not None
    assert app._model_plot.object.x_range.start == 0.1
    assert app._model_plot.object.x_range.end == 10000
    np.testing.assert_allclose(
        app._manual_interfaces, [100.0, np.sqrt(100.0 * 100000.0), 100000.0]
    )
    np.testing.assert_allclose(app._manual_response_source.data["res"], 100.0)

    rho_data = dict(app._manual_rho_source.data)
    rho_data["x"] = [10.0, 100.0, 100.0, 100.0]
    app._manual_rho_source.data = rho_data
    first_response = np.array(app._manual_response_source.data["res"])
    assert not np.allclose(first_response, 100.0)
    assert app._simpeg is None

    depth_data = dict(app._manual_depth_source.data)
    depth_data["y"] = [0.8, 1.0, 1.5]
    app._manual_depth_source.data = depth_data
    assert not np.allclose(app._manual_response_source.data["res"], first_response)
    np.testing.assert_allclose(app._manual_interfaces, [800.0, 1000.0, 1500.0])
    expected = _layered_forward_response(
        sample_station_df["frequency"], app._manual_resistivity, app._manual_interfaces
    )
    np.testing.assert_allclose(app._manual_response_source.data["res"], expected[:, 0])
    np.testing.assert_allclose(
        app._manual_response_source.data["phase"], expected[:, 1] + 180.0
    )

    invalid = dict(app._manual_depth_source.data)
    invalid["y"] = [1.2, 1.0, 1.5]
    app._manual_depth_source.data = invalid
    assert "strictly increasing" in app._status.object
    np.testing.assert_allclose(app._manual_depth_source.data["y"], [0.8, 1.0, 1.5])
    np.testing.assert_allclose(app._manual_response_source.data["res"], expected[:, 0])

    invalid_rho = dict(app._manual_rho_source.data)
    invalid_rho["x"] = [0.0, 100.0, 100.0, 100.0]
    app._manual_rho_source.data = invalid_rho
    assert "positive and finite" in app._status.object
    np.testing.assert_allclose(app._manual_resistivity, [10.0, 100.0, 100.0, 100.0])

    app._source.selected.indices = [1]
    app._manual_layers_widget.value = 3
    app._manual_thickness_widget.value = 100.0
    app._on_reset_model_clicked()
    np.testing.assert_allclose(app._manual_interfaces, [100.0, 100000.0])
    app._manual_layers_widget.value = 4
    app._manual_thickness_widget.value = 250.0
    app._on_reset_model_clicked()
    np.testing.assert_allclose(app._manual_interfaces, [250.0, 5000.0, 100000.0])
    app._manual_thickness_widget.value = 100000.0
    app._on_reset_model_clicked()
    assert "less than model depth" in app._status.object
    np.testing.assert_allclose(app._manual_interfaces, [250.0, 5000.0, 100000.0])
    app._manual_layers_widget.value = 2
    assert app._manual_thickness_widget.disabled
    app._on_reset_model_clicked()
    np.testing.assert_allclose(app._manual_interfaces, [100000.0])
    app._manual_layers_widget.value = 1
    app._on_reset_model_clicked()
    assert app._source.selected.indices == [1]
    assert len(app._manual_resistivity) == 1
    assert len(app._manual_interfaces) == 0
    assert max(app._manual_model_source.data["y"]) == 100.0
    np.testing.assert_allclose(app._manual_response_source.data["res"], 100.0)


@pytest.mark.plotting
def test_forward_model_depth_controls(sample_station_df, patch_fake_simpeg):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    app._manual_thickness_widget.value = 250.0
    app._manual_max_depth_widget.value = 25000.0
    app._on_reset_model_clicked()
    np.testing.assert_allclose(app._manual_interfaces, [250.0, 2500.0, 25000.0])
    assert app._manual_model_depth == 25000.0

    app._manual_max_depth_widget.value = 50000.0
    rho_data = dict(app._manual_rho_source.data)
    rho_data["x"] = [20.0, 100.0, 100.0, 100.0]
    app._manual_rho_source.data = rho_data
    assert app._manual_model_depth == 25000.0
    np.testing.assert_allclose(app._manual_interfaces, [250.0, 2500.0, 25000.0])

    app._on_reset_model_clicked()
    expected = [250.0, np.sqrt(250.0 * 50000.0), 50000.0]
    np.testing.assert_allclose(app._manual_interfaces, expected)
    app._manual_max_depth_widget.value = 250.0
    app._on_reset_model_clicked()
    assert "less than model depth" in app._status.object
    np.testing.assert_allclose(app._manual_interfaces, expected)
    assert app._manual_model_depth == 50000.0

    app._manual_max_depth_widget.value = 0.0
    app._on_reset_model_clicked()
    assert "Model depth must be positive" in app._status.object
    np.testing.assert_allclose(app._manual_interfaces, expected)

    app._manual_max_depth_widget.value = 25000.0
    app._manual_layers_widget.value = 2
    assert app._manual_thickness_widget.disabled
    app._on_reset_model_clicked()
    np.testing.assert_allclose(app._manual_interfaces, [25000.0])
    app._manual_layers_widget.value = 1
    app._on_reset_model_clicked()
    assert not len(app._manual_interfaces)
    assert max(app._manual_model_source.data["y"]) == 25.0
    app._manual_layers_widget.value = 4
    assert not app._manual_thickness_widget.disabled


@pytest.mark.plotting
def test_inversion_copy_is_independently_editable(sample_station_df, patch_fake_simpeg):
    from bokeh.models import PointDrawTool

    app = Simpeg1DPanelApp()
    app.view.get_root()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._n_layers_widget.value = 3
    forward_rho = app._manual_resistivity.copy()
    forward_depths = app._manual_interfaces.copy()
    forward_response = app._manual_response_source.data["res"].copy()
    app._on_run_clicked()

    sim = app._simpeg
    original_model = sim.output_dict[11]["m"].copy()
    np.testing.assert_allclose(
        app._inversion_copy_resistivity, 1.0 / np.exp(original_model[::-1])
    )
    np.testing.assert_allclose(app._inversion_copy_interfaces, sim._plot_z[1:] * 1000)
    drag = app._model_plot.object.select_one(PointDrawTool)
    assert {renderer.data_source for renderer in drag.renderers} == {
        app._manual_rho_source,
        app._manual_depth_source,
        app._inversion_copy_rho_source,
        app._inversion_copy_depth_source,
    }
    for fig in app._response_plot.object.children:
        assert any(
            renderer.data_source is app._inversion_copy_response_source
            for renderer in fig.renderers
        )

    copy_response = np.array(app._inversion_copy_response_source.data["res"])
    rho_data = dict(app._inversion_copy_rho_source.data)
    rho_data["x"] = rho_data["x"].copy()
    rho_data["x"][0] *= 2
    app._inversion_copy_rho_source.data = rho_data
    assert not np.allclose(
        app._inversion_copy_response_source.data["res"], copy_response
    )

    depth_data = dict(app._inversion_copy_depth_source.data)
    depth_data["y"] = np.array([0.05, 0.2, 0.3])
    app._inversion_copy_depth_source.data = depth_data
    np.testing.assert_allclose(app._inversion_copy_interfaces, [50.0, 200.0, 300.0])
    expected = _layered_forward_response(
        sample_station_df["frequency"],
        app._inversion_copy_resistivity,
        app._inversion_copy_interfaces,
    )
    np.testing.assert_allclose(
        app._inversion_copy_response_source.data["res"], expected[:, 0]
    )
    np.testing.assert_allclose(
        app._inversion_copy_response_source.data["phase"], expected[:, 1] + 180
    )
    np.testing.assert_allclose(sim.output_dict[11]["m"], original_model)
    np.testing.assert_allclose(app._manual_resistivity, forward_rho)
    np.testing.assert_allclose(app._manual_interfaces, forward_depths)
    np.testing.assert_allclose(
        app._manual_response_source.data["res"], forward_response
    )

    invalid = dict(app._inversion_copy_depth_source.data)
    invalid["y"] = [0.2, 0.1, 0.3]
    app._inversion_copy_depth_source.data = invalid
    assert "strictly increasing" in app._status.object
    np.testing.assert_allclose(
        app._inversion_copy_depth_source.data["y"], [0.05, 0.2, 0.3]
    )

    app._source.selected.indices = [0]
    app._on_mask_selected_clicked()
    assert app._inversion_copy_resistivity is None
    assert not len(app._inversion_copy_response_source.data["res"])
    np.testing.assert_allclose(app._manual_resistivity, forward_rho)


@pytest.mark.plotting
@pytest.mark.parametrize("select_on_plot", [True, False])
def test_iteration_selection_reloads_editable_copy(
    sample_station_df, patch_fake_simpeg, select_on_plot
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._n_layers_widget.value = 3
    app._on_run_clicked()
    sim = app._simpeg
    saved_models = {key: result["m"].copy() for key, result in sim.output_dict.items()}
    forward_rho = app._manual_resistivity.copy()

    rho_data = dict(app._inversion_copy_rho_source.data)
    rho_data["x"] = rho_data["x"].copy() * 2
    app._inversion_copy_rho_source.data = rho_data
    depth_data = dict(app._inversion_copy_depth_source.data)
    depth_data["y"] = [0.05, 0.2, 0.3]
    app._inversion_copy_depth_source.data = depth_data
    app._source.selected.indices = [1]

    if select_on_plot:
        app._fitting_source.selected.indices = [0]
    else:
        app._iteration_widget.value = 2

    assert app._iteration_widget.value == 2
    assert app._fitting_source.selected.indices == [0]
    assert app._source.selected.indices == [1]
    rho = 1.0 / np.exp(saved_models[2][::-1])
    depths = sim._plot_z[1:] * 1000
    np.testing.assert_allclose(app._inversion_copy_resistivity, rho)
    np.testing.assert_allclose(app._inversion_copy_interfaces, depths)
    expected = _layered_forward_response(sample_station_df["frequency"], rho, depths)
    np.testing.assert_allclose(
        app._inversion_copy_response_source.data["res"], expected[:, 0]
    )
    np.testing.assert_allclose(
        app._inversion_copy_response_source.data["phase"], expected[:, 1] + 180
    )
    np.testing.assert_allclose(app._manual_resistivity, forward_rho)
    for iteration, model in saved_models.items():
        np.testing.assert_allclose(sim.output_dict[iteration]["m"], model)

    if select_on_plot:
        app._iteration_widget.value = 7
    else:
        app._fitting_source.selected.indices = [1]
    np.testing.assert_allclose(
        app._inversion_copy_resistivity, 1.0 / np.exp(saved_models[7][::-1])
    )


@pytest.mark.plotting
def test_iteration_copy_error_preserves_inversion_and_can_recover(
    sample_station_df, patch_fake_simpeg, monkeypatch
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._on_run_clicked()
    sim = app._simpeg
    original = app._set_inversion_copy

    def fail_copy(*args, **kwargs):
        raise ValueError("invalid copied model")

    monkeypatch.setattr(app, "_set_inversion_copy", fail_copy)
    app._iteration_widget.value = 2
    assert app._simpeg is sim
    assert app._inversion_copy_resistivity is None
    assert "invalid copied model" in app._status.object
    assert app._model_plot.object.title.text.endswith("iteration 2)")

    monkeypatch.setattr(app, "_set_inversion_copy", original)
    app._iteration_widget.value = 7
    np.testing.assert_allclose(
        app._inversion_copy_resistivity,
        1.0 / np.exp(sim.output_dict[7]["m"][::-1]),
    )
    assert "invalid copied model" not in app._status.object


@pytest.mark.plotting
def test_inversion_copy_matches_simpeg_forward_response(monkeypatch):
    import mtpy_data
    from simpeg import maps
    from simpeg.electromagnetics import natural_source as nsem

    from mtpy.core.mt_data import MTData
    from mtpy.modeling.simpeg.recipes.inversion_1d import Simpeg1D

    def run_stub(sim, **kwargs):
        receivers = [
            nsem.receivers.Impedance([[]], component="rho", orientation="yx"),
            nsem.receivers.Impedance([[]], component="phase", orientation="yx"),
        ]
        survey = nsem.survey.Survey(
            [nsem.sources.Planewave(receivers, freq) for freq in sim.frequencies]
        )
        model = np.log(1.0 / np.array([10.0, 30.0, 100.0, 300.0]))
        simulation = nsem.simulation_1d.Simulation1DRecursive(
            survey=survey,
            sigmaMap=maps.ExpMap(nP=len(model)),
            thicknesses=sim.thicknesses,
        )
        sim.output_dict = {
            1: {
                "m": model,
                "dpred": simulation.dpred(model),
                "phi_d": 1.0,
                "phi_m": 1.0,
                "beta": 1.0,
            }
        }

    monkeypatch.setattr(Simpeg1D, "run_fixed_layer_inversion", run_stub)
    data = MTData()
    data.add_stations([str(mtpy_data.GRID / "gv100.edi")])
    app = Simpeg1DPanelApp()
    app.set_mt_data(data)
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    assert "Loaded station" in app._status.object, app._status.object
    app._n_layers_widget.value = 3
    app._dz_widget.value = 50.0
    app._z_factor_widget.value = 2.0
    app._on_run_clicked()

    assert "Inversion complete" in app._status.object, app._status.object
    predicted = app._simpeg.output_dict[1]["dpred"].reshape(-1, 2)
    np.testing.assert_allclose(app._inversion_copy_interfaces, [50.0, 150.0, 350.0])
    np.testing.assert_allclose(
        app._inversion_copy_response_source.data["res"], predicted[:, 0]
    )
    np.testing.assert_allclose(
        app._inversion_copy_response_source.data["phase"],
        app._simpeg._phase_for_plotting(predicted[:, 1]),
    )


@pytest.mark.plotting
def test_inversion_results_survive_editable_copy_error(
    sample_station_df, patch_fake_simpeg, monkeypatch
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    def fail_copy(*args, **kwargs):
        raise ValueError("invalid copied model")

    monkeypatch.setattr(app, "_set_inversion_copy", fail_copy)
    app._on_run_clicked()

    assert app._simpeg is not None
    assert "Inversion complete" in app._output.object
    assert "editable copy could not be created" in app._status.object
    assert "invalid copied model" in app._status.object
    assert app._inversion_copy_resistivity is None


@pytest.mark.plotting
def test_manual_edits_keep_inversion_results(sample_station_df, patch_fake_simpeg):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._on_run_clicked()
    sim = app._simpeg
    rho_data = dict(app._manual_rho_source.data)
    rho_data["x"] = [25.0, 100.0, 100.0, 100.0]
    app._manual_rho_source.data = rho_data
    assert app._simpeg is sim
    app._iteration_widget.value = 2
    assert app._model_plot.object.title.text.endswith("iteration 2)")
    assert app._model_plot.object.x_range.start == 0.1
    assert app._model_plot.object.x_range.end == 10000
    np.testing.assert_allclose(app._manual_resistivity, [25.0, 100.0, 100.0, 100.0])


@pytest.mark.plotting
def test_load_station_data_creates_working_dataframe(
    sample_station_df, patch_fake_simpeg
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    assert not app._data_df.empty
    assert {"frequency", "res", "res_error", "phase", "phase_error", "use"}.issubset(
        set(app._data_df.columns)
    )


@pytest.mark.plotting
def test_mask_and_unmask_selected_points(sample_station_df, patch_fake_simpeg):
    app = Simpeg1DPanelApp()
    app.view.get_root()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    n0 = len(app._data_df)
    app._source.selected.indices = [0, 2]
    app._on_mask_selected_clicked()

    assert len(app._data_df) == n0
    assert app._data_df["use"].tolist() == [False, True, False, True]
    assert app._source.data["point_color"][0] == "#999999"
    app._source.selected.indices = [0]
    app._on_unmask_selected_clicked()
    assert app._data_df["use"].tolist() == [True, True, False, True]


@pytest.mark.plotting
def test_apply_errors_updates_selected_rows(sample_station_df, patch_fake_simpeg):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    app._source.selected.indices = [0]
    before_res_err = float(app._data_df.loc[0, "res_error"])
    before_phase_err = float(app._data_df.loc[0, "phase_error"])

    app._selected_res_error_widget.value = 25.0
    app._selected_phase_error_widget.value = 5.0
    app._on_apply_errors_clicked()

    assert float(app._data_df.loc[0, "res_error"]) >= before_res_err
    assert float(app._data_df.loc[0, "phase_error"]) >= before_phase_err


@pytest.mark.plotting
def test_floor_changes_preserve_selected_edits_and_allow_lowering(
    sample_station_df, patch_fake_simpeg
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._source.selected.indices = [1]
    app._selected_res_error_widget.value = 25.0
    app._selected_phase_error_widget.value = 5.0
    app._on_apply_errors_clicked()
    app._source.selected.indices = [2]
    app._on_mask_selected_clicked()

    app._res_model_error_widget.value = 50.0
    app._phase_model_error_widget.value = 8.0
    app._res_model_error_widget.value = 10.0
    app._phase_model_error_widget.value = 2.5

    assert app._data_df.loc[1, "res_error"] == pytest.approx(5.0)
    assert app._data_df.loc[1, "phase_error"] == pytest.approx(5.0)
    assert app._data_df.loc[0, "res_error"] == pytest.approx(1.0)
    assert not app._data_df.loc[2, "use"]


@pytest.mark.plotting
def test_changed_mode_requires_reload_before_inversion(
    sample_station_df, patch_fake_simpeg
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._mode_widget.value = "yx"
    rho_data = dict(app._manual_rho_source.data)
    rho_data["x"] = [20.0, 100.0, 100.0, 100.0]
    app._manual_rho_source.data = rho_data
    np.testing.assert_allclose(app._manual_resistivity, 100.0)
    assert "Load the selected station and mode" in app._status.object
    app._on_run_clicked()
    assert "Load the selected station and mode" in app._status.object
    assert app._simpeg is None


@pytest.mark.plotting
def test_all_masked_cannot_run_and_unmask_restores_inversion(
    sample_station_df, patch_fake_simpeg
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._source.selected.indices = list(range(len(app._data_df)))
    app._on_mask_selected_clicked()
    app._on_run_clicked()
    assert "All points are disabled" in app._status.object
    app._source.selected.indices = [0]
    app._on_unmask_selected_clicked()
    app._on_run_clicked()
    assert "Inversion complete" in app._status.object
    assert len(app._simpeg._sub_df) == 1


@pytest.mark.plotting
@pytest.mark.parametrize("mode", ["xy", "yx", "det"])
def test_real_mode_edits_are_inversion_only(mode, monkeypatch):
    import mtpy_data
    import xarray as xr

    from mtpy.core.mt_data import MTData
    from mtpy.modeling.simpeg.recipes.inversion_1d import Simpeg1D

    data = MTData()
    data.add_stations([str(mtpy_data.GRID / "gv100.edi")])
    path = data.station_paths[0]
    original = data.get_station(path).copy(deep=True)
    app = Simpeg1DPanelApp()
    app.set_mt_data(data)
    app._mode_widget.value = mode
    app._on_load_station_clicked()
    assert "Loaded station" in app._status.object, app._status.object
    assert len(app._data_df) > 2

    app._source.selected.indices = [0]
    app._selected_res_error_widget.value = 50.0
    app._selected_phase_error_widget.value = 20.0
    app._on_apply_errors_clicked()
    app._source.selected.indices = [1]
    app._on_mask_selected_clicked()
    app._res_model_error_widget.value = 30.0
    app._phase_model_error_widget.value = 15.0
    expected = app._data_df.loc[
        app._data_df["use"],
        ["frequency", "res", "res_error", "phase", "phase_error"],
    ].copy()
    assert expected.iloc[0]["res_error"] >= abs(expected.iloc[0]["res"]) * 0.5
    assert expected.iloc[0]["phase_error"] >= 20.0
    assert (expected["res_error"] / abs(expected["res"]) >= 0.3 - 1e-12).all()
    assert (expected["phase_error"] >= 15.0).all()

    captured = {}

    def run_stub(sim, **kwargs):
        captured["data"] = sim._sub_df.copy()
        captured["mode"] = sim.mode
        sim.output_dict = {
            1: {
                "phi_d": 1.0,
                "phi_m": 1.0,
                "beta": 1.0,
                "dpred": sim.data.copy(),
                "m": np.log(np.ones(sim.n_layers + 1) / 100.0),
            }
        }

    monkeypatch.setattr(Simpeg1D, "run_fixed_layer_inversion", run_stub)
    app._on_run_clicked()

    assert "Inversion complete" in app._status.object, app._status.object
    assert captured["mode"] == {"xy": "te", "yx": "tm", "det": "det"}[mode]
    pd.testing.assert_frame_equal(captured["data"], expected)
    assert app._fitting_plot.object is not None
    assert app._iteration_widget.value == 1
    xr.testing.assert_identical(data.get_station(path).copy(deep=True), original)


@pytest.mark.plotting
@pytest.mark.parametrize("fails", [False, True])
def test_run_button_shows_running_until_inversion_finishes(
    sample_station_df, patch_fake_simpeg, monkeypatch, fails
):
    from mtpy.imaging.bokeh_plots.panel_simpeg1d_app import Simpeg1D

    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    doc = SimpleNamespace(add_next_tick_callback=MagicMock())
    monkeypatch.setattr(type(panel.state), "curdoc", property(lambda self: doc))
    original_run = Simpeg1D.run_fixed_layer_inversion

    def run_stub(sim, **kwargs):
        assert app._run_button.button_type == "danger"
        assert app._run_button.disabled
        assert app._run_button.name == "Running Inversion..."
        if fails:
            raise RuntimeError("inversion failed")
        original_run(sim, **kwargs)

    monkeypatch.setattr(Simpeg1D, "run_fixed_layer_inversion", run_stub)
    app._on_run_clicked()

    assert app._run_button.button_type == "danger"
    assert app._run_button.disabled
    assert app._run_button.name == "Running Inversion..."
    assert "Running" in app._status.object
    assert app._simpeg is None
    doc.add_next_tick_callback.assert_called_once()
    app._on_run_clicked()
    doc.add_next_tick_callback.assert_called_once()

    callback = doc.add_next_tick_callback.call_args.args[0]
    callback()
    assert app._run_button.button_type == "success"
    assert not app._run_button.disabled
    assert app._run_button.name == "Run Inversion"
    assert ("inversion failed" if fails else "Inversion complete") in app._status.object


@pytest.mark.plotting
def test_run_clicked_updates_output_with_mocked_inversion(
    sample_station_df, patch_fake_simpeg
):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    app._on_run_clicked()

    assert "Inversion complete" in app._output.object
    assert app._simpeg is not None


@pytest.mark.plotting
def test_fitting_plot_selects_iteration_and_updates_both_plots(
    sample_station_df, patch_fake_simpeg
):
    from bokeh.models import Span, TapTool

    app = Simpeg1DPanelApp()
    app.view.get_root()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._on_run_clicked()

    assert app._iteration_widget.options == [2, 7, 11]
    assert app._iteration_widget.value == 11
    assert app._fitting_source.selected.indices == [2]
    assert list(app._fitting_source.data["label"]) == ["2", "7", "11"]
    assert list(app._fitting_source.data["phi_m"]) == [4.0, 9.0, 13.0]
    assert list(app._fitting_source.data["phi_d"]) == [3.0, 8.0, 12.0]
    target = app._fitting_plot.object.select_one(Span)
    assert target.location == 2 * len(app._simpeg._sub_df)
    tap = app._fitting_plot.object.select_one(TapTool)
    assert tap.renderers[0].data_source is app._fitting_source
    assert "Target misfit: `8`" in app._output.object

    app._source.selected.indices = [1]
    app._fitting_source.selected.indices = [0]
    assert app._iteration_widget.value == 2
    assert app._source.selected.indices == [1]
    expected = app._simpeg.output_dict[2]
    res_fig, phase_fig = app._response_plot.object.children
    np.testing.assert_allclose(
        res_fig.renderers[-1].data_source.data["y"], expected["dpred"][::2]
    )
    np.testing.assert_allclose(
        phase_fig.renderers[-1].data_source.data["y"], expected["dpred"][1::2]
    )
    model_data = app._model_plot.object.renderers[0].data_source.data
    rho = 1.0 / np.exp(expected["m"][::-1])
    np.testing.assert_allclose(model_data["x"], np.repeat(rho, 2)[:-1])
    np.testing.assert_allclose(model_data["y"], np.repeat(app._simpeg._plot_z, 2)[1:])

    app._iteration_widget.value = 7
    assert app._fitting_source.selected.indices == [1]
    np.testing.assert_allclose(
        app._response_plot.object.children[0].renderers[-1].data_source.data["y"],
        app._simpeg.output_dict[7]["dpred"][::2],
    )


@pytest.mark.plotting
def test_fitting_plot_handles_zero_and_nonfinite_misfits(
    sample_station_df, patch_fake_simpeg
):
    from bokeh.models import LinearScale

    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._on_run_clicked()
    app._simpeg.output_dict[2]["phi_m"] = 0.0
    app._simpeg.output_dict[7]["phi_d"] = np.nan

    fig = app._build_fitting_figure()
    assert isinstance(fig.x_scale, LinearScale)
    assert "non-finite" in app._fitting_notice.object
    app._iteration_widget.value = 7
    assert app._fitting_source.selected.indices == [1]
    assert app._model_plot.object.title.text.endswith("iteration 7)")


@pytest.mark.plotting
def test_fitting_results_clear_when_data_changes(sample_station_df, patch_fake_simpeg):
    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(sample_station_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()
    app._on_run_clicked()
    app._source.selected.indices = [0]
    app._on_mask_selected_clicked()
    assert app._simpeg is None
    assert app._fitting_plot.object is None
    assert app._iteration_widget.value is None
    assert app._iteration_widget.disabled
    assert not app._fitting_source.data["iteration"]


@pytest.mark.plotting
def test_load_station_sanitizes_none_error_values(sample_station_df, monkeypatch):
    # Simulate legacy/object-dtype error values from station files.
    bad_df = sample_station_df.copy()
    bad_df.loc[0, "res_xy_error"] = None

    captured = {}

    class InspectSimpeg1D:
        def __init__(self, mt_dataframe, mode, **kwargs):
            captured["dtype"] = mt_dataframe["res_xy_error"].dtype
            captured["first"] = mt_dataframe["res_xy_error"].iloc[0]
            self._sub_df = pd.DataFrame(
                {
                    "frequency": mt_dataframe["frequency"].to_numpy(dtype=float),
                    "res": mt_dataframe["res_xy"].to_numpy(dtype=float),
                    "res_error": pd.to_numeric(
                        mt_dataframe["res_xy_error"], errors="coerce"
                    ).to_numpy(dtype=float),
                    "phase": mt_dataframe["phase_xy"].to_numpy(dtype=float),
                    "phase_error": mt_dataframe["phase_xy_error"].to_numpy(dtype=float),
                }
            )
            self.output_dict = {}

    monkeypatch.setattr(
        "mtpy.imaging.bokeh_plots.panel_simpeg1d_app.Simpeg1D",
        InspectSimpeg1D,
    )

    app = Simpeg1DPanelApp()
    app.set_mt_data(_mock_mt_data(bad_df))
    app._mode_widget.value = "xy"
    app._on_load_station_clicked()

    assert captured["dtype"] != object
    assert np.isnan(captured["first"])
    assert "Loaded station" in app._status.object
