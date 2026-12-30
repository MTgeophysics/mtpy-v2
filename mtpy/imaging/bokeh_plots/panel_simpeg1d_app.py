"""Panel app for interactive Simpeg1D setup, editing, and inversion.

The response plot edits a mode-specific copy of the inversion data. Select
points on either plot to mask or unmask them, or to apply error floors; these
edits do not modify the station in MTData. Changing the station or mode
requires loading it before running another inversion.
After inversion, click an iteration on the fitting plot or use the iteration
selector to update the response, resistivity model plots, and editable copy.
The editable copy can be perturbed independently of the saved inversion and
original forward model; selecting another iteration resets the copy.
Depth-model grid colors use a logarithmic resistivity scale from yellow at
0.1 ohm-m to purple at 10,000 ohm-m, clamped outside that range.
The draggable layered model is an independent forward-modeling tool; it does
not change the inversion's starting model. New forward models have
logarithmically spaced interfaces between adjustable first and maximum depths
(default 0.1 km and 100 km). A two-layer model has its only interface at the
maximum depth; a one-layer model is a half-space.
"""

from __future__ import annotations

import traceback
from typing import Any

import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.layouts import column
from bokeh.models import (
    ColumnDataSource,
    CustomJS,
    GlyphRenderer,
    HoverTool,
    LogColorMapper,
    PointDrawTool,
    Range1d,
    Span,
    TapTool,
    Whisker,
)
from bokeh.palettes import Plasma256
from bokeh.plotting import figure

from mtpy.modeling.simpeg.recipes.inversion_1d import Simpeg1D


_MODE_MAP: dict[str, str] = {
    "xy": "te",
    "yx": "tm",
    "det": "det",
}


def _add_resistivity_grid(fig) -> None:
    palette = tuple(reversed(Plasma256))
    mapper = LogColorMapper(
        palette=palette,
        low=0.1,
        high=10000,
        low_color=palette[0],
        high_color=palette[-1],
    )
    ticks = [0.1, 1, 10, 100, 1000, 10000]
    source = ColumnDataSource(
        data={
            "x": ticks,
            "y0": [fig.y_range.start] * len(ticks),
            "y1": [fig.y_range.end] * len(ticks),
        },
        syncable=False,
        name="resistivity_grid",
    )
    fig.xgrid.grid_line_color = None
    fig.segment(
        x0="x",
        x1="x",
        y0="y0",
        y1="y1",
        source=source,
        line_color={"field": "x", "transform": mapper},
        line_alpha=0.8,
        level="underlay",
    )
    update = CustomJS(
        args={
            "source": source,
            "ticker": fig.xaxis[0].ticker,
            "x_range": fig.x_range,
            "y_range": fig.y_range,
        },
        code="""
            const low = Math.min(x_range.start, x_range.end);
            const high = Math.max(x_range.start, x_range.end);
            const ticks = low > 0 && Number.isFinite(high)
                ? ticker.get_ticks(low, high, x_range, y_range.min).major
                : [];
            source.data = {
                x: ticks,
                y0: ticks.map(() => y_range.start),
                y1: ticks.map(() => y_range.end),
            };
        """,
    )
    for axis_range in (fig.x_range, fig.y_range):
        axis_range.js_on_change("start", update)
        axis_range.js_on_change("end", update)


def _layered_forward_response(frequencies, resistivity, interfaces):
    """Compute a top-down layered model using SimPEG's bottom-up ordering."""
    from simpeg import maps
    from simpeg.electromagnetics import natural_source as nsem

    frequencies = np.asarray(frequencies, dtype=float)
    resistivity = np.asarray(resistivity, dtype=float)
    interfaces = np.asarray(interfaces, dtype=float)
    if (
        frequencies.ndim != 1
        or not frequencies.size
        or not np.isfinite(frequencies).all()
        or (frequencies <= 0).any()
        or resistivity.ndim != 1
        or not resistivity.size
        or not np.isfinite(resistivity).all()
        or (resistivity <= 0).any()
        or interfaces.ndim != 1
        or interfaces.size != resistivity.size - 1
        or not np.isfinite(interfaces).all()
        or (np.diff(np.r_[0.0, interfaces]) <= 0).any()
    ):
        raise ValueError(
            "Frequencies and resistivities must be positive and finite; "
            "interface depths must be finite, positive, and strictly increasing."
        )

    receivers = [
        nsem.receivers.Impedance([[]], component="rho", orientation="yx"),
        nsem.receivers.Impedance([[]], component="phase", orientation="yx"),
    ]
    survey = nsem.survey.Survey(
        [nsem.sources.Planewave(receivers, freq) for freq in frequencies]
    )
    simulation = nsem.simulation_1d.Simulation1DRecursive(
        survey=survey,
        sigmaMap=maps.ExpMap(nP=len(resistivity)),
        thicknesses=np.diff(np.r_[0.0, interfaces])[::-1],
    )
    # Complex tanh in SimPEG saturates for thick layers but can report overflow.
    with np.errstate(over="ignore"):
        predicted = simulation.dpred(np.log(1.0 / resistivity[::-1])).reshape(-1, 2)
    if not np.isfinite(predicted).all() or (predicted[:, 0] <= 0).any():
        raise ValueError("Forward modeling produced invalid response values.")
    return predicted


class _ModeDataAdapter:
    """Keep inversion-only edits aligned with Simpeg1D's filtered mode data."""

    def __init__(
        self, station_df: pd.DataFrame, mode: str, res_floor: float, phase_floor: float
    ) -> None:
        self.station_df = station_df.copy(deep=True).reset_index(drop=True)
        self.mode = mode
        self._edits = pd.DataFrame(
            {
                "use": True,
                "res_floor": 0.0,
                "phase_floor": 0.0,
            },
            index=self.station_df.index,
        )
        self.data = pd.DataFrame()
        self.set_floors(res_floor, phase_floor)

    @staticmethod
    def _validate_floors(res_floor: float, phase_floor: float) -> None:
        if (
            not np.isfinite([res_floor, phase_floor]).all()
            or min(res_floor, phase_floor) < 0
        ):
            raise ValueError("Error floors must be finite and non-negative.")

    def set_floors(self, res_floor: float, phase_floor: float) -> None:
        self._validate_floors(res_floor, phase_floor)
        sim = Simpeg1D(
            mt_dataframe=self.station_df.copy(deep=True),
            mode=_MODE_MAP[self.mode],
            resistivity_error=res_floor,
            phase_error=phase_floor,
        )
        data = sim._sub_df.copy()
        if not data.index.is_unique or not data.index.isin(self._edits.index).all():
            raise ValueError("Inversion data rows cannot be matched to station data.")
        data["row_id"] = data.index
        data["use"] = self._edits.loc[data.index, "use"].to_numpy()
        data["res_error"] = np.maximum(
            data["res_error"].to_numpy(dtype=float),
            np.abs(data["res"].to_numpy(dtype=float))
            * self._edits.loc[data.index, "res_floor"].to_numpy(dtype=float)
            / 100.0,
        )
        data["phase_error"] = np.maximum(
            data["phase_error"].to_numpy(dtype=float),
            self._edits.loc[data.index, "phase_floor"].to_numpy(dtype=float),
        )
        self.data = data.reset_index(drop=True)

    def set_mask(self, indices: list[int], masked: bool) -> None:
        row_ids = self.data.iloc[indices]["row_id"].to_numpy()
        self._edits.loc[row_ids, "use"] = not masked
        self.data.loc[indices, "use"] = not masked

    def set_selected_floors(
        self, indices: list[int], res_floor: float, phase_floor: float
    ) -> None:
        self._validate_floors(res_floor, phase_floor)
        row_ids = self.data.iloc[indices]["row_id"].to_numpy()
        self._edits.loc[row_ids, "res_floor"] = np.maximum(
            self._edits.loc[row_ids, "res_floor"], res_floor
        )
        self._edits.loc[row_ids, "phase_floor"] = np.maximum(
            self._edits.loc[row_ids, "phase_floor"], phase_floor
        )
        self.data.loc[indices, "res_error"] = np.maximum(
            self.data.loc[indices, "res_error"],
            np.abs(self.data.loc[indices, "res"]) * res_floor / 100.0,
        )
        self.data.loc[indices, "phase_error"] = np.maximum(
            self.data.loc[indices, "phase_error"], phase_floor
        )

    def inversion_data(self) -> pd.DataFrame:
        return self.data.loc[
            self.data["use"],
            ["frequency", "res", "res_error", "phase", "phase_error"],
        ].copy()


class Simpeg1DPanelApp(param.Parameterized):
    """Interactive Panel app for Simpeg1D inversion from an MTData station."""

    sizing_mode = param.Selector(
        default="stretch_width",
        objects=["stretch_width", "fixed", "stretch_both", "stretch_height"],
        doc="Panel sizing mode",
    )

    def __init__(self, mt_data=None, **params: Any) -> None:
        super().__init__(**params)

        self._mt_data = mt_data
        self._simpeg = None
        self._station_df_full = None
        self._adapter = None
        self._loaded_station = None
        self._floor_error = None
        self._data_df = pd.DataFrame(
            columns=["frequency", "res", "res_error", "phase", "phase_error", "use"]
        )
        self._source = ColumnDataSource(data={})
        self._fitting_source = ColumnDataSource(
            data={"iteration": [], "label": [], "phi_m": [], "phi_d": [], "beta": []}
        )
        self._fitting_source.selected.on_change("indices", self._on_fitting_selected)
        self._syncing_iteration = False
        self._manual_resistivity = None
        self._manual_interfaces = None
        self._manual_model_depth = 100000.0
        self._syncing_model = False
        self._manual_model_source = ColumnDataSource(data={"x": [], "y": []})
        self._manual_rho_source = ColumnDataSource(data={"x": [], "y": []})
        self._manual_depth_source = ColumnDataSource(data={"x": [], "y": []})
        self._manual_response_source = ColumnDataSource(
            data={"period": [], "res": [], "phase": []}
        )
        self._inversion_copy_resistivity = None
        self._inversion_copy_interfaces = None
        self._inversion_copy_depth = None
        self._inversion_copy_model_source = ColumnDataSource(data={"x": [], "y": []})
        self._inversion_copy_rho_source = ColumnDataSource(data={"x": [], "y": []})
        self._inversion_copy_depth_source = ColumnDataSource(data={"x": [], "y": []})
        self._inversion_copy_response_source = ColumnDataSource(
            data={"period": [], "res": [], "phase": []}
        )
        self._manual_rho_source.on_change("data", self._on_manual_rho_changed)
        self._manual_depth_source.on_change("data", self._on_manual_depth_changed)
        self._inversion_copy_rho_source.on_change(
            "data", self._on_inversion_copy_rho_changed
        )
        self._inversion_copy_depth_source.on_change(
            "data", self._on_inversion_copy_depth_changed
        )

        self._station_widget = pn.widgets.Select(
            name="Station",
            options=[],
            value=None,
            width=420,
        )
        self._mode_widget = pn.widgets.RadioButtonGroup(
            name="Mode",
            options=["xy", "yx", "det"],
            value="det",
            button_type="default",
        )
        self._load_button = pn.widgets.Button(
            name="Load Station Data",
            button_type="primary",
            width=180,
        )
        self._load_button.on_click(self._on_load_station_clicked)

        self._model_visibility_buttons = {
            "forward": pn.widgets.Toggle(
                name="Forward Model", value=True, button_type="success"
            ),
            "inversion": pn.widgets.Toggle(
                name="Inversion Model", value=True, button_type="success"
            ),
            "editable": pn.widgets.Toggle(
                name="Editable Inversion", value=True, button_type="success"
            ),
        }
        for button in self._model_visibility_buttons.values():
            button.param.watch(self._on_model_visibility_changed, "value")

        self._res_model_error_widget = pn.widgets.FloatInput(
            name="Res error floor (%)",
            value=10.0,
            step=0.5,
            start=0.0,
            width=170,
        )
        self._res_model_error_widget.param.watch(
            lambda *_: self._update_data_errors(), "value"
        )

        self._phase_model_error_widget = pn.widgets.FloatInput(
            name="Phase error floor (deg)",
            value=2.5,
            step=0.1,
            start=0.0,
            width=170,
        )
        self._phase_model_error_widget.param.watch(
            lambda *_: self._update_data_errors(), "value"
        )

        self._selected_res_error_widget = pn.widgets.FloatInput(
            name="Selected res error floor (%)",
            value=10.0,
            step=0.5,
            start=0.0,
            width=180,
        )
        self._selected_phase_error_widget = pn.widgets.FloatInput(
            name="Selected phase error floor (deg)",
            value=2.5,
            step=0.1,
            start=0.0,
            width=190,
        )
        self._apply_error_button = pn.widgets.Button(
            name="Apply Floors to Selected",
            button_type="warning",
            width=220,
        )
        self._apply_error_button.on_click(self._on_apply_errors_clicked)

        self._mask_selected_button = pn.widgets.Button(
            name="Mask Selected",
            button_type="warning",
            width=150,
        )
        self._mask_selected_button.on_click(self._on_mask_selected_clicked)
        self._unmask_selected_button = pn.widgets.Button(
            name="Unmask Selected",
            width=150,
        )
        self._unmask_selected_button.on_click(self._on_unmask_selected_clicked)

        self._n_layers_widget = pn.widgets.IntInput(
            name="N layers",
            value=50,
            step=1,
            start=2,
            end=400,
            width=120,
        )
        self._dz_widget = pn.widgets.FloatInput(
            name="First layer thickness (m)",
            value=5.0,
            step=0.5,
            width=200,
        )
        self._z_factor_widget = pn.widgets.FloatInput(
            name="Layer growth factor",
            value=1.2,
            step=0.05,
            width=170,
        )
        self._rho_initial_widget = pn.widgets.FloatInput(
            name="Starting resistivity (ohm-m)",
            value=100.0,
            step=5.0,
            width=220,
        )
        self._rho_reference_widget = pn.widgets.FloatInput(
            name="Reference resistivity (ohm-m)",
            value=100.0,
            step=5.0,
            width=220,
        )
        self._manual_layers_widget = pn.widgets.IntInput(
            name="Forward model layers (including half-space)",
            value=4,
            start=1,
            end=100,
            width=260,
        )
        self._manual_thickness_widget = pn.widgets.FloatInput(
            name="First interface depth (m)",
            value=100.0,
            start=0.001,
            width=200,
        )
        self._manual_max_depth_widget = pn.widgets.FloatInput(
            name="Model depth (m)",
            value=100000.0,
            start=0.001,
            width=180,
        )
        self._manual_layers_widget.param.watch(self._on_manual_layers_changed, "value")
        self._manual_rho_widget = pn.widgets.FloatInput(
            name="Initial layer resistivity (ohm-m)",
            value=100.0,
            start=0.001,
            width=230,
        )
        self._reset_model_button = pn.widgets.Button(
            name="Create / Reset Forward Model", width=220
        )
        self._reset_model_button.on_click(self._on_reset_model_clicked)

        self._max_iter_widget = pn.widgets.IntInput(
            name="maxIter",
            value=40,
            step=1,
            start=1,
            end=500,
            width=110,
        )
        self._max_iter_cg_widget = pn.widgets.IntInput(
            name="maxIterCG",
            value=30,
            step=1,
            start=1,
            end=500,
            width=110,
        )
        self._alpha_s_widget = pn.widgets.FloatInput(
            name="alpha_s",
            value=1e-10,
            step=1e-10,
            width=120,
        )
        self._alpha_z_widget = pn.widgets.FloatInput(
            name="alpha_z",
            value=1.0,
            step=0.1,
            width=120,
        )
        self._beta0_ratio_widget = pn.widgets.FloatInput(
            name="beta0_ratio",
            value=1.0,
            step=0.1,
            width=130,
        )
        self._cooling_factor_widget = pn.widgets.FloatInput(
            name="coolingFactor",
            value=2.0,
            step=0.1,
            width=130,
        )
        self._cooling_rate_widget = pn.widgets.IntInput(
            name="coolingRate",
            value=1,
            step=1,
            start=1,
            end=50,
            width=120,
        )
        self._chi_factor_widget = pn.widgets.FloatInput(
            name="chi_factor",
            value=1.0,
            step=0.1,
            width=120,
        )
        self._use_irls_widget = pn.widgets.Checkbox(name="use_irls", value=False)
        self._p_s_widget = pn.widgets.FloatInput(
            name="p_s",
            value=2.0,
            step=0.1,
            width=90,
        )
        self._p_z_widget = pn.widgets.FloatInput(
            name="p_z",
            value=2.0,
            step=0.1,
            width=90,
        )

        self._run_button = pn.widgets.Button(
            name="Run Inversion",
            button_type="success",
            width=150,
        )
        self._run_button.on_click(self._on_run_clicked)

        self._status = pn.pane.Markdown(
            "_Load a station to begin 1D modeling._",
            styles={"color": "#555"},
        )
        self._output = pn.pane.Markdown("", styles={"color": "#333"})
        self._iteration_widget = pn.widgets.Select(
            name="Iteration", options=[], value=None, disabled=True, width=160
        )
        self._iteration_widget.param.watch(self._on_iteration_changed, "value")
        self._fitting_notice = pn.pane.Markdown("", styles={"color": "#7a5200"})
        self._fitting_plot = pn.pane.Bokeh(sizing_mode="stretch_width")

        self._response_plot = pn.pane.Bokeh(sizing_mode="stretch_width", min_height=760)
        self._model_plot = pn.pane.Bokeh(
            sizing_mode="stretch_width", min_height=760, max_width=300
        )

        self._refresh_station_options()
        self._station_widget.param.watch(self._on_station_or_mode_changed, "value")
        self._mode_widget.param.watch(self._on_station_or_mode_changed, "value")

    @staticmethod
    def _sanitize_station_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce numeric transfer-function columns to float/NaN.

        Some station files provide missing error values as ``None`` objects.
        Converting these columns to numeric avoids downstream type comparisons
        like ``float < NoneType`` inside Simpeg1D preprocessing.
        """

        clean_df = df.copy()
        numeric_cols = [
            "frequency",
            "res_xy",
            "res_xy_error",
            "phase_xy",
            "phase_xy_error",
            "res_yx",
            "res_yx_error",
            "phase_yx",
            "phase_yx_error",
            "z_xx",
            "z_xx_error",
            "z_xy",
            "z_xy_error",
            "z_yx",
            "z_yx_error",
            "z_yy",
            "z_yy_error",
        ]
        for col in numeric_cols:
            if col in clean_df.columns:
                clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

        return clean_df

    def set_mt_data(self, mt_data) -> None:
        """Set MTData reference and refresh station picker options."""

        self._mt_data = mt_data
        self._invalidate_results()
        self._clear_manual_model()
        self._adapter = None
        self._loaded_station = None
        self._floor_error = None
        self._station_df_full = None
        self._data_df = pd.DataFrame(
            columns=["frequency", "res", "res_error", "phase", "phase_error", "use"]
        )
        self._response_plot.object = None
        self._model_plot.object = None
        self._refresh_station_options()
        if mt_data is None:
            self._status.object = "_Load MT data in the Data tab first._"
            self._status.styles = {"color": "#777"}
        else:
            self._status.object = "_Load a station to begin 1D modeling._"
            self._status.styles = {"color": "#555"}

    def _refresh_station_options(self) -> None:
        if self._mt_data is None:
            self._station_widget.options = []
            self._station_widget.value = None
            return

        paths = list(self._mt_data._iter_station_paths())
        self._station_widget.options = paths
        self._station_widget.value = paths[0] if paths else None

    def _on_station_or_mode_changed(self, _event=None) -> None:
        if self._adapter is not None and (
            self._station_widget.value != self._loaded_station
            or self._mode_widget.value != self._adapter.mode
        ):
            if self._simpeg is not None:
                self._invalidate_results()
                self._clear_manual_model()
                self._refresh_plots()
            self._status.object = (
                "⚠️ Load the selected station and mode before inversion."
            )
            self._status.styles = {"color": "#7a5200"}

    def _update_data_errors(self):
        if self._adapter is None:
            return

        try:
            self._adapter.set_floors(
                float(self._res_model_error_widget.value),
                float(self._phase_model_error_widget.value),
            )
        except (TypeError, ValueError) as exc:
            self._floor_error = str(exc)
            self._status.object = (
                f"❌ Error updating floors: `{type(exc).__name__}: {exc}`"
            )
            self._status.styles = {"color": "#b00020"}
            return
        self._floor_error = None
        self._data_df = self._adapter.data
        self._invalidate_results()
        self._refresh_plots()
        if (
            self._station_widget.value != self._loaded_station
            or self._mode_widget.value != self._adapter.mode
        ):
            self._on_station_or_mode_changed()
        else:
            self._status.object = "✅ Error floors updated."
            self._status.styles = {"color": "#1a6600"}

    def _on_load_station_clicked(self, _event=None) -> None:
        if self._mt_data is None:
            self._status.object = "⚠️ No MTData loaded."
            self._status.styles = {"color": "#7a5200"}
            return

        station_key = self._station_widget.value
        if not station_key:
            self._status.object = "⚠️ Select a station first."
            self._status.styles = {"color": "#7a5200"}
            return

        self._adapter = None
        self._loaded_station = None
        self._station_df_full = None
        self._floor_error = None
        self._data_df = pd.DataFrame(
            columns=["frequency", "res", "res_error", "phase", "phase_error", "use"]
        )
        self._invalidate_results()
        self._refresh_plots()
        try:
            mt_obj = self._mt_data.get_station(station_key, as_mt=True)
            mt_df_full = self._sanitize_station_dataframe(
                mt_obj.to_dataframe().dataframe
            )

            adapter = _ModeDataAdapter(
                mt_df_full,
                self._mode_widget.value,
                float(self._res_model_error_widget.value),
                float(self._phase_model_error_widget.value),
            )
            self._simpeg = None
            self._adapter = adapter
            self._loaded_station = station_key
            self._floor_error = None
            self._station_df_full = adapter.station_df
            self._data_df = adapter.data
            if not self._data_df.empty:
                self._reset_manual_model()
            self._refresh_plots()

            self._output.object = ""
            self._status.object = (
                f"✅ Loaded station `{station_key}` in mode `{self._mode_widget.value}`."
            )
            self._status.styles = {"color": "#1a6600"}
        except Exception as exc:
            self._status.object = (
                f"❌ Error loading station: `{type(exc).__name__}: {exc}`"
            )
            self._status.styles = {"color": "#b00020"}

    def _clear_manual_model(self) -> None:
        self._manual_resistivity = None
        self._manual_interfaces = None
        self._syncing_model = True
        try:
            self._manual_model_source.data = {"x": [], "y": []}
            self._manual_rho_source.data = {"x": [], "y": []}
            self._manual_depth_source.data = {"x": [], "y": []}
            self._manual_response_source.data = {"period": [], "res": [], "phase": []}
        finally:
            self._syncing_model = False

    def _sync_manual_sources(self) -> None:
        self._sync_model_sources(
            self._manual_resistivity,
            self._manual_interfaces,
            self._manual_model_depth,
            self._manual_model_source,
            self._manual_rho_source,
            self._manual_depth_source,
        )

    def _sync_model_sources(
        self, rho, depths, model_depth, model_source, rho_source, depth_source
    ) -> None:
        bottom = max(model_depth, depths[-1] * 1.3) if depths.size else model_depth
        tops = np.r_[0.0, depths]
        bottoms = np.r_[depths, bottom]
        self._syncing_model = True
        try:
            model_source.data = {
                "x": np.repeat(rho, 2),
                "y": np.column_stack((tops, bottoms)).ravel() / 1000.0,
            }
            rho_source.data = {
                "x": rho.copy(),
                "y": (tops + bottoms) / 2000.0,
            }
            depth_source.data = {
                "x": np.sqrt(rho[:-1] * rho[1:]),
                "y": depths / 1000.0,
            }
        finally:
            self._syncing_model = False

    def _forward_response_data(self, rho, depths):
        frequencies = self._data_df["frequency"].to_numpy(dtype=float)
        predicted = _layered_forward_response(frequencies, rho, depths)
        return {
            "period": 1.0 / frequencies,
            "res": predicted[:, 0],
            "phase": np.where(
                predicted[:, 1] < 0, predicted[:, 1] + 180, predicted[:, 1]
            ),
        }

    def _set_manual_model(self, rho, depths, model_depth=None) -> None:
        rho = np.asarray(rho, dtype=float)
        depths = np.asarray(depths, dtype=float)
        response = self._forward_response_data(rho, depths)
        self._manual_resistivity = rho.copy()
        self._manual_interfaces = depths.copy()
        if model_depth is not None:
            self._manual_model_depth = model_depth
        self._manual_response_source.data = response
        self._sync_manual_sources()

    def _sync_inversion_copy_sources(self) -> None:
        self._sync_model_sources(
            self._inversion_copy_resistivity,
            self._inversion_copy_interfaces,
            self._inversion_copy_depth,
            self._inversion_copy_model_source,
            self._inversion_copy_rho_source,
            self._inversion_copy_depth_source,
        )

    def _set_inversion_copy(self, rho, depths, model_depth=None) -> None:
        rho = np.asarray(rho, dtype=float)
        depths = np.asarray(depths, dtype=float)
        response = self._forward_response_data(rho, depths)
        self._inversion_copy_resistivity = rho.copy()
        self._inversion_copy_interfaces = depths.copy()
        if model_depth is not None:
            self._inversion_copy_depth = model_depth
        self._inversion_copy_response_source.data = response
        self._sync_inversion_copy_sources()

    def _copy_inversion_iteration(self, iteration) -> None:
        model_m = self._simpeg.output_dict[iteration]["m"]
        depths = np.asarray(self._simpeg._plot_z, dtype=float) * 1000.0
        if len(model_m) != len(depths):
            raise ValueError("Model and depth arrays must have the same length.")
        self._set_inversion_copy(1.0 / np.exp(model_m[::-1]), depths[1:], depths[-1])

    def _clear_inversion_copy(self) -> None:
        self._inversion_copy_resistivity = None
        self._inversion_copy_interfaces = None
        self._inversion_copy_depth = None
        self._syncing_model = True
        try:
            self._inversion_copy_model_source.data = {"x": [], "y": []}
            self._inversion_copy_rho_source.data = {"x": [], "y": []}
            self._inversion_copy_depth_source.data = {"x": [], "y": []}
            self._inversion_copy_response_source.data = {
                "period": [],
                "res": [],
                "phase": [],
            }
        finally:
            self._syncing_model = False

    def _reset_manual_model(self) -> None:
        n_layers = int(self._manual_layers_widget.value)
        rho = float(self._manual_rho_widget.value)
        model_depth = float(self._manual_max_depth_widget.value)
        if n_layers < 1:
            raise ValueError("Layer count must be positive.")
        if not np.isfinite(model_depth) or model_depth <= 0:
            raise ValueError("Model depth must be positive and finite.")
        if n_layers == 1:
            interfaces = np.array([], dtype=float)
        elif n_layers == 2:
            interfaces = np.array([model_depth])
        else:
            first_depth = float(self._manual_thickness_widget.value)
            if not np.isfinite(first_depth) or not 0 < first_depth < model_depth:
                raise ValueError(
                    "First interface depth must be positive and less than model depth."
                )
            interfaces = np.logspace(
                np.log10(first_depth), np.log10(model_depth), n_layers - 1
            )
        self._set_manual_model(np.full(n_layers, rho), interfaces, model_depth)

    def _on_manual_layers_changed(self, event) -> None:
        self._manual_thickness_widget.disabled = event.new is None or event.new < 3

    def _on_reset_model_clicked(self, _event=None) -> None:
        if self._adapter is None or self._data_df.empty:
            self._status.object = (
                "⚠️ Load station data before creating a forward model."
            )
            self._status.styles = {"color": "#7a5200"}
            return
        if (
            self._station_widget.value != self._loaded_station
            or self._mode_widget.value != self._adapter.mode
        ):
            self._on_station_or_mode_changed()
            return
        try:
            selected_points = list(self._source.selected.indices)
            self._reset_manual_model()
            self._refresh_plots()
            self._source.selected.indices = selected_points
        except Exception as exc:
            self._status.object = (
                f"❌ Forward model error: `{type(exc).__name__}: {exc}`"
            )
            self._status.styles = {"color": "#b00020"}
            return
        self._status.object = "✅ Forward model created."
        self._status.styles = {"color": "#1a6600"}

    def _on_manual_rho_changed(self, _attr, _old, data) -> None:
        if not self._syncing_model and self._manual_resistivity is not None:
            self._apply_manual_edit(data["x"], self._manual_interfaces)

    def _on_manual_depth_changed(self, _attr, _old, data) -> None:
        if not self._syncing_model and self._manual_interfaces is not None:
            self._apply_manual_edit(
                self._manual_resistivity, np.asarray(data["y"]) * 1000.0
            )

    def _apply_manual_edit(self, rho, depths) -> None:
        if (
            self._station_widget.value != self._loaded_station
            or self._mode_widget.value != self._adapter.mode
        ):
            self._sync_manual_sources()
            self._on_station_or_mode_changed()
            return
        try:
            self._set_manual_model(rho, depths)
        except Exception as exc:
            self._sync_manual_sources()
            self._status.object = (
                f"❌ Forward model error: `{type(exc).__name__}: {exc}`"
            )
            self._status.styles = {"color": "#b00020"}
            return
        self._status.object = "✅ Forward response updated."
        self._status.styles = {"color": "#1a6600"}

    def _on_inversion_copy_rho_changed(self, _attr, _old, data) -> None:
        if not self._syncing_model and self._inversion_copy_resistivity is not None:
            self._apply_inversion_copy_edit(data["x"], self._inversion_copy_interfaces)

    def _on_inversion_copy_depth_changed(self, _attr, _old, data) -> None:
        if not self._syncing_model and self._inversion_copy_interfaces is not None:
            self._apply_inversion_copy_edit(
                self._inversion_copy_resistivity, np.asarray(data["y"]) * 1000.0
            )

    def _apply_inversion_copy_edit(self, rho, depths) -> None:
        if (
            self._station_widget.value != self._loaded_station
            or self._mode_widget.value != self._adapter.mode
        ):
            self._sync_inversion_copy_sources()
            self._on_station_or_mode_changed()
            return
        try:
            self._set_inversion_copy(rho, depths)
        except Exception as exc:
            self._sync_inversion_copy_sources()
            self._status.object = (
                f"❌ Editable inversion model error: `{type(exc).__name__}: {exc}`"
            )
            self._status.styles = {"color": "#b00020"}
            return
        self._status.object = "✅ Editable inversion response updated."
        self._status.styles = {"color": "#1a6600"}

    def _invalidate_results(self) -> None:
        self._simpeg = None
        self._clear_inversion_copy()
        self._output.object = ""
        self._fitting_plot.object = None
        self._fitting_notice.object = ""
        self._syncing_iteration = True
        try:
            self._iteration_widget.options = []
            self._iteration_widget.value = None
            self._iteration_widget.disabled = True
            self._fitting_source.selected.indices = []
            self._fitting_source.data = {
                "iteration": [],
                "label": [],
                "phi_m": [],
                "phi_d": [],
                "beta": [],
            }
        finally:
            self._syncing_iteration = False

    def _on_fitting_selected(self, _attr, _old, indices) -> None:
        if self._syncing_iteration or self._simpeg is None:
            return
        iterations = self._fitting_source.data["iteration"]
        if indices:
            self._iteration_widget.value = iterations[indices[-1]]
        elif self._iteration_widget.value in iterations:
            self._syncing_iteration = True
            try:
                self._fitting_source.selected.indices = [
                    iterations.index(self._iteration_widget.value)
                ]
            finally:
                self._syncing_iteration = False

    def _on_iteration_changed(self, event) -> None:
        if self._syncing_iteration or self._simpeg is None or event.new is None:
            return
        iterations = self._fitting_source.data["iteration"]
        if event.new not in iterations:
            raise ValueError(f"Unknown inversion iteration: {event.new}")
        self._syncing_iteration = True
        try:
            self._fitting_source.selected.indices = [iterations.index(event.new)]
        finally:
            self._syncing_iteration = False
        selected_points = list(self._source.selected.indices)
        try:
            self._copy_inversion_iteration(event.new)
        except Exception as exc:
            self._clear_inversion_copy()
            self._status.object = (
                f"⚠️ Editable copy of iteration `{event.new}` could not be created: "
                f"`{type(exc).__name__}: {exc}`"
            )
            self._status.styles = {"color": "#7a5200"}
        else:
            self._status.object = f"✅ Editable copy updated to iteration `{event.new}`."
            self._status.styles = {"color": "#1a6600"}
        self._refresh_plots()
        self._source.selected.indices = selected_points

    def _build_fitting_figure(self):
        iterations = sorted(self._simpeg.output_dict)
        results = self._simpeg.output_dict
        phi_m = np.asarray([results[i]["phi_m"] for i in iterations], dtype=float)
        phi_d = np.asarray([results[i]["phi_d"] for i in iterations], dtype=float)
        beta = np.asarray([results[i]["beta"] for i in iterations], dtype=float)
        self._fitting_source.data = {
            "iteration": iterations,
            "label": [str(i) for i in iterations],
            "phi_m": phi_m,
            "phi_d": phi_d,
            "beta": beta,
        }

        finite_m = phi_m[np.isfinite(phi_m)]
        finite_d = phi_d[np.isfinite(phi_d)]
        fig = figure(
            title="Model fitting",
            x_axis_type="log" if finite_m.size and (finite_m > 0).all() else "linear",
            y_axis_type="log" if finite_d.size and (finite_d > 0).all() else "linear",
            tools="pan,wheel_zoom,box_zoom,reset,save",
            active_scroll="wheel_zoom",
            height=500,
            width=600,
        )
        fig.line(
            "phi_m",
            "phi_d",
            source=self._fitting_source,
            color="red",
            line_dash="dotted",
        )
        points = fig.scatter(
            "phi_m",
            "phi_d",
            source=self._fitting_source,
            size=28,
            fill_color="white",
            line_color="red",
            line_width=2,
            selection_fill_color="#ffe680",
            selection_line_color="red",
            nonselection_fill_color="white",
            nonselection_line_color="red",
            nonselection_fill_alpha=1.0,
            nonselection_line_alpha=1.0,
        )
        fig.text(
            "phi_m",
            "phi_d",
            text="label",
            source=self._fitting_source,
            text_align="center",
            text_baseline="middle",
            text_font_size="10pt",
        )
        tap = TapTool(renderers=[points])
        fig.add_tools(
            tap,
            HoverTool(
                renderers=[points],
                tooltips=[
                    ("Iteration", "@iteration"),
                    ("Model misfit", "@phi_m{0.000}"),
                    ("Data misfit", "@phi_d{0.000}"),
                    ("Beta", "@beta{0.000e}"),
                ],
            ),
        )
        fig.toolbar.active_tap = tap
        fig.add_layout(
            Span(
                location=2 * len(self._simpeg._sub_df),
                dimension="width",
                line_dash="dashed",
                line_color="#325ea8",
            )
        )
        fig.xaxis.axis_label = "Model misfit (phi_m)"
        fig.yaxis.axis_label = "Data misfit (phi_d)"
        if not (np.isfinite(phi_m) & np.isfinite(phi_d)).all():
            self._fitting_notice.object = (
                "⚠️ Iterations with non-finite misfits are not visible on the "
                "fitting plot; select them using the iteration selector."
            )
        return fig

    def _set_selected_mask(self, masked: bool) -> None:
        if self._adapter is None or self._data_df.empty:
            return

        selected = list(self._source.selected.indices)
        if not selected:
            self._status.object = "⚠️ Select one or more points first."
            self._status.styles = {"color": "#7a5200"}
            return

        self._adapter.set_mask(selected, masked)
        self._invalidate_results()
        self._refresh_plots()
        action = "Masked" if masked else "Unmasked"
        self._status.object = f"✅ {action} {len(selected)} point(s)."
        self._status.styles = {"color": "#1a6600"}

    def _on_mask_selected_clicked(self, _event=None) -> None:
        self._set_selected_mask(True)

    def _on_unmask_selected_clicked(self, _event=None) -> None:
        self._set_selected_mask(False)

    def _on_apply_errors_clicked(self, _event=None) -> None:
        if self._adapter is None or self._data_df.empty:
            return

        selected = list(self._source.selected.indices)
        if not selected:
            self._status.object = "⚠️ Select one or more points first."
            self._status.styles = {"color": "#7a5200"}
            return

        try:
            res_pct = float(self._selected_res_error_widget.value)
            phase_abs = float(self._selected_phase_error_widget.value)
            self._adapter.set_selected_floors(selected, res_pct, phase_abs)
        except (TypeError, ValueError) as exc:
            self._status.object = f"❌ Error updating selected floors: `{exc}`"
            self._status.styles = {"color": "#b00020"}
            return
        self._invalidate_results()
        self._refresh_plots()
        self._status.object = (
            f"✅ Updated error bars for {len(selected)} selected point(s)."
        )
        self._status.styles = {"color": "#1a6600"}

    def _build_response_figure(self):
        if self._data_df is None or self._data_df.empty:
            self._source = ColumnDataSource(data={})
            return None

        plot_df = self._data_df.copy()
        plot_df["point_color"] = np.where(plot_df["use"], "#325ea8", "#999999")
        plot_df["phase_color"] = np.where(plot_df["use"], "#b24b3f", "#999999")
        plot_df["period"] = 1.0 / plot_df["frequency"].astype(float)
        plot_df["phase_plot"] = np.where(
            plot_df["phase"] < 0, plot_df["phase"] + 180.0, plot_df["phase"]
        )
        plot_df["res_upper"] = plot_df["res"] + plot_df["res_error"]
        plot_df["res_lower"] = np.clip(
            plot_df["res"] - plot_df["res_error"], 1e-12, None
        )
        plot_df["phase_upper"] = plot_df["phase_plot"] + plot_df["phase_error"]
        plot_df["phase_lower"] = plot_df["phase_plot"] - plot_df["phase_error"]

        self._source = ColumnDataSource(plot_df)

        res_fig = figure(
            title=f"Apparent Resistivity ({self._adapter.mode})",
            x_axis_type="log",
            y_axis_type="log",
            tools="pan,wheel_zoom,box_zoom,reset,save,tap,box_select,lasso_select",
            active_scroll="wheel_zoom",
            height=380,
            width=1000,
            # sizing_mode="stretch_width",
        )
        res_fig.scatter(
            "period", "res", source=self._source, size=7, color="point_color"
        )

        res_whisker = Whisker(
            source=self._source,
            base="period",
            upper="res_upper",
            lower="res_lower",
            line_color="#325ea8",
        )
        res_fig.add_layout(res_whisker)
        res_fig.yaxis.axis_label = "Resistivity (ohm-m)"

        phase_fig = figure(
            title="Phase",
            x_axis_type="log",
            tools="pan,wheel_zoom,box_zoom,reset,save,tap,box_select,lasso_select",
            active_scroll="wheel_zoom",
            x_range=res_fig.x_range,
            height=340,
            width=1000,
            # sizing_mode="stretch_width",
        )
        phase_fig.scatter(
            "period", "phase_plot", source=self._source, size=7, color="phase_color"
        )
        phase_whisker = Whisker(
            source=self._source,
            base="period",
            upper="phase_upper",
            lower="phase_lower",
            line_color="#b24b3f",
        )
        phase_fig.add_layout(phase_whisker)
        phase_fig.yaxis.axis_label = "Phase (deg)"
        phase_fig.xaxis.axis_label = "Period (s)"

        if self._manual_resistivity is not None:
            res_fig.line(
                "period",
                "res",
                source=self._manual_response_source,
                color="#1682a5",
                line_width=2,
                line_dash="dashed",
                legend_label="Forward model",
                name="forward",
            )
            phase_fig.line(
                "period",
                "phase",
                source=self._manual_response_source,
                color="#1682a5",
                line_width=2,
                line_dash="dashed",
                legend_label="Forward model",
                name="forward",
            )

        if self._inversion_copy_resistivity is not None:
            res_fig.line(
                "period",
                "res",
                source=self._inversion_copy_response_source,
                color="#9b3d9b",
                line_width=2,
                line_dash="dashed",
                legend_label="Editable inversion copy",
                name="editable",
            )
            phase_fig.line(
                "period",
                "phase",
                source=self._inversion_copy_response_source,
                color="#9b3d9b",
                line_width=2,
                line_dash="dashed",
                legend_label="Editable inversion copy",
                name="editable",
            )

        if self._simpeg is not None and self._simpeg.output_dict:
            iteration = self._iteration_widget.value
            dpred = self._simpeg.output_dict[iteration]["dpred"].reshape((-1, 2))
            p = self._simpeg.periods.to_numpy(dtype=float)
            phase_model = self._simpeg._phase_for_plotting(dpred[:, 1])
            res_fig.line(
                p,
                dpred[:, 0],
                color="#1f7a1f",
                line_width=2,
                legend_label="Inversion",
                name="inversion",
            )
            phase_fig.line(
                p,
                phase_model,
                color="#1f7a1f",
                line_width=2,
                legend_label="Inversion",
                name="inversion",
            )

        return column(res_fig, phase_fig, sizing_mode="stretch_width")

    def _build_model_figure(self):
        has_inversion = self._simpeg is not None and bool(self._simpeg.output_dict)
        if not has_inversion and self._manual_resistivity is None:
            return None

        max_depth = 0.0
        if has_inversion:
            model_m = self._simpeg.output_dict[self._iteration_widget.value]["m"]
            rho = 1.0 / np.exp(model_m[::-1])
            z = self._simpeg._plot_z
            if len(rho) != len(z):
                raise ValueError("Model and depth arrays must have the same length.")
            max_depth = max(max_depth, float(np.max(z)))
        if self._manual_resistivity is not None:
            max_depth = max(max_depth, float(self._manual_model_source.data["y"][-1]))
        if self._inversion_copy_resistivity is not None:
            max_depth = max(
                max_depth, float(self._inversion_copy_model_source.data["y"][-1])
            )
        fig = figure(
            title=(
                f"Resistivity model (iteration {self._iteration_widget.value})"
                if has_inversion
                else "Forward resistivity model"
            ),
            x_axis_type="log",
            y_axis_type="linear",
            x_range=Range1d(0.1, 10000),
            y_range=Range1d(max_depth * 1.05, 0),
            tools="pan,wheel_zoom,box_zoom,reset,save",
            active_scroll="wheel_zoom",
            height=720,
            width=300,
            # sizing_mode="stretch_width",
        )
        if has_inversion:
            fig.line(
                np.repeat(rho, 2)[:-1],
                np.repeat(z, 2)[1:],
                line_width=2,
                color="#111111",
                legend_label="Inversion",
                name="inversion",
            )
        drag_renderers = []
        if self._manual_resistivity is not None:
            fig.line(
                "x",
                "y",
                source=self._manual_model_source,
                line_width=2,
                color="#1682a5",
                line_dash="dashed",
                legend_label="Forward model",
                name="forward",
            )
            rho_points = fig.scatter(
                "x",
                "y",
                source=self._manual_rho_source,
                size=10,
                hit_dilation=2,
                marker="circle",
                color="#1682a5",
                name="forward",
                tags=["model_handle"],
            )
            depth_points = fig.scatter(
                "x",
                "y",
                source=self._manual_depth_source,
                size=11,
                hit_dilation=4,
                marker="diamond",
                color="#e18320",
                name="forward",
                tags=["model_handle"],
            )
            drag_renderers.extend([rho_points, depth_points])
            fig.add_tools(
                HoverTool(
                    renderers=[rho_points],
                    tooltips=[("Layer resistivity (ohm-m)", "@x{0.00}")],
                ),
                HoverTool(
                    renderers=[depth_points],
                    tooltips=[("Interface depth (km)", "@y{0.000}")],
                ),
            )
        if self._inversion_copy_resistivity is not None:
            fig.line(
                "x",
                "y",
                source=self._inversion_copy_model_source,
                line_width=2,
                color="#9b3d9b",
                line_dash="dashed",
                legend_label="Editable inversion copy",
                name="editable",
            )
            rho_points = fig.scatter(
                "x",
                "y",
                source=self._inversion_copy_rho_source,
                size=10,
                hit_dilation=2,
                marker="square",
                color="#9b3d9b",
                name="editable",
                tags=["model_handle"],
            )
            depth_points = fig.scatter(
                "x",
                "y",
                source=self._inversion_copy_depth_source,
                size=11,
                hit_dilation=4,
                marker="inverted_triangle",
                color="#9b3d9b",
                name="editable",
                tags=["model_handle"],
            )
            drag_renderers.extend([rho_points, depth_points])
            fig.add_tools(
                HoverTool(
                    renderers=[rho_points],
                    tooltips=[("Editable inversion resistivity (ohm-m)", "@x{0.00}")],
                ),
                HoverTool(
                    renderers=[depth_points],
                    tooltips=[("Editable inversion interface (km)", "@y{0.000}")],
                ),
            )
        if drag_renderers:
            drag = PointDrawTool(renderers=drag_renderers, add=False)
            fig.add_tools(drag)
            fig.toolbar.active_drag = drag
        _add_resistivity_grid(fig)
        fig.legend.location = "bottom_left"
        fig.xaxis.axis_label = "Resistivity (ohm-m)"
        fig.yaxis.axis_label = "Depth (km)"
        return fig

    def _on_model_visibility_changed(self, event) -> None:
        event.obj.button_type = "success" if event.new else "default"
        self._apply_model_visibility()

    def _apply_model_visibility(self) -> None:
        plots = []
        if self._model_plot.object is not None:
            plots.append(self._model_plot.object)
        if self._response_plot.object is not None:
            plots.extend(self._response_plot.object.children)

        for plot in plots:
            handles = []
            for renderer in plot.renderers:
                if not isinstance(renderer, GlyphRenderer):
                    continue
                button = self._model_visibility_buttons.get(renderer.name)
                if button is None:
                    continue
                renderer.visible = button.value
                if "model_handle" in renderer.glyph.tags:
                    if button.value:
                        handles.append(renderer)
                    else:
                        renderer.data_source.selected.indices = []
            for legend in plot.legend:
                for item in legend.items:
                    if item.renderers:
                        button = self._model_visibility_buttons.get(
                            item.renderers[0].name
                        )
                        if button is not None:
                            item.visible = button.value
            for tool in plot.select({"type": PointDrawTool}):
                tool.renderers = handles

    def _refresh_plots(self) -> None:
        response_layout = self._build_response_figure()
        model_fig = self._build_model_figure()

        self._response_plot.object = response_layout
        self._model_plot.object = model_fig
        self._apply_model_visibility()

    def _on_run_clicked(self, _event=None) -> None:
        if self._run_button.disabled:
            return

        if self._adapter is None or self._station_df_full is None:
            self._status.object = "⚠️ Load station data before running inversion."
            self._status.styles = {"color": "#7a5200"}
            return

        if (
            self._station_widget.value != self._loaded_station
            or self._mode_widget.value != self._adapter.mode
        ):
            self._status.object = (
                "⚠️ Load the selected station and mode before inversion."
            )
            self._status.styles = {"color": "#7a5200"}
            return

        if self._floor_error is not None:
            self._status.object = f"❌ Invalid error floors: `{self._floor_error}`"
            self._status.styles = {"color": "#b00020"}
            return

        if self._data_df is None or self._data_df.empty:
            self._status.object = "⚠️ No data points available for inversion."
            self._status.styles = {"color": "#7a5200"}
            return

        self._run_button.button_type = "danger"
        self._run_button.name = "Running Inversion..."
        self._run_button.disabled = True
        self._status.object = "⏳ Running Simpeg1D inversion..."
        self._status.styles = {"color": "#555"}
        doc = pn.state.curdoc
        if doc is None:
            self._run_inversion()
        else:
            doc.add_next_tick_callback(self._run_inversion)

    def _run_inversion(self) -> None:
        try:
            self._invalidate_results()
            self._refresh_plots()

            sim = Simpeg1D(
                mt_dataframe=self._station_df_full.copy(deep=True),
                mode=_MODE_MAP[self._adapter.mode],
                resistivity_error=float(self._res_model_error_widget.value),
                phase_error=float(self._phase_model_error_widget.value),
            )
            sim.n_layers = int(self._n_layers_widget.value)
            sim.dz = float(self._dz_widget.value)
            sim.z_factor = float(self._z_factor_widget.value)
            sim.rho_initial = float(self._rho_initial_widget.value)
            sim.rho_reference = float(self._rho_reference_widget.value)

            run_df = self._adapter.inversion_data()
            if run_df.empty:
                raise ValueError("All points are disabled. Enable at least one row.")

            sim._sub_df = run_df

            sim.run_fixed_layer_inversion(
                maxIter=int(self._max_iter_widget.value),
                maxIterCG=int(self._max_iter_cg_widget.value),
                alpha_s=float(self._alpha_s_widget.value),
                alpha_z=float(self._alpha_z_widget.value),
                beta0_ratio=float(self._beta0_ratio_widget.value),
                coolingFactor=float(self._cooling_factor_widget.value),
                coolingRate=int(self._cooling_rate_widget.value),
                chi_factor=float(self._chi_factor_widget.value),
                use_irls=bool(self._use_irls_widget.value),
                p_s=float(self._p_s_widget.value),
                p_z=float(self._p_z_widget.value),
            )

            self._simpeg = sim
            if not sim.output_dict:
                raise ValueError("Inversion produced no iteration results.")
            fitting_figure = self._build_fitting_figure()
            iterations = self._fitting_source.data["iteration"]
            self._syncing_iteration = True
            try:
                self._iteration_widget.options = iterations
                self._iteration_widget.value = iterations[-1]
                self._iteration_widget.disabled = False
                self._fitting_source.selected.indices = [len(iterations) - 1]
            finally:
                self._syncing_iteration = False
            self._fitting_plot.object = fitting_figure
            copy_error = None
            try:
                self._copy_inversion_iteration(iterations[-1])
            except Exception as exc:
                self._clear_inversion_copy()
                copy_error = f"{type(exc).__name__}: {exc}"
            self._refresh_plots()

            final_iter = sorted(sim.output_dict.keys())[-1]
            final_fit = sim.output_dict[final_iter].get("f", np.nan)
            phi_d = sim.output_dict[final_iter].get("phi_d", np.nan)
            phi_m = sim.output_dict[final_iter].get("phi_m", np.nan)
            beta = sim.output_dict[final_iter].get("beta", np.nan)
            self._output.object = (
                f"**Inversion complete**  \n"
                f"Final iteration: `{final_iter}`  \n"
                f"Target misfit: `{2 * len(sim._sub_df):.4g}`  \n"
                f"Final misfit: `{final_fit:.4g}`  \n"
                f"phi_d: `{phi_d:.4g}`  \n"
                f"phi_m: `{phi_m:.4g}`  \n"
                f"beta: `{beta:.4g}`"
            )

            if copy_error:
                self._status.object = (
                    "⚠️ Inversion complete, but the editable copy could not be "
                    f"created: `{copy_error}`"
                )
                self._status.styles = {"color": "#7a5200"}
            else:
                self._status.object = "✅ Inversion complete."
                self._status.styles = {"color": "#1a6600"}
        except Exception as exc:
            self._invalidate_results()
            self._refresh_plots()
            self._status.object = (
                f"❌ Inversion error: `{type(exc).__name__}: {exc}`  "
                f"\n{traceback.format_exc()}"
            )
            self._status.styles = {"color": "#b00020"}
        finally:
            self._run_button.button_type = "success"
            self._run_button.name = "Run Inversion"
            self._run_button.disabled = False

    @property
    def view(self):
        return pn.Column(
            pn.pane.Markdown("### Simpeg1D Modeling"),
            pn.pane.Markdown(
                "_Pick a station, choose mode, configure inversion settings, and run. "
                "Select points on either plot. Masked points are gray and are "
                "excluded from the inversion; edits do not change the station data. "
                "Drag blue circles horizontally to change layer resistivities and "
                "orange diamonds vertically to change interface depths. "
                "After inversion, purple squares and triangles edit a separate "
                "copy of the selected inversion model and its response; selecting "
                "another iteration resets edits to the copy. "
                "Use the model buttons to show or hide each curve and its handles. "
                "Vertical grid colors range from yellow at 0.1 ohm-m to purple "
                "at 10,000 ohm-m, with colors clamped beyond those values. "
                "Use pan or zoom to extend the plot, then reselect Point Draw to edit. "
                "Use Create / Reset Forward Model to apply layer and depth settings. "
                "With two layers, the interface starts at the model depth; a "
                "single layer is a half-space shown to the model depth. "
                "The dashed forward model is independent of the inversion "
                "starting model._",
                styles={"color": "#777", "font-size": "0.85em"},
            ),
            pn.Row(
                self._station_widget, self._mode_widget, self._load_button, align="end"
            ),
            pn.Card(
                pn.Row(
                    self._res_model_error_widget,
                    self._phase_model_error_widget,
                    self._selected_res_error_widget,
                    self._selected_phase_error_widget,
                    align="start",
                ),
                pn.Row(
                    self._manual_layers_widget,
                    self._manual_thickness_widget,
                    self._manual_max_depth_widget,
                    self._manual_rho_widget,
                    self._reset_model_button,
                    align="end",
                ),
                title="Error Floors and Forward Model Parameters",
                collapsed=True,
            ),
            pn.Row(
                self._apply_error_button,
                self._mask_selected_button,
                self._unmask_selected_button,
                align="start",
            ),
            self._status,
            pn.Row(*self._model_visibility_buttons.values()),
            pn.Row(
                self._model_plot,
                self._response_plot,
                align="start",
            ),
            pn.layout.Divider(),
            pn.Card(
                pn.pane.Markdown("#### Inversion Model Parameters"),
                pn.Row(
                    self._n_layers_widget,
                    self._dz_widget,
                    self._z_factor_widget,
                    self._rho_initial_widget,
                    self._rho_reference_widget,
                    align="start",
                ),
                pn.pane.Markdown("#### Inversion Parameters"),
                pn.Row(
                    self._max_iter_widget,
                    self._max_iter_cg_widget,
                    self._alpha_s_widget,
                    self._alpha_z_widget,
                    self._beta0_ratio_widget,
                    self._cooling_factor_widget,
                    align="start",
                ),
                pn.Row(
                    self._cooling_rate_widget,
                    self._chi_factor_widget,
                    self._use_irls_widget,
                    self._p_s_widget,
                    self._p_z_widget,
                    align="start",
                ),
                title="1D Inversion Parameters",
                collapsed=True,
            ),
            pn.Row(
                pn.Column(
                    self._run_button,
                    self._output,
                    self._iteration_widget,
                    self._fitting_notice,
                    align="start",
                    width=150,
                ),
                self._fitting_plot,
                align="end",
                sizing_mode=self.sizing_mode,
            ),
            sizing_mode=self.sizing_mode,
        )
