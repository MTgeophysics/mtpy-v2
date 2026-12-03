# -*- coding: utf-8 -*-
"""Tests for Bokeh PlotPhaseTensor functionality."""

import numpy as np
import pytest
from mt_metadata import TF_EDI_CGG

from mtpy import MT


pytestmark = pytest.mark.plotting


@pytest.fixture(scope="session")
def bokeh_plot_pt_class():
    """Import Bokeh PlotPhaseTensor or skip if Bokeh is unavailable."""

    pytest.importorskip("bokeh")
    from mtpy.imaging.bokeh_plots import PlotPhaseTensor

    return PlotPhaseTensor


@pytest.fixture(scope="session")
def mt_object_cache():
    """Create MT object once for test session."""

    mt = MT(TF_EDI_CGG)
    mt.read()
    return mt


@pytest.fixture
def pt_object(mt_object_cache):
    """Get a phase tensor object from a copied MT object."""

    mt = mt_object_cache.copy()
    return mt.Z.phase_tensor


class TestPlotPhaseTensorBokeh:
    def test_inherits_bokeh_plot_base(self, bokeh_plot_pt_class):
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        assert issubclass(bokeh_plot_pt_class, BokehPlotBase)

    def test_does_not_inherit_plot_base(self, bokeh_plot_pt_class):
        from mtpy.imaging.mtplot_tools import PlotBase

        assert not issubclass(bokeh_plot_pt_class, PlotBase)

    def test_rotation_angle_rotates_pt(
        self, bokeh_plot_pt_class, pt_object, monkeypatch
    ):
        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)

        called = {"value": None, "inplace": None}

        def _fake_rotate(value, inplace=True):
            called["value"] = value
            called["inplace"] = inplace

        monkeypatch.setattr(plotter.pt, "rotate", _fake_rotate)

        plotter.rotation_angle = 22.5

        assert called["value"] == 22.5
        assert called["inplace"] is True
        assert plotter.rotation_angle == 22.5

    def test_plot_rotation_angle_kwarg_uses_rotate_pt(
        self, bokeh_plot_pt_class, pt_object, monkeypatch
    ):
        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)

        called = {"value": None}

        def _fake_rotate_pt(value):
            called["value"] = value

        monkeypatch.setattr(plotter, "_rotate_pt", _fake_rotate_pt)

        layout = plotter.plot(rotation_angle=10.0, show=False)

        assert layout is not None
        assert called["value"] == 10.0

    def test_plot_builds_expected_figures(self, bokeh_plot_pt_class, pt_object):
        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)

        layout = plotter.plot(show=False)

        assert layout is not None
        assert set(plotter.figures.keys()) == {"pt", "phase", "skew", "strike"}
        assert plotter.figures["pt"].xaxis[0].axis_label == "Period (s)"
        assert plotter.figures["strike"].yaxis[0].axis_label == "Strike (deg)"

    def test_plot_without_uncertainties_keeps_values_and_hides_error_bars(
        self, bokeh_plot_pt_class, pt_object
    ):
        from bokeh.models import Whisker

        from mtpy.core.transfer_function.pt import PhaseTensor

        pt = PhaseTensor(pt=pt_object.pt.copy(), frequency=pt_object.frequency.copy())
        assert pt.phimin_error is None
        plotter = bokeh_plot_pt_class(pt, show_plot=False)
        plotter.panel()

        expected = {
            "phase": [pt.phimin, pt.phimax],
            "skew": [pt.beta, pt.ellipticity],
            "strike": [pt.azimuth],
        }
        for figure_name, values in expected.items():
            whiskers = list(plotter.figures[figure_name].select({"type": Whisker}))
            assert len(whiskers) == len(values)
            for value in values:
                matching = [
                    whisker.source.data
                    for whisker in whiskers
                    if np.allclose(whisker.source.data["value"], value)
                ]
                assert matching
                assert np.isnan(matching[0]["low"]).all()
                assert np.isnan(matching[0]["high"]).all()

    @pytest.mark.parametrize(
        ("error_name", "figure_name", "value_name"),
        [
            ("phimin_error", "phase", "phimin"),
            ("phimax_error", "phase", "phimax"),
            ("beta_error", "skew", "beta"),
            ("ellipticity_error", "skew", "ellipticity"),
            ("azimuth_error", "strike", "azimuth"),
        ],
    )
    def test_missing_individual_error_preserves_other_error_bars(
        self,
        bokeh_plot_pt_class,
        pt_object,
        monkeypatch,
        error_name,
        figure_name,
        value_name,
    ):
        from bokeh.models import Whisker

        monkeypatch.setattr(type(pt_object), error_name, property(lambda self: None))
        plotter = bokeh_plot_pt_class(pt_object, show_plot=False)
        plotter.plot(show=False)
        source = next(
            whisker.source.data
            for whisker in plotter.figures[figure_name].select({"type": Whisker})
            if np.allclose(whisker.source.data["value"], getattr(pt_object, value_name))
        )
        assert np.isnan(source["low"]).all()
        assert np.isnan(source["high"]).all()

        if figure_name != "strike":
            other = [
                whisker.source.data
                for whisker in plotter.figures[figure_name].select({"type": Whisker})
                if whisker.source.data is not source
            ]
            assert any(np.isfinite(data["low"]).any() for data in other)

    @pytest.mark.parametrize("with_errors", [False, True])
    def test_error_bounds_follow_valid_period_mask(
        self, bokeh_plot_pt_class, pt_object, with_errors
    ):
        from bokeh.models import Whisker

        from mtpy.core.transfer_function.pt import PhaseTensor

        if not with_errors:
            pt_object = PhaseTensor(
                pt=pt_object.pt.copy(), frequency=pt_object.frequency.copy()
            )
        periods = pt_object.period.copy()
        periods[0] = np.inf
        pt_object._dataset = pt_object._dataset.assign_coords(period=periods)
        plotter = bokeh_plot_pt_class(
            pt_object, show_plot=False, x_limits=(0.001, 10000)
        )
        plotter.plot(show=False)

        valid = np.isfinite(pt_object.frequency) & (pt_object.frequency > 0)
        values = pt_object.phimin[valid]
        source = next(
            whisker.source.data
            for whisker in plotter.figures["phase"].select({"type": Whisker})
            if np.allclose(whisker.source.data["value"], values)
        )
        np.testing.assert_allclose(source["period"], 1 / pt_object.frequency[valid])
        if with_errors:
            errors = pt_object.phimin_error[valid]
            np.testing.assert_allclose(source["low"], values - errors, equal_nan=True)
            np.testing.assert_allclose(source["high"], values + errors, equal_nan=True)
        else:
            assert np.isnan(source["low"]).all()
            assert np.isnan(source["high"]).all()

    def test_constructor_honors_kwargs(self, bokeh_plot_pt_class, pt_object):
        plotter = bokeh_plot_pt_class(
            pt_object,
            station="TEST01",
            show_plot=False,
            skew_cutoff=5,
            ellip_cutoff=0.2,
            ellipse_spacing=7,
        )

        assert plotter.skew_cutoff == 5
        assert plotter.ellip_cutoff == 0.2
        assert plotter.ellipse_spacing == 7

    def test_top_level_alias_import(self):
        pytest.importorskip("bokeh")
        from mtpy.imaging import PlotPhaseTensorBokeh

        assert PlotPhaseTensorBokeh is not None


class TestPlotPhaseTensorPanel:
    @pytest.fixture(autouse=True)
    def require_panel(self):
        pytest.importorskip("panel")
        pytest.importorskip("bokeh")

    def test_panel_returns_column(self, bokeh_plot_pt_class, pt_object):
        import panel as pn

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()

        assert isinstance(panel_obj, pn.Column)

    def test_plot_options_card_contains_all_controls(
        self, bokeh_plot_pt_class, pt_object
    ):
        import panel as pn

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()
        card = next(
            card for card in panel_obj.select(pn.Card) if card.title == "Plot options"
        )

        assert not card.collapsed
        assert {
            "Phase Tensor Color By",
            "Ellipse Min",
            "Ellipse Max",
            "Ellipse Palette",
            "Marker Size",
        } <= {widget.name for widget in card.select(pn.widgets.Widget)}
        assert card.width >= sum(column.width for column in card[0]) + 40

    def test_panel_exposes_colorby_and_palette_controls(
        self, bokeh_plot_pt_class, pt_object
    ):
        import panel as pn

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()

        colorby_widgets = [
            w
            for w in panel_obj.select(pn.widgets.Select)
            if w.name == "Phase Tensor Color By"
        ]
        palette_widgets = [
            w
            for w in panel_obj.select(pn.widgets.Select)
            if w.name == "Ellipse Palette"
        ]

        assert len(colorby_widgets) == 1
        assert len(palette_widgets) == 1

        colorby_widget = colorby_widgets[0]
        palette_widget = palette_widgets[0]

        colorby_widget.value = "strike"
        palette_widget.value = "magma"

        assert plotter.ellipse_colorby == "strike"
        assert str(plotter.ellipse_cmap).lower() == "magma"

    def test_panel_exposes_marker_size_control(self, bokeh_plot_pt_class, pt_object):
        import panel as pn

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()

        marker_widgets = [
            w for w in panel_obj.select(pn.widgets.IntSlider) if w.name == "Marker Size"
        ]
        assert len(marker_widgets) == 1

        marker_widget = marker_widgets[0]
        marker_widget.value = 11

        assert int(plotter.marker_size) == 11

    def test_panel_colorby_change_updates_min_max_from_array(
        self, bokeh_plot_pt_class, pt_object
    ):
        import panel as pn

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()

        colorby_widget = [
            w
            for w in panel_obj.select(pn.widgets.Select)
            if w.name == "Phase Tensor Color By"
        ][0]
        min_widget = [
            w for w in panel_obj.select() if getattr(w, "name", "") == "Ellipse Min"
        ][0]
        max_widget = [
            w for w in panel_obj.select() if getattr(w, "name", "") == "Ellipse Max"
        ][0]

        colorby_widget.value = "ellipticity"

        expected = np.asarray(plotter.get_pt_color_array(plotter.pt), dtype=float)
        expected = expected[np.isfinite(expected)]
        assert expected.size > 0

        assert float(min_widget.value) == pytest.approx(float(np.nanmin(expected)))
        assert float(max_widget.value) == pytest.approx(float(np.nanmax(expected)))

    def test_panel_manual_min_max_updates_ellipse_range(
        self, bokeh_plot_pt_class, pt_object
    ):
        pass

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()

        min_widget = [
            w for w in panel_obj.select() if getattr(w, "name", "") == "Ellipse Min"
        ][0]
        max_widget = [
            w for w in panel_obj.select() if getattr(w, "name", "") == "Ellipse Max"
        ][0]

        min_widget.value = -5.0
        max_widget.value = 25.0

        assert float(plotter.ellipse_range[0]) == pytest.approx(-5.0)
        assert float(plotter.ellipse_range[1]) == pytest.approx(25.0)

    def test_panel_min_max_safeguard_shows_warning(
        self, bokeh_plot_pt_class, pt_object
    ):
        import panel as pn

        plotter = bokeh_plot_pt_class(pt_object, station="TEST01", show_plot=False)
        panel_obj = plotter.panel()

        min_widget = [
            w for w in panel_obj.select() if getattr(w, "name", "") == "Ellipse Min"
        ][0]
        max_widget = [
            w for w in panel_obj.select() if getattr(w, "name", "") == "Ellipse Max"
        ][0]

        min_widget.value = 10.0
        max_widget.value = 5.0

        # Max is auto-corrected and a warning message is shown to the user.
        assert float(max_widget.value) == pytest.approx(11.0)
        warning_panes = [
            p
            for p in panel_obj.select(pn.pane.Markdown)
            if "Ellipse Max must be greater than Ellipse Min"
            in str(getattr(p, "object", ""))
        ]
        assert len(warning_panes) == 1
