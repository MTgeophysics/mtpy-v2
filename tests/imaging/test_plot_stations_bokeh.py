# -*- coding: utf-8 -*-
"""Tests for Bokeh PlotStations behavior and BokehPlotBase."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point

import mtpy.utils.exceptions as mtex


pytestmark = pytest.mark.plotting


@pytest.fixture(scope="session")
def bokeh_plot_stations_class():
    """Import Bokeh PlotStations or skip if Bokeh is unavailable."""

    pytest.importorskip("bokeh")
    from mtpy.imaging.bokeh_plots import PlotStations

    return PlotStations


@pytest.fixture
def station_gdf():
    """Build a simple geographic GeoDataFrame for station plotting."""

    return gpd.GeoDataFrame(
        {"station": ["STA01", "STA02", "STA03"]},
        geometry=[
            Point(-120.20, 40.00),
            Point(-120.10, 40.05),
            Point(-120.00, 40.10),
        ],
        crs="EPSG:4326",
    )


class TestBokehPlotBase:
    """Tests for the BokehPlotBase param.Parameterized base class."""

    def test_is_param_parameterized(self):
        import param

        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        assert issubclass(BokehPlotBase, param.Parameterized)

    def test_exported_from_package(self):
        from mtpy.imaging.bokeh_plots import BokehPlotBase

        assert BokehPlotBase is not None

    def test_show_plot_default_false(self):
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        obj = BokehPlotBase()
        assert obj.show_plot is False

    def test_marker_default(self):
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        obj = BokehPlotBase()
        assert obj.marker == "o"

    def test_marker_color_default_hex(self):
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        obj = BokehPlotBase()
        assert obj.marker_color == "#0000ff"

    def test_marker_size_bounds(self):
        pass

        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        obj = BokehPlotBase(marker_size=20)
        assert obj.marker_size == 20

    def test_x_limits_default_none(self):
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        obj = BokehPlotBase()
        assert obj.x_limits is None

    def test_kwargs_set_params(self):
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        obj = BokehPlotBase(plot_title="My Plot", marker_size=15)
        assert obj.plot_title == "My Plot"
        assert obj.marker_size == 15

    def test_plot_stations_is_subclass(self):
        pytest.importorskip("bokeh")
        from mtpy.imaging.bokeh_plots import PlotStations
        from mtpy.imaging.bokeh_plots.bokeh_plot_base import BokehPlotBase

        assert issubclass(PlotStations, BokehPlotBase)

    def test_plot_stations_not_inheriting_plot_base(self):
        pytest.importorskip("bokeh")
        from mtpy.imaging.bokeh_plots import PlotStations
        from mtpy.imaging.mtplot_tools import PlotBase

        assert not issubclass(PlotStations, PlotBase)


class TestPlotStationsBokeh:
    def test_requires_image_extent_when_image_file_set(
        self, bokeh_plot_stations_class, station_gdf
    ):
        with pytest.raises(mtex.MTpyError_input_arguments):
            bokeh_plot_stations_class(
                station_gdf,
                show_plot=False,
                image_file="dummy.png",
            )

    def test_plot_with_basemap_uses_mercator_coords(
        self, bokeh_plot_stations_class, station_gdf
    ):
        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=True)

        fig = plotter.plot(show=False)

        assert fig is not None
        assert plotter.fig is fig
        assert fig.xaxis[0].axis_label == "longitude (deg)"
        assert fig.yaxis[0].axis_label == "latitude (deg)"

        # Converted to Web Mercator for tile plotting, values are large magnitude.
        assert abs(fig.x_range.start) > 1_000_000
        assert abs(fig.x_range.end) > 1_000_000

    def test_plot_without_basemap_keeps_native_coordinates(
        self, bokeh_plot_stations_class, station_gdf
    ):
        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)

        fig = plotter.plot(show=False)

        assert fig is not None
        assert fig.xaxis[0].axis_label == "relative east (m)"
        assert fig.yaxis[0].axis_label == "relative north (m)"

        assert fig.x_range.start < -119
        assert fig.x_range.end < -119

    def test_plot_names_toggle(self, bokeh_plot_stations_class, station_gdf):
        plotter = bokeh_plot_stations_class(
            station_gdf,
            show_plot=False,
            plot_cx=False,
            plot_names=False,
        )

        fig = plotter.plot(show=False)

        label_sets = [r for r in fig.center if r.__class__.__name__ == "LabelSet"]
        assert len(label_sets) == 0

    def test_plot_with_image_extent(self, bokeh_plot_stations_class, station_gdf):
        plotter = bokeh_plot_stations_class(
            station_gdf,
            show_plot=False,
            plot_cx=False,
            image_file=str(Path(__file__).resolve()),
            image_extent=(-121.0, 39.0, -119.0, 41.0),
        )

        fig = plotter.plot(show=False)

        assert fig is not None
        assert fig.x_range.start == pytest.approx(-121.0)
        assert fig.x_range.end == pytest.approx(-119.0)

    def test_top_level_alias_import(self):
        pytest.importorskip("bokeh")
        from mtpy.imaging import PlotStationsBokeh

        assert PlotStationsBokeh is not None


class TestPlotStationsPanel:
    """Tests for PlotStations.panel() interactive app."""

    @pytest.fixture(autouse=True)
    def require_panel(self):
        pytest.importorskip("panel")
        pytest.importorskip("bokeh")

    def test_panel_returns_column(self, bokeh_plot_stations_class, station_gdf):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        assert isinstance(result, pn.Column)

    def test_panel_has_collapsible_controls(
        self, bokeh_plot_stations_class, station_gdf
    ):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        controls = result[0]
        assert isinstance(controls, pn.Card)
        assert controls.collapsible
        assert isinstance(controls[0], pn.Row)
        controls.collapsed = True
        assert controls.collapsed

    def test_panel_contains_title_widget(self, bokeh_plot_stations_class, station_gdf):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        def _find_widgets(obj, widget_type):
            found = []
            if isinstance(obj, widget_type):
                found.append(obj)
            if hasattr(obj, "objects"):
                for child in obj.objects:
                    found.extend(_find_widgets(child, widget_type))
            return found

        text_inputs = _find_widgets(result, pn.widgets.TextInput)
        assert len(text_inputs) >= 1
        assert any(w.name == "Title" for w in text_inputs)

    def test_panel_contains_marker_color_picker(
        self, bokeh_plot_stations_class, station_gdf
    ):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        def _find_widgets(obj, widget_type):
            found = []
            if isinstance(obj, widget_type):
                found.append(obj)
            if hasattr(obj, "objects"):
                for child in obj.objects:
                    found.extend(_find_widgets(child, widget_type))
            return found

        color_pickers = _find_widgets(result, pn.widgets.ColorPicker)
        assert len(color_pickers) >= 1

    def test_panel_has_no_refresh_button(self, bokeh_plot_stations_class, station_gdf):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        def _find_widgets(obj, widget_type):
            found = []
            if isinstance(obj, widget_type):
                found.append(obj)
            if hasattr(obj, "objects"):
                for child in obj.objects:
                    found.extend(_find_widgets(child, widget_type))
            return found

        buttons = _find_widgets(result, pn.widgets.Button)
        assert not any("Refresh" in (b.name or "") for b in buttons)

    def test_panel_renders_initial_plot(self, bokeh_plot_stations_class, station_gdf):
        """panel() should render a plot immediately (pane.object is set)."""
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        # Last object should be the plot pane with a figure already set
        plot_pane = result[-1]
        assert isinstance(plot_pane, pn.pane.Bokeh)
        assert plot_pane.object is not None

    def test_panel_plot_updates_on_title_change(
        self, bokeh_plot_stations_class, station_gdf
    ):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        app = plotter.panel()
        title = next(w for w in app.select(pn.widgets.TextInput) if w.name == "Title")

        plotter.plot_title = "Updated Title"
        assert title.value == "Updated Title"
        assert app[-1].object.title.text == "Updated Title"

        title.value = "Widget Title"
        assert plotter.plot_title == "Widget Title"
        assert app[-1].object.title.text == "Widget Title"

    @pytest.mark.parametrize(
        ("widget_name", "parameter", "value"),
        [
            ("Basemap", "bokeh_tile_provider", "CartoDB.Voyager"),
            ("Show basemap", "plot_cx", True),
            ("Show labels", "plot_names", False),
            ("Marker", "marker", "s"),
            ("Marker size", "marker_size", 17),
            ("Marker color", "marker_color", "#ff0000"),
        ],
    )
    def test_panel_widgets_redraw(
        self, bokeh_plot_stations_class, station_gdf, widget_name, parameter, value
    ):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        app = plotter.panel()
        widget = next(w for w in app.select(pn.widgets.Widget) if w.name == widget_name)
        initial_value = widget.value
        old_figure = app[-1].object

        widget.value = value

        assert getattr(plotter, parameter) == value
        assert app[-1].object is plotter.fig
        assert app[-1].object is not old_figure
        if parameter == "plot_cx":
            assert abs(app[-1].object.x_range.start) > 1_000_000
        elif parameter == "plot_names":
            assert not any(
                r.__class__.__name__ == "LabelSet" for r in plotter.fig.center
            )
        elif parameter in ("marker", "marker_size", "marker_color"):
            glyph = next(r.glyph for r in plotter.fig.renderers if hasattr(r, "glyph"))
            if parameter == "marker":
                assert glyph.marker == "square"
            elif parameter == "marker_size":
                assert glyph.size == value
            else:
                assert glyph.fill_color == value

        updated_figure = app[-1].object
        setattr(plotter, parameter, initial_value)
        assert widget.value == initial_value
        assert app[-1].object is not updated_figure
        if parameter == "plot_cx":
            assert -121 < app[-1].object.x_range.start < -119

    def test_panel_recovers_after_plot_error(
        self, bokeh_plot_stations_class, station_gdf, monkeypatch
    ):
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        app = plotter.panel()
        title = next(w for w in app.select(pn.widgets.TextInput) if w.name == "Title")
        original_plot = plotter.plot

        def fail_plot(*args, **kwargs):
            raise ValueError("plot failed")

        monkeypatch.setattr(plotter, "plot", fail_plot)
        title.value = "Failure"
        assert "plot failed" in app[-2].object
        assert app[-1].object is None

        monkeypatch.setattr(plotter, "plot", original_plot)
        title.value = "Recovered"
        assert app[-2].object == ""
        assert app[-1].object.title.text == "Recovered"

    def test_panel_uses_checkboxes_for_toggles(
        self, bokeh_plot_stations_class, station_gdf
    ):
        """Show basemap and Show labels controls should be Checkboxes."""
        import panel as pn

        plotter = bokeh_plot_stations_class(station_gdf, show_plot=False, plot_cx=False)
        result = plotter.panel()

        def _find_widgets(obj, widget_type):
            found = []
            if isinstance(obj, widget_type):
                found.append(obj)
            if hasattr(obj, "objects"):
                for child in obj.objects:
                    found.extend(_find_widgets(child, widget_type))
            return found

        checkboxes = _find_widgets(result, pn.widgets.Checkbox)
        names = {cb.name for cb in checkboxes}
        assert "Show basemap" in names
        assert "Show labels" in names

        # No Toggle buttons should be present for these controls
        toggles = _find_widgets(result, pn.widgets.Toggle)
        toggle_names = {t.name for t in toggles}
        assert "Show basemap" not in toggle_names
        assert "Show labels" not in toggle_names

    def test_tile_provider_default_is_valid_key(self, bokeh_plot_stations_class):
        """Default tile provider must use xyzservices dot-notation."""
        cls = bokeh_plot_stations_class
        default = cls.param["bokeh_tile_provider"].default
        assert "." in default, f"Expected dot-notation key, got: {default!r}"

    def test_tile_providers_all_use_dot_notation(self, bokeh_plot_stations_class):
        """All entries in _TILE_PROVIDERS must use xyzservices dot-notation."""
        for provider in bokeh_plot_stations_class._TILE_PROVIDERS:
            assert "." in provider, f"Invalid provider key (no dot): {provider!r}"
