"""Bokeh implementation of depth-of-investigation map plotting."""

from __future__ import annotations

import numpy as np
import panel as pn
import param

from mtpy.core import Z
from mtpy.imaging.bokeh_plots.bokeh_plot_base import BOKEH_PALETTE_NAMES
from mtpy.imaging.bokeh_plots.bokeh_plot_base_maps import BokehPlotBaseMaps


try:
    from bokeh.io import show
    from bokeh.layouts import Column, Row
    from bokeh.models import (
        BasicTicker,
        ColorBar,
        ColumnDataSource,
        Div,
        HoverTool,
        LinearColorMapper,
        Range1d,
    )
    from bokeh.palettes import (
        Cividis256,
        Inferno256,
        Magma256,
        Plasma256,
        Turbo256,
        Viridis256,
    )
    from bokeh.plotting import figure
except ImportError:  # pragma: no cover - optional dependency
    show = None
    Column = None
    Row = None
    BasicTicker = None
    ColorBar = None
    ColumnDataSource = None
    Div = None
    HoverTool = None
    LinearColorMapper = None
    Range1d = None
    Cividis256 = None
    Inferno256 = None
    Magma256 = None
    Plasma256 = None
    Turbo256 = None
    Viridis256 = None
    figure = None


class PlotPenetrationDepthMap(BokehPlotBaseMaps):
    """Plot the depth of penetration based on the Niblett-Bostick approximation."""

    plot_period = param.Number(
        default=1.0,
        bounds=(0, None),
        inclusive_bounds=(False, True),
        doc="Plot period (s)",
    )
    depth_units = param.ObjectSelector(
        default="km", objects=["km", "m"], doc="Depth units"
    )
    plot_det = param.Boolean(default=True, doc="Plot determinant depth")
    plot_te = param.Boolean(default=True, doc="Plot TE mode (xy) depth")
    plot_tm = param.Boolean(default=True, doc="Plot TM mode (yx) depth")
    plot_stations = param.Boolean(default=True, doc="Plot station markers")
    depth_cmap = param.ObjectSelector(
        default="magma", objects=BOKEH_PALETTE_NAMES, doc="Depth color palette"
    )
    marker_color = param.Color(default="#000000", doc="Station marker color")
    subplot_title_dict = param.Dict(
        default={"det": "Determinant", "xy": "TE Mode", "yx": "TM Mode"},
        doc="Subplot titles keyed by component",
    )
    depth_range = param.Parameter(
        default=(None, None), doc="Color limits (min, max); None for auto"
    )
    depth_tolerance = param.Number(
        default=1, bounds=(0, None), doc="Outlier filter, in standard deviations"
    )
    subplot_wspace = param.Number(
        default=0.2, bounds=(0, None), doc="Subplot width space"
    )
    subplot_hspace = param.Number(
        default=0.1, bounds=(0, None), doc="Subplot height space"
    )
    font_size = param.Integer(default=8, bounds=(4, 30), doc="Base font size (pt)")

    def __init__(self, mt_data, **kwargs):
        self.mt_data = mt_data
        self._depth_array_cache = None
        self._interpolated_mt_data_cache = None
        self._interpolated_mt_data_cache_period = None
        self._old_plot_period = None

        self.fig = None
        self.layout = None
        self.figures = {}
        self.renderers = {}

        super().__init__(**kwargs)
        self._update_depth_scale()

        if self.show_plot:
            self.plot()

    @param.depends("depth_units", watch=True)
    def _update_depth_scale(self):
        """Update the depth scale and invalidate the cached depth array."""

        self.depth_scale = 1.0 / 1000 if self.depth_units == "km" else 1
        self._old_plot_period = None

    def _require_bokeh(self):
        if (
            Column is None
            or Row is None
            or Div is None
            or figure is None
            or ColumnDataSource is None
            or LinearColorMapper is None
            or ColorBar is None
            or BasicTicker is None
            or Range1d is None
        ):
            raise ImportError(
                "Bokeh is required for PlotPenetrationDepthMap. Install with `pip install bokeh`."
            )

    def _get_nb_estimation(self, z_object):
        """Get the depth of investigation estimation."""

        return z_object.estimate_depth_of_investigation()

    def _filter_depth_array(self, depth_array, comp):
        """Filter out some bad data points."""

        depth_array = depth_array[np.nonzero(depth_array)]
        d_median = np.median(depth_array[comp])
        d_min = d_median - (depth_array[comp].std() * self.depth_tolerance)
        d_max = d_median + (depth_array[comp].std() * self.depth_tolerance)
        good_index = np.where(
            (depth_array[comp] >= d_min) & (depth_array[comp] <= d_max)
        )

        return depth_array[good_index]

    def _get_depth_array(self):
        """Get a depth array with xyz values."""

        mt_objects = self._get_mt_objects()

        depth_array = np.zeros(
            len(mt_objects),
            dtype=[
                ("station", "U20"),
                ("latitude", float),
                ("longitude", float),
                ("elevation", float),
                ("det", float),
                ("xy", float),
                ("yx", float),
            ],
        )

        for ii, tf in enumerate(mt_objects):
            z = self._get_interpolated_z(tf)
            z_object = Z(
                z=z,
                frequency=[1.0 / self.plot_period],
                units=tf.impedance_units,
            )
            if (np.nan_to_num(z_object.z) == 0).all():
                continue
            d = self._get_nb_estimation(z_object)

            depth_array["station"][ii] = tf.station
            depth_array["latitude"][ii] = tf.latitude
            depth_array["longitude"][ii] = tf.longitude
            elev = 0
            if tf.elevation is not None:
                depth_array["elevation"][ii] = tf.elevation * self.depth_scale
                elev = tf.elevation * self.depth_scale
            depth_array["det"][ii] = (d["depth_det"][0] - elev) * self.depth_scale
            depth_array["xy"][ii] = (d["depth_xy"][0] - elev) * self.depth_scale
            depth_array["yx"][ii] = (d["depth_yx"][0] - elev) * self.depth_scale

        return depth_array

    def _get_n_subplots(self):
        """Get the number of subplots."""

        n = 0
        if self.plot_det:
            n += 1
        if self.plot_te:
            n += 1
        if self.plot_tm:
            n += 1

        return n

    def _get_plot_component_dict(self):
        """Get all the components to plot."""

        components = {}
        if self.plot_det:
            components["det"] = True
        if self.plot_te:
            components["xy"] = True
        if self.plot_tm:
            components["yx"] = True

        if len(components) == 0:
            raise ValueError(
                "must set at least one of the following to True  'plot_det', 'plot_te', 'plot_tm'"
            )

        return components

    def _get_palette(self):
        palette_map = {
            "magma": Magma256,
            "inferno": Inferno256,
            "plasma": Plasma256,
            "viridis": Viridis256,
            "cividis": Cividis256,
            "turbo": Turbo256,
        }
        palette = palette_map.get(str(self.depth_cmap).lower(), Magma256)
        return palette if palette is not None else Magma256

    def _image_from_map_output(self, output):
        if hasattr(output[0], "triangles"):
            triangulation, image, _inside_indices = output
            x_values = np.unique(np.asarray(triangulation.x, dtype=float))
            y_values = np.unique(np.asarray(triangulation.y, dtype=float))
            image = np.asarray(image, dtype=float).reshape(len(y_values), len(x_values))
            return x_values, y_values, image

        plot_x, plot_y, image = output
        return (
            np.asarray(plot_x, dtype=float),
            np.asarray(plot_y, dtype=float),
            np.asarray(image, dtype=float),
        )

    def _component_range(self, image):
        if self.depth_range[0] is not None and self.depth_range[1] is not None:
            return float(self.depth_range[0]), float(self.depth_range[1])

        finite = np.asarray(image, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return 0.0, 1.0
        return float(np.nanmin(finite)), float(np.nanmax(finite))

    def _make_figure(self, x_range, y_range, title):
        return figure(
            title=title,
            width=520,
            height=480,
            tools="pan,wheel_zoom,box_zoom,reset,save",
            active_scroll="wheel_zoom",
            x_axis_label="Longitude (deg)",
            y_axis_label="Latitude (deg)",
            x_range=x_range,
            y_range=y_range,
            match_aspect=True,
        )

    def _plot_component(self, fig, plot_depth_array, comp):
        map_output = self.interpolate_to_map(plot_depth_array, comp)
        plot_x, plot_y, image = self._image_from_map_output(map_output)

        palette = self._get_palette()
        low, high = self._component_range(image)
        mapper = LinearColorMapper(palette=palette, low=low, high=high)

        if plot_x.ndim == 1 and plot_y.ndim == 1:
            x0 = float(np.min(plot_x))
            x1 = float(np.max(plot_x))
            y0 = float(np.min(plot_y))
            y1 = float(np.max(plot_y))
            x_coords = plot_x
            y_coords = plot_y
        else:
            x0 = float(np.nanmin(plot_x))
            x1 = float(np.nanmax(plot_x))
            y0 = float(np.nanmin(plot_y))
            y1 = float(np.nanmax(plot_y))
            x_coords = np.unique(plot_x)
            y_coords = np.unique(plot_y)

        image_renderer = fig.image(
            image=[image],
            x=x0,
            y=y0,
            dw=x1 - x0,
            dh=y1 - y0,
            color_mapper=mapper,
        )

        fig.add_layout(
            ColorBar(
                color_mapper=mapper,
                ticker=BasicTicker(),
                label_standoff=8,
                title=f"Penetration Depth ({self.depth_units})",
            ),
            "right",
        )

        renderers = [image_renderer]
        if self.plot_stations:
            station_source = ColumnDataSource(
                data={
                    "longitude": plot_depth_array["longitude"],
                    "latitude": plot_depth_array["latitude"],
                    "station": plot_depth_array["station"],
                }
            )
            station_renderer = fig.scatter(
                x="longitude",
                y="latitude",
                source=station_source,
                marker="circle",
                size=self.marker_size,
                color=self.marker_color,
                line_color=self.marker_color,
            )
            fig.add_tools(
                HoverTool(
                    renderers=[station_renderer],
                    tooltips=[
                        ("Station", "@station"),
                        ("Longitude", "@longitude{0.000}"),
                        ("Latitude", "@latitude{0.000}"),
                    ],
                )
            )
            renderers.append(station_renderer)

        self.renderers[comp] = renderers
        return fig

    def plot(self):
        """Plot the depth of investigation as a Bokeh map layout."""

        self._require_bokeh()

        if self._old_plot_period != self.plot_period:
            self._depth_array_cache = self._get_depth_array()
            self._old_plot_period = self.plot_period

        depth_array = self._depth_array_cache
        if depth_array is None or depth_array.size == 0:
            self.logger.warning(f"No stations have data for period {self.plot_period} ")
            return None

        if np.count_nonzero(depth_array["det"]) == 0:
            self.logger.warning(f"No stations have data for period {self.plot_period} ")
            return None

        plot_components = self._get_plot_component_dict()
        self.figures = {}
        self.renderers = {}

        x_min = float(np.nanmin(depth_array["longitude"]))
        x_max = float(np.nanmax(depth_array["longitude"]))
        y_min = float(np.nanmin(depth_array["latitude"]))
        y_max = float(np.nanmax(depth_array["latitude"]))
        x_range = Range1d(start=x_min, end=x_max)
        y_range = Range1d(start=y_min, end=y_max)

        for comp in ["det", "xy", "yx"]:
            if comp not in plot_components:
                continue
            plot_depth_array = self._filter_depth_array(depth_array, comp)
            if plot_depth_array.size == 0:
                self.logger.warning(
                    f"No stations have data for period {self.plot_period} "
                )
                continue

            fig = self._make_figure(x_range, y_range, self.subplot_title_dict[comp])
            self._plot_component(fig, plot_depth_array, comp)
            self.figures[comp] = fig

        if len(self.figures) == 0:
            self.layout = None
            return None

        title = Div(
            text=f"<b>Depth of investigation for period {self.plot_period:5g} (s)</b>"
        )
        if len(self.figures) == 1:
            body = next(iter(self.figures.values()))
        else:
            body = Row(*self.figures.values())
        self.layout = Column(title, body)

        if self.show_plot and show is not None:
            show(self.layout)

        return self.layout

    def panel(self):
        """Return an interactive Panel app (options card + live plot).

        Every option widget is linked to the matching ``param`` attribute;
        changing it re-renders the plot.
        """

        if pn is None:
            raise ImportError(
                "panel is required for PlotPenetrationDepthMap.panel(). "
                "Install with `pip install panel`."
            )

        w_period = pn.widgets.FloatInput(
            name="Period (s)", value=float(self.plot_period), start=1e-8, width=120
        )
        w_units = pn.widgets.Select(
            name="Depth units", value=self.depth_units, options=["km", "m"], width=120
        )
        w_tol = pn.widgets.FloatInput(
            name="Outlier tolerance (std)", value=self.depth_tolerance, start=0
        )
        w_det = pn.widgets.Checkbox(name="Determinant", value=self.plot_det)
        w_te = pn.widgets.Checkbox(name="TE mode", value=self.plot_te)
        w_tm = pn.widgets.Checkbox(name="TM mode", value=self.plot_tm)
        w_cmap = pn.widgets.Select(
            name="Colormap", value=self.depth_cmap, options=BOKEH_PALETTE_NAMES
        )
        w_min = pn.widgets.FloatInput(
            name="Depth min", value=self.depth_range[0], width=120
        )
        w_max = pn.widgets.FloatInput(
            name="Depth max", value=self.depth_range[1], width=120
        )
        w_stations = pn.widgets.Checkbox(name="Show stations", value=self.plot_stations)
        w_msize = pn.widgets.IntSlider(
            name="Marker size", value=self.marker_size, start=1, end=50
        )
        w_mcolor = pn.widgets.ColorPicker(name="Marker color", value=self.marker_color)

        widgets = {
            "plot_period": w_period,
            "depth_units": w_units,
            "depth_tolerance": w_tol,
            "plot_det": w_det,
            "plot_te": w_te,
            "plot_tm": w_tm,
            "depth_cmap": w_cmap,
            "plot_stations": w_stations,
            "marker_size": w_msize,
            "marker_color": w_mcolor,
        }
        for parameter, widget in widgets.items():
            widget.link(self, value=parameter, bidirectional=True)

        def _set_range(event):
            self.depth_range = (w_min.value, w_max.value)

        w_min.param.watch(_set_range, "value")
        w_max.param.watch(_set_range, "value")

        plot_pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        error_pane = pn.pane.Markdown(sizing_mode="stretch_width")

        def _refresh(*events):
            try:
                layout = self.plot()
                plot_pane.object = layout
                error_pane.object = (
                    "" if layout is not None else "No data to plot for these options."
                )
            except Exception as exc:
                self.logger.exception("Failed to render penetration depth map")
                error_pane.object = f"❌ Plot Error: `{type(exc).__name__}: {exc}`"
                plot_pane.object = None

        self.param.watch(_refresh, list(widgets) + ["depth_range"])
        self._panel_refresh = _refresh
        _refresh()

        controls = pn.Card(
            pn.Row(
                pn.Column(
                    pn.pane.Markdown("**Data**"),
                    w_period,
                    w_units,
                    w_tol,
                    width=260,
                    margin=(0, 16, 0, 0),
                ),
                pn.Column(
                    pn.pane.Markdown("**Components**"),
                    w_det,
                    w_te,
                    w_tm,
                    width=180,
                    margin=(0, 16, 0, 0),
                ),
                pn.Column(
                    pn.pane.Markdown("**Color**"),
                    w_cmap,
                    pn.Row(w_min, w_max),
                    width=300,
                    margin=(0, 16, 0, 0),
                ),
                pn.Column(
                    pn.pane.Markdown("**Stations**"),
                    w_stations,
                    w_msize,
                    w_mcolor,
                    width=260,
                ),
                align="start",
            ),
            title="Plot options",
            collapsed=False,
            width=1100,
        )

        return pn.Column(controls, error_pane, plot_pane, sizing_mode="stretch_width")
