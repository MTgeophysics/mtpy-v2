"""Bokeh implementation of MT strike angle rose diagram plotting.

This module provides a Bokeh translation of
mtpy.imaging.plot_strike.PlotStrike for use in Panel dashboards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import param
from bokeh.io import show as bokeh_show
from bokeh.layouts import column as bokeh_column
from bokeh.layouts import gridplot
from bokeh.layouts import row as bokeh_row
from bokeh.models import ColumnDataSource, Label, Range1d
from bokeh.plotting import figure

from mtpy.core import Tipper
from mtpy.imaging.mtplot_tools import PlotBase


class PlotStrike(PlotBase, param.Parameterized):
    """Bokeh rose-diagram plotter for MT strike angles.

    Mimics :class:`mtpy.imaging.plot_strike.PlotStrike` but produces
    interactive Bokeh figures instead of matplotlib axes, making it
    suitable for Panel-based web applications.

    Parameters
    ----------
    mt_data : MTData or dict-like
        Container of MT objects.  Must support ``values()`` iteration or
        the MTData ``_iter_station_paths`` / ``get_station`` protocol.
    **kwargs
        Any attribute of the class can be overridden via keyword argument.

    Attributes
    ----------
    strike_df : pd.DataFrame or None
        Built by :meth:`make_strike_df`.  Columns:
        ``estimate``, ``period``, ``plot_strike``, ``measured_strike``.
    layout : Bokeh layout or None
        The last layout produced by :meth:`plot`.
    figures : dict
        Mapping of label → individual Bokeh figure objects produced
        by the last call to :meth:`plot`.
    """

    plot_type = param.Integer(default=2)
    plot_invariant = param.Boolean(default=True)
    plot_pt = param.Boolean(default=True)
    # PlotSettings initializes this attribute to the string "n".
    plot_tipper = param.Parameter(default=True)
    color = param.Boolean(default=True)
    color_inv = param.Parameter(default=(0.7, 0, 0.2))
    color_pt = param.Parameter(default=(0.2, 0, 0.7))
    color_tip = param.Parameter(default=(0.2, 0.65, 0.2))
    rotation_angle = param.Number(default=0)

    def __init__(self, mt_data, **kwargs):
        self.mt_data = mt_data

        # PlotBase's inheritance chain does not initialize Parameterized.
        param.Parameterized.__init__(self)
        super().__init__()

        # ---- plot-control attributes (mirror matplotlib version) ----
        self.plot_range = "data"
        self.plot_orientation = "v"
        self.plot_type = 2

        self.period_tolerance = 0.05
        self.pt_error_floor = None
        self.fold = False
        self.bin_width = 5
        self.color = True
        self.color_inv = (0.7, 0, 0.2)
        self.color_pt = (0.2, 0, 0.7)
        self.color_tip = (0.2, 0.65, 0.2)
        self.ring_spacing = 10
        self.ring_limits = None
        self.plot_orthogonal = False
        self.plot_pt = True
        self.plot_tipper = True
        self.plot_invariant = True
        self.print_stats = False

        self.title_dict = {
            -5: "1e-5 - 1e-4 s",
            -4: "1e-4 - 1e-3 s",
            -3: "1e-3 - 1e-2 s",
            -2: "1e-2 - 1e-1 s",
            -1: "1e-1 - 1e0 s",
            0: "1e0 - 1e1 s",
            1: "1e1 - 1e2 s",
            2: "1e2 - 1e3 s",
            3: "1e3 - 1e4 s",
            4: "1e4 - 1e5 s",
            5: "1e5 - 1e6 s",
            6: "1e6 - 1e7 s",
        }

        self.strike_df = None
        self.layout = None
        self.fig = None
        self.figures = {}

        self.param.watch(self._on_rotation_changed, "rotation_angle")
        for key, value in kwargs.items():
            setattr(self, key, value)

        if self.show_plot:
            self.plot()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def _on_rotation_changed(self, event):
        """Apply the change in rotation and rebuild the strike DataFrame."""
        self.strike_df = None
        delta = event.new - event.old
        if hasattr(self.mt_data, "rotate") and hasattr(self.mt_data, "get_station"):
            self.mt_data.rotate(delta, inplace=True)
        else:
            for mt in self._iter_mt_objects():
                mt.rotation_angle = delta
        self.make_strike_df()

    # ------------------------------------------------------------------
    # Data methods (identical logic to matplotlib PlotStrike)
    # ------------------------------------------------------------------

    def _iter_mt_objects(self):
        """Yield MT objects from supported container types."""
        if hasattr(self.mt_data, "values"):
            yield from self.mt_data.values()
            return

        if hasattr(self.mt_data, "_iter_station_paths") and hasattr(
            self.mt_data, "get_station"
        ):
            if hasattr(self.mt_data, "compute"):
                self.mt_data.compute()
            for station_path in self.mt_data._iter_station_paths():
                yield self.mt_data.get_station(station_path, as_mt=True)
            return

        raise TypeError("mt_data must provide values() or MTData-style station access")

    def make_strike_df(self):
        """Build a DataFrame of strike angles from all MT objects.

        .. note::
            Polar plots assume the azimuth is measured counter-clockwise
            from the positive x-axis (East).  All angles are converted
            via ``270 - angle`` so that North plots at the top.
        """
        entries = []

        for mt in self._iter_mt_objects():
            if mt.has_impedance():
                z = mt.Z
                zinv = z.invariants
                zs = 270 - zinv.strike
                for period, plot_strike, strike in zip(mt.period, zs, zinv.strike):
                    entries.append(
                        {
                            "estimate": "invariant",
                            "period": period,
                            "plot_strike": plot_strike,
                            "measured_strike": strike,
                        }
                    )

                pt = z.phase_tensor
                az = 270 - pt.azimuth
                az_err = pt.azimuth_error
                az[pt.phimax == 0] = np.nan
                if self.pt_error_floor:
                    az[np.where(az_err > self.pt_error_floor)] = 0.0
                for period, plot_strike, strike in zip(mt.period, az, pt.azimuth):
                    entries.append(
                        {
                            "estimate": "pt",
                            "period": period,
                            "plot_strike": plot_strike,
                            "measured_strike": strike,
                        }
                    )

            if mt.has_tipper():
                tip = mt.Tipper
                if isinstance(tip, Tipper):
                    if tip.tipper is None:
                        tip = Tipper(
                            np.zeros((len(mt.period), 1, 2), dtype="complex"),
                            frequency=[1],
                        )

                tipr = 270 - tip.angle_real
                tipr[np.where(abs(tipr) == 0.0)] = np.nan
                tipr[np.where(abs(tipr) == 90)] = np.nan
                tipr[np.where(abs(tipr) == 180.0)] = np.nan
                tipr[np.where(abs(tipr) == 270)] = np.nan

                tip.angle_real[np.where(abs(tipr) == 0.0)] = np.nan
                tip.angle_real[np.where(abs(tipr) == 90)] = np.nan
                tip.angle_real[np.where(abs(tipr) == 180.0)] = np.nan
                tip.angle_real[np.where(abs(tipr) == 270)] = np.nan

                for period, plot_strike, strike in zip(mt.period, tipr, tip.angle_real):
                    entries.append(
                        {
                            "estimate": "tipper",
                            "period": period,
                            "plot_strike": plot_strike,
                            "measured_strike": strike,
                        }
                    )

        self.strike_df = pd.DataFrame(entries)

    def get_mean(self, estimate_df):
        """Return mean strike angle (0-360°)."""
        return estimate_df.measured_strike.mean(skipna=True) % 360

    def get_median(self, estimate_df):
        """Return median strike angle (0-360°)."""
        return estimate_df.measured_strike.median(skipna=True) % 360

    def get_mode(self, estimate_df):
        """Return histogram-mode strike angle (0-360°)."""
        bins = np.linspace(-360, 360, 146)
        binned = pd.cut(estimate_df["measured_strike"], bins).value_counts()
        s_mode = binned.index[np.argmax(binned)].mid
        return s_mode % 360

    def get_estimate(self, estimate, period_range=None):
        """Slice the strike DataFrame by estimate type and optional period range.

        Parameters
        ----------
        estimate : str
            One of ``"invariant"``, ``"pt"``, ``"tipper"``.
        period_range : tuple[float, float] or None
            ``(period_min, period_max)`` in seconds.
        """
        if period_range is None:
            return self.strike_df.loc[self.strike_df.estimate == estimate]

        estimate_df = self.strike_df.loc[self.strike_df.estimate == estimate]
        return estimate_df.loc[
            (self.strike_df.period >= period_range[0])
            & (self.strike_df.period < period_range[1])
        ]

    def get_stats(self, estimate, period_range=None):
        """Return ``(median, mode, mean)`` strike statistics.

        Parameters
        ----------
        estimate : str
            One of ``"invariant"``, ``"pt"``, ``"tipper"``.
        period_range : tuple or None
            Optional period range filter.

        Returns
        -------
        tuple[float, float, float]
            ``(s_median, s_mode, s_mean)``
        """
        estimate_df = self.get_estimate(estimate, period_range)
        s_mean = self.get_mean(estimate_df)
        s_median = self.get_median(estimate_df)
        s_mode = self.get_mode(estimate_df)

        msg = f"Strike statistics for {estimate} "
        if period_range is None:
            msg += "in all periods "
        else:
            msg += (
                f"period range {period_range[0]:.3g} to " f"{period_range[1]:.3g} (s) "
            )
        msg += f"median={s_median:.1f} mode={s_mode:.1f} mean={s_mean:.1f}"
        self.logger.debug(msg)
        if self.print_stats:
            print(msg)

        return s_median, s_mode, s_mean

    def get_plot_array(self, estimate, period_range=None):
        """Return angles (degrees) suitable for a rose histogram.

        Applies fold and orthogonal mirroring as configured.
        """
        estimate_df = self.get_estimate(estimate, period_range)
        st_array = estimate_df.plot_strike.to_numpy().flatten()
        st_array = st_array[np.isfinite(st_array)] % 360
        plot_array = np.hstack([st_array, (st_array + 180) % 360])

        if self.plot_orthogonal:
            plot_array = np.hstack([plot_array, (plot_array + 90) % 360])
        if self.fold:
            plot_array %= 180

        return plot_array

    def _get_histogram_range(self):
        """Return ``(min, max)`` for histogram binning."""
        return (0, 180) if self.fold else (0, 360)

    def _get_bin_range(self):
        """Return array of log10(period) decade start values to iterate."""
        if self.plot_range == "data":
            return np.arange(
                np.floor(np.log10(self.strike_df.period.min())),
                np.ceil(np.log10(self.strike_df.period.max())),
                1,
            )
        return np.arange(np.floor(self.plot_range[0]), np.ceil(self.plot_range[1]), 1)

    def _get_n_subplots(self):
        """Return number of enabled estimate types."""
        return sum([self.plot_invariant, self.plot_pt, self.plot_tipper])

    # ------------------------------------------------------------------
    # Bokeh helpers
    # ------------------------------------------------------------------

    def _require_bokeh(self):
        if figure is None or ColumnDataSource is None or Range1d is None:
            raise ImportError(
                "Bokeh is required for PlotStrike (Bokeh edition). "
                "Install it with `pip install bokeh`."
            )

    @staticmethod
    def _rgb_to_hex(rgb):
        """Convert an (r, g, b) tuple with values in [0, 1] to a CSS hex string."""
        r, g, b = [int(np.clip(c, 0, 1) * 255) for c in rgb]
        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def _to_superscript(number):
        """Convert an integer to a Unicode superscript string."""
        superscript_map = {
            "0": "\u2070",
            "1": "\u00b9",
            "2": "\u00b2",
            "3": "\u00b3",
            "4": "\u2074",
            "5": "\u2075",
            "6": "\u2076",
            "7": "\u2077",
            "8": "\u2078",
            "9": "\u2079",
            "-": "\u207b",
        }
        return "".join(superscript_map.get(char, char) for char in str(int(number)))

    def _format_period_band_label(self, decade_start):
        """Return a decade-band label using Unicode superscript exponents."""
        start = self._to_superscript(decade_start)
        end = self._to_superscript(decade_start + 1)
        return f"10{start} - 10{end} s"

    @staticmethod
    def _hex_to_rgb(color):
        """Convert a CSS hex color string to an (r, g, b) tuple in [0, 1]."""
        if not isinstance(color, str):
            return color

        text = color.strip()
        if not text.startswith("#"):
            return color
        if len(text) != 7:
            return color

        try:
            return (
                int(text[1:3], 16) / 255.0,
                int(text[3:5], 16) / 255.0,
                int(text[5:7], 16) / 255.0,
            )
        except ValueError:
            return color

    def _compute_bar_colors(self, hist, estimate):
        """Return a list of CSS hex color strings for each histogram bar.

        Mirrors the matplotlib ``_set_bar_color`` gradient logic.
        """
        max_count = hist.max() if hist.max() > 0 else 1
        colors = []
        for count in hist:
            if estimate == "invariant":
                if self.color:
                    fc = float(count) / max_count * 0.8
                    colors.append(self._rgb_to_hex((0.75, 1 - fc, 0)))
                else:
                    colors.append(self._rgb_to_hex(self.color_inv))
            elif estimate == "pt":
                if self.color:
                    fc = float(count) / max_count * 0.8
                    colors.append(self._rgb_to_hex((1 - fc, 0, 1 - fc)))
                else:
                    colors.append(self._rgb_to_hex(self.color_pt))
            elif estimate == "tipper":
                if self.color:
                    fc = float(count) / max_count * 0.9
                    colors.append(
                        self._rgb_to_hex(
                            (
                                self.color_tip[0],
                                1 - fc,
                                self.color_tip[-1],
                            )
                        )
                    )
                else:
                    colors.append(self._rgb_to_hex(self.color_tip))
            else:
                colors.append("#888888")
        return colors

    def _get_max_count(self, estimate, period_range=None):
        """Return the radial extent to use for a single rose figure."""
        if self.ring_limits is not None:
            return self.ring_limits[1]
        hist_range = self._get_histogram_range()
        n_bins = int((hist_range[1] - hist_range[0]) / self.bin_width)
        plot_array = self.get_plot_array(estimate, period_range)
        valid = plot_array[np.nonzero(plot_array)]
        if len(valid) == 0:
            return 1
        hist, _ = np.histogram(valid, bins=n_bins, range=hist_range)
        return max(1, int(hist.max()))

    def _make_rose_figure(self, title, max_count):
        """Create an empty polar-style rose-diagram Bokeh figure.

        Draws concentric grid rings, radial spokes, and cardinal-direction
        labels.  Bar wedges are added separately by :meth:`_add_rose_bars`.

        Parameters
        ----------
        title : str
            Figure title.
        max_count : int
            Maximum histogram count; sets the figure's radial extent.

        Returns
        -------
        bokeh.plotting.figure
        """
        ring_max = max_count if max_count > 0 else 1
        padding = ring_max * 1.4

        fig = figure(
            title=title,
            width=320,
            height=320,
            x_range=Range1d(-padding, padding),
            y_range=Range1d(-padding, padding),
            tools="pan,wheel_zoom,reset,save",
            active_scroll="wheel_zoom",
        )
        fig.xaxis.visible = False
        fig.yaxis.visible = False
        fig.grid.visible = False

        theta = np.linspace(0, 2 * np.pi, 200)

        # Concentric grid rings at ring_spacing intervals
        ring_step = max(self.ring_spacing, 1)
        for r in range(ring_step, ring_max + ring_step, ring_step):
            fig.line(
                r * np.cos(theta),
                r * np.sin(theta),
                line_color="lightgray",
                line_width=0.5,
                line_alpha=0.8,
            )

        # Outer boundary
        fig.line(
            ring_max * np.cos(theta),
            ring_max * np.sin(theta),
            line_color="gray",
            line_width=1.0,
        )

        # Radial spokes every 30°
        for deg in range(0, 360, 30):
            rad = np.deg2rad(deg)
            fig.line(
                [0, ring_max * np.cos(rad)],
                [0, ring_max * np.sin(rad)],
                line_color="lightgray",
                line_width=0.5,
                line_alpha=0.6,
            )

        # Cardinal direction labels
        # Convention matches matplotlib polar: 0=East, 90=North, 180=West, 270=South
        label_r = ring_max * 1.25
        for deg, text in [(0, "E"), (90, "N"), (180, "W"), (270, "S")]:
            rad = np.deg2rad(deg)
            fig.add_layout(
                Label(
                    x=label_r * np.cos(rad),
                    y=label_r * np.sin(rad),
                    text=text,
                    text_align="center",
                    text_baseline="middle",
                    text_font_size="10px",
                    text_font_style="bold",
                )
            )

        return fig

    def _add_rose_bars(self, fig, plot_array, estimate):
        """Draw rose histogram bars on *fig* and return the histogram array.

        Parameters
        ----------
        fig : bokeh.plotting.figure
            Target figure (created by :meth:`_make_rose_figure`).
        plot_array : np.ndarray
            Angles in degrees for the histogram.
        estimate : str
            One of ``"invariant"``, ``"pt"``, ``"tipper"``.

        Returns
        -------
        np.ndarray
            Histogram count array (shape ``(n_bins,)``).
        """
        hist_range = self._get_histogram_range()
        n_bins = int((hist_range[1] - hist_range[0]) / self.bin_width)

        valid = plot_array[np.nonzero(plot_array)]
        hist, edges = np.histogram(valid, bins=n_bins, range=hist_range)

        if hist.max() == 0:
            return hist

        colors = self._compute_bar_colors(hist, estimate)
        starts = np.deg2rad(edges[:-1])
        ends = np.deg2rad(edges[1:])

        mask = hist > 0
        src = ColumnDataSource(
            dict(
                start_angle=starts[mask].tolist(),
                end_angle=ends[mask].tolist(),
                outer_radius=hist[mask].astype(float).tolist(),
                fill_color=np.array(colors)[mask].tolist(),
            )
        )

        fig.annular_wedge(
            x=0,
            y=0,
            inner_radius=0.0,
            outer_radius="outer_radius",
            start_angle="start_angle",
            end_angle="end_angle",
            fill_color="fill_color",
            line_color="black",
            line_width=0.5,
            source=src,
        )

        return hist

    def _add_mode_label(self, fig, estimate, max_count, period_range=None):
        """Add a text annotation with the modal strike angle.

        Parameters
        ----------
        fig : bokeh.plotting.figure
        estimate : str
        max_count : int
        period_range : tuple or None
        """
        _, st_mode, _ = self.get_stats(estimate, period_range)
        ring_max = max_count if max_count > 0 else 1

        if estimate == "invariant":
            bg_color = self._rgb_to_hex(self.color_inv)
        elif estimate == "pt":
            bg_color = self._rgb_to_hex(self.color_pt)
        else:
            bg_color = self._rgb_to_hex(self.color_tip)

        fig.add_layout(
            Label(
                x=0,
                y=-(ring_max * 1.15),
                text=f"Mode: {st_mode:.1f}\u00b0",
                text_align="center",
                text_baseline="top",
                text_font_size="10px",
                background_fill_color=bg_color,
                background_fill_alpha=0.25,
            )
        )

    # ------------------------------------------------------------------
    # Main plot methods
    # ------------------------------------------------------------------

    def _plot_all_periods(self, show=True):
        """Create one rose diagram per enabled estimate over all periods.

        This is ``plot_type=2``.

        Parameters
        ----------
        show : bool
            Call ``bokeh_show`` if ``self.show_plot`` is also True.

        Returns
        -------
        Bokeh layout
        """
        self._require_bokeh()

        enabled = [
            est
            for est, flag in [
                ("invariant", self.plot_invariant),
                ("pt", self.plot_pt),
                ("tipper", self.plot_tipper),
            ]
            if flag
        ]

        titles = {
            "invariant": "Strike (Z)",
            "pt": "PT Azimuth",
            "tipper": "Tipper Strike",
        }

        figs = []
        self.figures = {}

        for estimate in enabled:
            max_count = self._get_max_count(estimate)
            fig = self._make_rose_figure(titles[estimate], max_count)
            self._add_rose_bars(fig, self.get_plot_array(estimate), estimate)
            self._add_mode_label(fig, estimate, max_count)
            figs.append(fig)
            self.figures[estimate] = fig

        if "h" in self.plot_orientation:
            self.layout = bokeh_row(*figs)
        else:
            self.layout = bokeh_column(*figs)

        self.fig = self.layout

        if show and self.show_plot and bokeh_show is not None:
            bokeh_show(self.layout)

        return self.layout

    def _plot_per_period(self, show=True):
        """Create rose diagrams for each period decade (``plot_type=1``).

        For horizontal orientation the grid has rows = estimate types and
        columns = period decades.  For vertical orientation the axes are
        transposed.

        Parameters
        ----------
        show : bool

        Returns
        -------
        Bokeh gridplot layout
        """
        self._require_bokeh()

        bin_range = self._get_bin_range()

        enabled = [
            est
            for est, flag in [
                ("invariant", self.plot_invariant),
                ("pt", self.plot_pt),
                ("tipper", self.plot_tipper),
            ]
            if flag
        ]

        titles = {
            "invariant": "Strike (Z)",
            "pt": "PT Azimuth",
            "tipper": "Tipper Strike",
        }

        # Build grid with rows = period bands, cols = estimates
        grid_by_period = []
        self.figures = {}

        for bb in bin_range:
            period_range = [10**bb, 10 ** (bb + 1)]
            period_label = self._format_period_band_label(int(bb))

            row_figs = []
            for estimate in enabled:
                max_count = self._get_max_count(estimate, period_range)
                title = f"{titles[estimate]}\n{period_label}"
                fig = self._make_rose_figure(title, max_count)
                self._add_rose_bars(
                    fig,
                    self.get_plot_array(estimate, period_range),
                    estimate,
                )
                self._add_mode_label(fig, estimate, max_count, period_range)
                row_figs.append(fig)
                key = f"{estimate}_{int(bb)}"
                self.figures[key] = fig

            grid_by_period.append(row_figs)

        # Horizontal: rows = estimates, cols = periods (transpose)
        if "h" in self.plot_orientation and grid_by_period:
            grid = [list(col) for col in zip(*grid_by_period)]
        else:
            grid = grid_by_period

        self.layout = gridplot(grid)
        self.fig = self.layout

        if show and self.show_plot and bokeh_show is not None:
            bokeh_show(self.layout)

        return self.layout

    def plot(self, show=True):
        """Build and return an interactive Bokeh rose-diagram layout.

        Populates :attr:`strike_df` if not already built, then dispatches
        to :meth:`_plot_all_periods` (``plot_type=2``) or
        :meth:`_plot_per_period` (``plot_type=1``).

        Parameters
        ----------
        show : bool
            If True *and* ``self.show_plot`` is True, display the layout
            in a browser via ``bokeh_show``.

        Returns
        -------
        Bokeh layout object
        """
        if self.strike_df is None:
            self.make_strike_df()

        if self.plot_type == 1:
            return self._plot_per_period(show=show)
        return self._plot_all_periods(show=show)

    def panel(self):
        """Return a Panel app whose controls automatically update the plot."""
        try:
            import panel as pn
        except ImportError as error:  # pragma: no cover
            raise ImportError(
                "Panel is required for PlotStrike.panel(). Install with `pip install panel`."
            ) from error

        if self.strike_df is None:
            self.make_strike_df()

        mode_options = {
            "By Period": 1,
            "All Periods": 2,
        }

        active_estimates = []
        if self.plot_invariant:
            active_estimates.append("Invariant")
        if self.plot_pt:
            active_estimates.append("Phase Tensor")
        if self.plot_tipper:
            active_estimates.append("Tipper")

        w_mode = pn.widgets.Select(
            name="Plot Mode",
            options=list(mode_options.keys()),
            value=("By Period" if int(self.plot_type) == 1 else "All Periods"),
            width=180,
        )
        w_estimates = pn.widgets.CheckButtonGroup(
            name="Estimates",
            options=["Invariant", "Phase Tensor", "Tipper"],
            value=active_estimates,
        )
        w_use_dynamic_colors = pn.widgets.Checkbox(
            name="Use Dynamic Colors",
            value=bool(self.color),
        )
        w_rotation = pn.widgets.TextInput(
            name="Rotation Angle",
            value=str(float(self.rotation_angle)),
            width=240,
        )

        w_color_inv = pn.widgets.ColorPicker(
            name="Invariant Color",
            value=self._rgb_to_hex(self.color_inv),
            width=180,
        )
        w_color_pt = pn.widgets.ColorPicker(
            name="Phase Tensor Color",
            value=self._rgb_to_hex(self.color_pt),
            width=180,
        )
        w_color_tip = pn.widgets.ColorPicker(
            name="Tipper Color",
            value=self._rgb_to_hex(self.color_tip),
            width=180,
        )

        status = pn.pane.Markdown(
            "_Adjust controls to update the strike plot._",
            styles={"color": "#555"},
        )
        plot_pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        syncing_widgets = False

        def _update_rotation(event):
            if syncing_widgets:
                return
            try:
                value = float(event.new)
                if not np.isfinite(value):
                    raise ValueError("Rotation Angle must be finite.")
            except (TypeError, ValueError):
                status.object = "⚠️ Rotation Angle must be a number and finite."
                status.styles = {"color": "#7a5200"}
                return
            try:
                if value == self.rotation_angle:
                    _refresh()
                else:
                    self.rotation_angle = value
            except Exception as exc:
                self.logger.exception("Failed to rotate strike data")
                status.object = f"❌ Rotation Error: `{type(exc).__name__}: {exc}`"
                status.styles = {"color": "#b00020"}

        def _update_estimates(event):
            if syncing_widgets:
                return
            selected = set(event.new)
            with param.parameterized.batch_call_watchers(self):
                self.plot_invariant = "Invariant" in selected
                self.plot_pt = "Phase Tensor" in selected
                self.plot_tipper = "Tipper" in selected

        def _refresh(*events):
            nonlocal syncing_widgets
            try:
                syncing_widgets = True
                try:
                    if not events or any(event.name == "plot_type" for event in events):
                        self.plot_orientation = "h" if self.plot_type == 2 else "v"
                        mode = "By Period" if self.plot_type == 1 else "All Periods"
                        if w_mode.value != mode:
                            w_mode.value = mode

                    if any(
                        event.name in ("plot_invariant", "plot_pt", "plot_tipper")
                        for event in events
                    ):
                        selected = [
                            label
                            for label, enabled in (
                                ("Invariant", self.plot_invariant),
                                ("Phase Tensor", self.plot_pt),
                                ("Tipper", self.plot_tipper),
                            )
                            if enabled
                        ]
                        if w_estimates.value != selected:
                            w_estimates.value = selected

                    for name, widget in (
                        ("color_inv", w_color_inv),
                        ("color_pt", w_color_pt),
                        ("color_tip", w_color_tip),
                    ):
                        if any(event.name == name for event in events):
                            value = self._rgb_to_hex(getattr(self, name))
                            if widget.value != value:
                                widget.value = value
                    if any(event.name == "rotation_angle" for event in events):
                        value = str(float(self.rotation_angle))
                        if w_rotation.value != value:
                            w_rotation.value = value
                finally:
                    syncing_widgets = False

                layout = self.plot(show=False)
                plot_pane.object = layout

                if layout is None or len(self.figures) == 0:
                    status.object = (
                        "⚠️ No strike plots available for the current selection."
                    )
                    status.styles = {"color": "#7a5200"}
                else:
                    status.object = "✅ Strike plot rendered."
                    status.styles = {"color": "#1a6600"}
            except Exception as exc:
                self.logger.exception("Failed to render strike plot")
                status.object = f"❌ Plot Error: `{type(exc).__name__}: {exc}`"
                status.styles = {"color": "#b00020"}
                plot_pane.object = None

        def _update_mode(event):
            if not syncing_widgets:
                self.plot_type = mode_options[event.new]

        def _update_color(event, name):
            if not syncing_widgets:
                setattr(self, name, self._hex_to_rgb(event.new))

        w_mode.param.watch(_update_mode, "value")
        w_estimates.param.watch(_update_estimates, "value")
        w_use_dynamic_colors.link(self, value="color", bidirectional=True)
        w_rotation.param.watch(_update_rotation, "value")
        for name, widget in (
            ("color_inv", w_color_inv),
            ("color_pt", w_color_pt),
            ("color_tip", w_color_tip),
        ):
            widget.param.watch(
                lambda event, name=name: _update_color(event, name),
                "value",
            )
        self.param.watch(
            _refresh,
            [
                "plot_type",
                "plot_invariant",
                "plot_pt",
                "plot_tipper",
                "color",
                "color_inv",
                "color_pt",
                "color_tip",
                "rotation_angle",
            ],
        )
        _refresh()

        controls = pn.Card(
            pn.Row(
                pn.Column(
                    w_rotation,
                    w_mode,
                    w_estimates,
                    w_use_dynamic_colors,
                    width=320,
                    margin=(0, 20, 0, 0),
                ),
                pn.Column(
                    w_color_inv,
                    w_color_pt,
                    w_color_tip,
                    width=220,
                ),
                sizing_mode="fixed",
            ),
            title="Plot options",
            collapsed=False,
            width=640,
        )

        return pn.Column(controls, status, plot_pane, sizing_mode="stretch_width")

    def servable(self, title: str | None = None):
        """Return a standalone servable Panel view of this plot app."""

        app = self.panel()
        if title is None:
            return app.servable()
        return app.servable(title=title)
