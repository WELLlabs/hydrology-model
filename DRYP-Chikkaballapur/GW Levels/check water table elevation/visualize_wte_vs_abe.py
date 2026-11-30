from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, cast
import numpy as np
import rasterio
from rasterio.crs import CRS
from netCDF4 import Dataset, num2date
from matplotlib import colormaps
from matplotlib.colors import to_hex, to_rgba
from bokeh.application import Application
from bokeh.application.handlers.document_lifecycle import DocumentLifecycleHandler
from bokeh.application.handlers.function import FunctionHandler
from bokeh.events import DocumentReady, Tap
from bokeh.layouts import column, row
from bokeh.models import (BasicTicker, Button, ColorBar, ColumnDataSource, CustomJS, Div, HoverTool, Image, ImageRGBA,
                          Legend, LegendItem, LinearColorMapper, NumeralTickFormatter, Range1d, Select, Slider, Span,
                          TextInput, Title)
from bokeh.palettes import Magma256
from bokeh.plotting import figure
from bokeh.server.server import Server

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

DIRECTORY = Path(__file__).resolve().parent
WTE_FILE = DIRECTORY / "wte_hourly_rainfed.nc"
ABE_FILE = DIRECTORY / "abe_250m_2times.asc"
PORT = 5006
RANGE_SCAN_HOURS = 24
OUTLIER_STD_DEVS = 3.0
OUTLIER_COLOR = "#1ed760"

# -----------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------

def as_float(values):
    return np.ma.asarray(values, dtype=np.float32).filled(np.nan)


class WaterTableData:
    def __init__(self, wte_path=WTE_FILE, abe_path=ABE_FILE):
        self.dataset = Dataset(wte_path)
        try:
            self.wte = self.dataset.variables["wte"]
            if len(self.wte.dimensions) != 3 or self.wte.dimensions[0] != "time":
                raise ValueError("WTE must have dimensions (time, y, x).")
            y_name, x_name = self.wte.dimensions[1:]
            x = np.asarray(self.dataset.variables[x_name][:], dtype=np.float64)
            y = np.asarray(self.dataset.variables[y_name][:], dtype=np.float64)
            if len(x) < 2 or len(y) < 2:
                raise ValueError("WTE needs at least two cells on each spatial axis.")
            self.reverse_x = bool(x[0] > x[-1])
            self.reverse_y = bool(y[0] > y[-1])
            self.x = x[::-1] if self.reverse_x else x
            self.y = y[::-1] if self.reverse_y else y
            with rasterio.open(abe_path) as raster:
                if raster.shape != self.wte.shape[1:]:
                    raise ValueError("WTE and ABE have different grid shapes.")
                if raster.transform.b != 0 or raster.transform.d != 0 or raster.transform.e >= 0:
                    raise ValueError("ABE must be an unrotated north-up raster.")
                self.cell_x = raster.transform.a
                self.cell_y = -raster.transform.e
                if self.cell_x <= 0 or self.cell_y <= 0:
                    raise ValueError("ABE must have positive cell dimensions.")
                self.left = raster.bounds.left
                self.bottom = raster.bounds.bottom
                expected_x = self.left + (np.arange(len(x)) + 0.5) * self.cell_x
                expected_y = self.bottom + (np.arange(len(y)) + 0.5) * self.cell_y
                tolerance = max(self.cell_x, self.cell_y) * 0.001
                if not (np.allclose(self.x, expected_x, rtol=0, atol=tolerance)
                        and np.allclose(self.y, expected_y, rtol=0, atol=tolerance)):
                    raise ValueError("WTE and ABE cell centers do not align.")
                projection = getattr(self.dataset, "projection", None)
                if raster.crs is not None and projection:
                    if raster.crs != CRS.from_user_input(projection):
                        raise ValueError("WTE and ABE coordinate systems differ.")
                self.abe = np.flipud(as_float(raster.read(1, masked=True)))
            time = self.dataset.variables["time"]
            dates = cast(Iterable[object], num2date(time[:], time.units,
                         calendar=getattr(time, "calendar", "standard"), only_use_cftime_datetimes=False))
            self.times = np.array([str(value) for value in dates], dtype="datetime64[ms]")
            if len(self.times) < 2 or np.any(np.diff(self.times).astype("timedelta64[ms]").astype(np.int64) <= 0):
                raise ValueError("WTE needs at least two strictly increasing timestamps.")
        except Exception:
            self.dataset.close()
            raise

    def frame(self, index):
        values = as_float(self.wte[index, :, :])
        if self.reverse_y:
            values = values[::-1, :]
        if self.reverse_x:
            values = values[:, ::-1]
        return values

    def pixel(self, row_index, column_index):
        source_row = len(self.y) - 1 - row_index if self.reverse_y else row_index
        source_column = len(self.x) - 1 - column_index if self.reverse_x else column_index
        return as_float(self.wte[:, source_row, source_column])

    def cell_at(self, x, y):
        column_index = int(np.floor((x - self.left) / self.cell_x))
        row_index = int(np.floor((y - self.bottom) / self.cell_y))
        if 0 <= row_index < len(self.y) and 0 <= column_index < len(self.x):
            return row_index, column_index
        return None

    def close(self):
        self.dataset.close()


def calculate_color_ranges(data):
    if OUTLIER_STD_DEVS <= 0:
        raise ValueError("OUTLIER_STD_DEVS must be positive.")
    abe = data.abe
    if data.reverse_y:
        abe = abe[::-1, :]
    if data.reverse_x:
        abe = abe[:, ::-1]
    ranges: dict[str, tuple[float, float] | None] = {"WTE": None, "ABE": None, "WTE - ABE": None}
    moments = {"WTE": (0, 0.0, 0.0), "WTE - ABE": (0, 0.0, 0.0)}

    def update_range(name, values):
        valid = values[np.isfinite(values)]
        if valid.size:
            low, high = float(valid.min()), float(valid.max())
            previous = ranges[name]
            if previous is not None:
                low, high = min(low, previous[0]), max(high, previous[1])
            ranges[name] = (low, high)
            if name in moments:
                count, mean, squared_deviations = moments[name]
                batch_count = valid.size
                batch_mean = float(np.mean(valid, dtype=np.float64, keepdims=False))
                batch_squared_deviations = float(np.var(valid, dtype=np.float64, keepdims=False)) * batch_count
                combined_count = count + batch_count
                delta = batch_mean - mean
                moments[name] = (combined_count, mean + delta * batch_count / combined_count,
                                 squared_deviations + batch_squared_deviations
                                 + delta * delta * count * batch_count / combined_count)

    update_range("ABE", abe)
    for start in range(0, len(data.times), RANGE_SCAN_HOURS):
        stop = min(start + RANGE_SCAN_HOURS, len(data.times))
        wte = as_float(data.wte[start:stop, :, :])
        update_range("WTE", wte)
        update_range("WTE - ABE", wte - abe)
        print(f"\rScanning color ranges: {stop:,} / {len(data.times):,} hours", end="", flush=True)
    print()

    for name, (count, mean, squared_deviations) in moments.items():
        if count:
            standard_deviation = np.sqrt(max(0.0, squared_deviations / count))
            ranges[name] = (mean - OUTLIER_STD_DEVS * standard_deviation,
                            mean + OUTLIER_STD_DEVS * standard_deviation)
    return ranges


def difference_palette(low, high):
    values = np.linspace(low, high, 256)
    normalized = np.zeros_like(values)
    if low < 0:
        normalized[values < 0] = values[values < 0] / abs(low)
    if high > 0:
        normalized[values > 0] = values[values > 0] / high
    positions = 0.5 + 0.5 * np.sign(normalized) * np.abs(normalized) ** 0.6
    return [to_hex(color) for color in colormaps["RdBu"](positions)]


def build_document(doc, wte_path=WTE_FILE, abe_path=ABE_FILE, color_ranges=None):
    data = WaterTableData(wte_path, abe_path)
    doc.on_session_destroyed(lambda session_context: data.close())
    doc.title = "Water table elevation check"
    times = data.times
    current = {"index": 0, "frame": data.frame(0)}
    if color_ranges is None:
        color_ranges = calculate_color_ranges(data)
    image_source = ColumnDataSource(data=dict(image=[current["frame"]], x=[data.left], y=[data.bottom],
                                               dw=[len(data.x) * data.cell_x], dh=[len(data.y) * data.cell_y]))
    outlier_source = ColumnDataSource(data=dict(image=[np.zeros(data.abe.shape, dtype=np.uint32)],
                                                x=[data.left], y=[data.bottom],
                                                dw=[len(data.x) * data.cell_x], dh=[len(data.y) * data.cell_y]))
    outlier_rgba = tuple(round(component * 255) for component in to_rgba(OUTLIER_COLOR))
    marker_source = ColumnDataSource(data=dict(x=[], y=[]))
    series_source = ColumnDataSource(data=dict(time=[], wte=[], abe=[], difference=[]))
    mapper = LinearColorMapper(palette=Magma256, low=0, high=1, nan_color="#eeeeee")

    map_title = Title(text="Water table elevation")
    map_ratio = (len(data.x) * data.cell_x) / (len(data.y) * data.cell_y)
    map_plot = figure(title=map_title, frame_width=600, frame_height=round(600 / map_ratio),
                      x_range=Range1d(data.left, data.left + len(data.x) * data.cell_x),
                      y_range=Range1d(data.bottom, data.bottom + len(data.y) * data.cell_y),
                      x_axis_label="Easting (m)", y_axis_label="Northing (m)",
                      match_aspect=True, tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
    map_plot.xaxis.ticker = BasicTicker(desired_num_ticks=3)
    map_plot.xaxis.formatter = NumeralTickFormatter(format="0,0")
    image = map_plot.add_glyph(image_source, Image(image="image", x="x", y="y", dw="dw", dh="dh",
                                                   color_mapper=mapper))
    map_plot.add_glyph(outlier_source, ImageRGBA(image="image", x="x", y="y", dw="dw", dh="dh"))
    outlier_symbol = map_plot.scatter(x=[np.nan], y=[np.nan], marker="square", size=10, color=OUTLIER_COLOR)
    outlier_legend = Legend()
    outlier_legend.items = [LegendItem(
        label=rf"Outlier (|z| > {OUTLIER_STD_DEVS:g}$\sigma$)", renderers=[cast(Any, outlier_symbol)])]
    map_plot.add_layout(outlier_legend, "below")
    map_plot.scatter(x="x", y="y", source=marker_source, marker="cross", size=16,
                     line_width=3, color="#d62728")
    map_plot.add_tools(HoverTool(renderers=[image], tooltips=[("Easting", "$x{0.0}"),
                                                             ("Northing", "$y{0.0}"),
                                                             ("Value (m)", "@image{0.00}")]))
    map_plot.add_layout(ColorBar(color_mapper=mapper, title="m"), "right")

    elevation_plot = figure(title="Elevation at selected pixel", width=700, height=300, sizing_mode="stretch_width",
                            x_axis_type="datetime", y_axis_label="Elevation (m)",
                            tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
    elevation_plot.line("time", "wte", source=series_source, color="#157a73", line_width=2, legend_label="WTE")
    elevation_plot.line("time", "abe", source=series_source, color="#cc6a27", line_width=2, legend_label="ABE")
    elevation_plot.legend.location = "top_left"
    difference_plot = figure(title="WTE - ABE at selected pixel", width=700, height=280, sizing_mode="stretch_width",
                             x_axis_type="datetime", x_range=elevation_plot.x_range, y_axis_label="Difference (m)",
                             tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
    difference_plot.line("time", "difference", source=series_source, color="#b63e45", line_width=2)
    time_markers = [Span(location=int(times[0].astype(np.int64)), dimension="height",
                         line_color="#4a4a4a", line_dash="dashed") for _ in range(2)]
    elevation_plot.add_layout(time_markers[0])
    difference_plot.add_layout(time_markers[1])

    slider = Slider(start=0, end=len(times) - 1, value=0, step=1, title="Time index",
                    sizing_mode="stretch_width", align="center")
    timestamp = TextInput(title="Date and time (YYYY-MM-DD HH:MM)", value=str(times[0])[:16].replace("T", " "), width=210)
    previous = Button(label="<", width=45)
    following = Button(label=">", width=45)
    mode = Select(title="Map", value="WTE", options=["WTE", "ABE", "WTE - ABE"], width=150)
    status = Div(text="Click a valid map pixel to view its history.", sizing_mode="stretch_width")
    range_label = Div(text="", sizing_mode="stretch_width", styles={"text-align": "center"})

    difference_range = color_ranges["WTE - ABE"]
    difference_limit = max(abs(value) for value in difference_range) if difference_range is not None else 0
    difference_colors = difference_palette(-difference_limit, difference_limit) if difference_limit else Magma256

    def update_map():
        frame = current["frame"]
        if mode.value == "ABE":
            values = data.abe
            mapper.palette = Magma256
        elif mode.value == "WTE - ABE":
            values = frame - data.abe
            mapper.palette = difference_colors
        else:
            values = frame
            mapper.palette = Magma256
        color_range = color_ranges[mode.value]
        outlier_mask = np.zeros(values.shape, dtype=bool)
        if color_range is not None:
            low, high = color_range
            outlier_mask = np.isfinite(values) & ((values < low) | (values > high))
            outlier_count = int(np.count_nonzero(outlier_mask))
            if mode.value == "WTE - ABE" and difference_limit:
                low, high = -difference_limit, difference_limit
            if low == high:
                low, high = low - 0.5, high + 0.5
            mapper.low, mapper.high = low, high
            if mode.value in ("WTE", "WTE - ABE"):
                range_label.text = (f"Fixed color range: {low:.2f} to {high:.2f} m "
                                    f"(all times); {outlier_count} outlier pixels")
            else:
                outlier_mask[:] = False
                range_label.text = f"Fixed color range: {low:.2f} to {high:.2f} m (all times)"
        else:
            mapper.low, mapper.high = 0, 1
            range_label.text = "No valid values across the dataset; using a fixed 0 to 1 m color range."
        outlier_legend.visible = mode.value in ("WTE", "WTE - ABE")
        rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
        rgba[outlier_mask] = outlier_rgba
        outlier_source.data = dict(image=[rgba.view(np.uint32).reshape(values.shape)],
                                   x=[data.left], y=[data.bottom],
                                   dw=[len(data.x) * data.cell_x], dh=[len(data.y) * data.cell_y])
        image_source.data = dict(image=[values], x=[data.left], y=[data.bottom],
                                 dw=[len(data.x) * data.cell_x], dh=[len(data.y) * data.cell_y])
        map_title.text = mode.value

    updating_timestamp = {"active": False}

    def update_time(index):
        index = max(0, min(len(times) - 1, int(index)))
        current["index"] = index
        current["frame"] = data.frame(index)
        updating_timestamp["active"] = True
        try:
            timestamp.value = str(times[index])[:16].replace("T", " ")
        finally:
            updating_timestamp["active"] = False
        for marker in time_markers:
            marker.location = int(times[index].astype(np.int64))
        update_map()

    def set_time(index):
        index = max(0, min(len(times) - 1, int(index)))
        slider.value = index
        update_time(index)

    def go_to_time():
        try:
            requested = datetime.fromisoformat(timestamp.value.strip())
            if requested.tzinfo is not None:
                raise ValueError("Timezone offsets are not supported.")
            target = np.datetime64(requested, "ms")
            if target < times[0] or target > times[-1]:
                raise ValueError("Time is outside the dataset.")
            index = int(np.searchsorted(times, target))
            if index > 0 and (index == len(times) or target - times[index - 1] <= times[index] - target):
                index -= 1
            set_time(index)
        except ValueError as error:
            status.text = f"Invalid date/time: {error}"

    def timestamp_changed(attr, old, new):
        if not updating_timestamp["active"]:
            go_to_time()

    def select_pixel(event):
        cell = data.cell_at(event.x, event.y)
        if cell is None:
            status.text = "Click inside the raster grid."
            return
        row_index, column_index = cell
        abe = float(data.abe[row_index, column_index])
        if not np.isfinite(abe):
            status.text = "This pixel has no ABE data."
            return
        status.text = "Loading pixel history..."
        wte = data.pixel(row_index, column_index)
        if not np.isfinite(wte).any():
            status.text = "This pixel has no WTE data."
            return
        marker_source.data = dict(x=[data.left + (column_index + 0.5) * data.cell_x],
                                  y=[data.bottom + (row_index + 0.5) * data.cell_y])
        series_source.data = dict(time=times, wte=wte, abe=np.full(len(times), abe), difference=wte - abe)
        status.text = (f"Pixel: row {row_index + 1} from south, column {column_index + 1} from west; "
                       f"ABE = {abe:.2f} m")

    slider.on_change("value_throttled", lambda attr, old, new: update_time(new))
    mode.on_change("value", lambda attr, old, new: update_map())
    previous.on_click(lambda: set_time(current["index"] - 1))
    following.on_click(lambda: set_time(current["index"] + 1))
    timestamp.on_change("value", timestamp_changed)
    map_plot.on_event(Tap, select_pixel)
    update_map()
    controls = row(mode, timestamp, previous, following, align="center")
    map_column = column(slider, range_label, map_plot, sizing_mode="stretch_width")
    charts = column(status, elevation_plot, difference_plot, sizing_mode="stretch_width")
    plots = row(map_column, charts, spacing=20, sizing_mode="stretch_width")
    compact_inputs = row(align="center", syncable=False)
    compact_buttons = row(align="center", syncable=False)
    compact_controls = column(compact_inputs, compact_buttons, align="center", syncable=False)
    compact_plots = column(sizing_mode="stretch_width", syncable=False)
    controls.syncable = False
    plots.syncable = False
    doc.js_on_event(DocumentReady, CustomJS(args=dict(
        controls=controls, plots=plots, compact_controls=compact_controls,
        compact_inputs=compact_inputs, compact_buttons=compact_buttons, compact_plots=compact_plots,
        mode=mode, timestamp=timestamp, previous=previous, following=following,
        map_plot=map_plot, map_column=map_column, charts=charts, map_ratio=map_ratio,
    ), code="""
        let isCompact = false;
        function resizeLayout() {
            const compact = window.innerWidth < 800;
            const mapWidth = compact ? window.innerWidth : (window.innerWidth - 20) / 2;
            map_plot.frame_width = Math.max(200, Math.round(mapWidth - 145));
            map_plot.frame_height = Math.round(map_plot.frame_width / map_ratio);
            if (compact === isCompact) return;
            controls.children = [];
            plots.children = [];
            compact_inputs.children = [];
            compact_buttons.children = [];
            compact_plots.children = [];
            if (compact) {
                compact_inputs.children = [mode, timestamp];
                compact_buttons.children = [previous, following];
                compact_plots.children = [map_column, charts];
                controls.children = [compact_controls];
                plots.children = [compact_plots];
            } else {
                controls.children = [mode, timestamp, previous, following];
                plots.children = [map_column, charts];
            }
            isCompact = compact;
        }
        window.addEventListener('resize', resizeLayout);
        resizeLayout();
    """))
    title = Div(text="<h2>Water table elevation check</h2>", sizing_mode="stretch_width",
                styles={"text-align": "center"})
    doc.add_root(column(title, controls, plots,
                        sizing_mode="stretch_width", align="center"))


def create_dashboard_server(wte_path, abe_path, color_ranges, port):
    def stop_if_no_sessions():
        if not server.get_sessions("/"):
            print("Dashboard closed; stopping server.", flush=True)
            server.stop()
            server.io_loop.stop()

    def on_session_destroyed(session_context):
        server.io_loop.add_callback(stop_if_no_sessions)

    def initialize_document(doc):
        build_document(doc, wte_path, abe_path, color_ranges)
        doc.on_session_destroyed(on_session_destroyed)

    app = Application(FunctionHandler(initialize_document), DocumentLifecycleHandler())
    server = Server({"/": app}, address="127.0.0.1", port=port,
                    allow_websocket_origin=[f"localhost:{port}", f"127.0.0.1:{port}"],
                    check_unused_sessions_milliseconds=1000, unused_session_lifetime_milliseconds=2000)
    return server


def main():
    for path in (WTE_FILE, ABE_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Input not found: {path}. Create the WTE-only file first.")
    print("Calculating fixed color ranges across all time steps...", flush=True)
    data = WaterTableData(WTE_FILE, ABE_FILE)
    try:
        color_ranges = calculate_color_ranges(data)
    finally:
        data.close()
    server = create_dashboard_server(WTE_FILE, ABE_FILE, color_ranges, PORT)
    server.start()
    print(f"Dashboard: http://localhost:{PORT}/", flush=True)
    server.show("/")
    server.io_loop.start()


# -----------------------------------------------------------------------
# Run Script
# -----------------------------------------------------------------------

if __name__ == "__main__":
    main()