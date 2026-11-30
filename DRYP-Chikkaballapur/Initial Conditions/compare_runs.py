from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
import numpy as np
from bokeh.application import Application
from bokeh.application.handlers.document_lifecycle import DocumentLifecycleHandler
from bokeh.application.handlers.function import FunctionHandler
from bokeh.events import Tap
from bokeh.layouts import column, row
from bokeh.models import (BasicTicker, ColorBar, ColumnDataSource, Div, HoverTool, Image, LinearColorMapper,
                          NumeralTickFormatter, Range1d, Select, Slider, Span, Title)
from bokeh.plotting import figure
from bokeh.server.server import Server
from matplotlib import colormaps
from matplotlib.colors import to_hex
from netCDF4 import Dataset, num2date
from tqdm import tqdm
from netcdf_to_geotiffs import coordinate_variable_name, resolve_crs, spatial_dimensions

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
VARIABLES = ["wte"]
INPUT_DATASETS: list[tuple[str, Path]] = [
    ("run 1", SCRIPT_DIR / "ini_2" / "OBF_hourly_grid_r1.nc"),
    ("run 2", SCRIPT_DIR / "ini_2" / "OBF_hourly_grid_r2.nc"),
    ("run 3", SCRIPT_DIR / "ini_2" / "OBF_hourly_grid_r3.nc"),
]
COMPARISON_PAIRS: list[tuple[str, str]] = [("run 1", "run 2")]
START_DATE: Optional[datetime] = None
END_DATE: Optional[datetime] = None
TIME_STEP = 1
TIME_VARIABLE = "time"
PORT = 5006
OUTLIER_STD_DEVS = 3.0
MAP_WIDTH = 600

# -----------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------


def index_dataset(dataset: Dataset) -> dict[datetime, int]:
    if TIME_VARIABLE not in dataset.variables:
        raise ValueError(f"Time variable {TIME_VARIABLE!r} not found in {dataset.filepath()}.")
    time_variable = dataset.variables[TIME_VARIABLE]
    if time_variable.ndim != 1 or not getattr(time_variable, "units", None):
        raise ValueError("The time variable must be one-dimensional and have units.")
    calendar = getattr(time_variable, "calendar", "standard")
    if calendar.lower() not in ("standard", "gregorian", "proleptic_gregorian"):
        raise ValueError(f"Unsupported calendar {calendar!r}; expected a Gregorian calendar.")
    timestamps = np.asarray(
        num2date(
            time_variable[:], time_variable.units, calendar=calendar,
            only_use_cftime_datetimes=False,
        ), dtype=object,
    ).reshape(-1)
    index: dict[datetime, int] = {}
    for position, value in enumerate(timestamps):
        timestamp = datetime(value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond)
        if timestamp in index:
            raise ValueError(f"Duplicate timestamp {timestamp} in {dataset.filepath()}.")
        index[timestamp] = position
    return index


def select_timestamps(common: list[datetime]) -> list[datetime]:
    if TIME_STEP < 1:
        raise ValueError("TIME_STEP must be a positive integer.")
    selected = common
    if START_DATE is not None:
        selected = [t for t in selected if t.date() >= START_DATE.date()]
    if END_DATE is not None:
        selected = [t for t in selected if t.date() <= END_DATE.date()]
    return selected[::TIME_STEP]


def regular_step(values: np.ndarray, axis: str) -> float:
    steps = np.diff(values)
    if steps.size == 0 or steps[0] == 0 or not np.allclose(steps, steps[0]):
        raise ValueError(f"{axis} coordinates must be regularly spaced and strictly monotonic.")
    return abs(float(steps[0]))


@dataclass(frozen=True)
class Layer:
    variable: Any
    time_dimension: str
    y_dimension: str
    x_dimension: str
    x: np.ndarray
    y: np.ndarray
    cell_x: float
    cell_y: float
    reverse_x: bool
    reverse_y: bool
    transpose_order: tuple[int, int]
    crs: Any

    @property
    def left(self) -> float:
        return float(self.x[0]) - self.cell_x / 2

    @property
    def bottom(self) -> float:
        return float(self.y[0]) - self.cell_y / 2

    @property
    def width(self) -> float:
        return self.x.size * self.cell_x

    @property
    def height(self) -> float:
        return self.y.size * self.cell_y


def prepare_layer(dataset: Dataset, name: str) -> Layer:
    if name not in dataset.variables:
        raise ValueError(f"Variable {name!r} not found in {dataset.filepath()}.")
    variable = dataset.variables[name]
    time_dimension = dataset.variables[TIME_VARIABLE].dimensions[0]
    if time_dimension not in variable.dimensions or variable.ndim != 3:
        raise ValueError(f"Variable {name!r} must have one time and two spatial dimensions.")
    y_dimension, x_dimension = spatial_dimensions(dataset, variable, time_dimension)
    x_coordinate = dataset.variables[coordinate_variable_name(dataset, x_dimension, None)]
    y_coordinate = dataset.variables[coordinate_variable_name(dataset, y_dimension, None)]
    x_values = np.asarray(x_coordinate[:], dtype=np.float64)
    y_values = np.asarray(y_coordinate[:], dtype=np.float64)
    cell_x = regular_step(x_values, "X")
    cell_y = regular_step(y_values, "Y")
    reverse_x = bool(x_values[0] > x_values[-1])
    reverse_y = bool(y_values[0] > y_values[-1])
    remaining = [dimension for dimension in variable.dimensions if dimension != time_dimension]
    return Layer(
        variable=variable,
        time_dimension=time_dimension,
        y_dimension=y_dimension,
        x_dimension=x_dimension,
        x=x_values[::-1] if reverse_x else x_values,
        y=y_values[::-1] if reverse_y else y_values,
        cell_x=cell_x,
        cell_y=cell_y,
        reverse_x=reverse_x,
        reverse_y=reverse_y,
        transpose_order=(remaining.index(y_dimension), remaining.index(x_dimension)),
        crs=resolve_crs(dataset, variable, x_coordinate, y_coordinate),
    )


def read_field(layer: Layer, position: int) -> np.ndarray:
    indexers = tuple(position if dimension == layer.time_dimension else slice(None)
                     for dimension in layer.variable.dimensions)
    data = np.ma.filled(
        np.ma.transpose(np.ma.asarray(layer.variable[indexers]), axes=layer.transpose_order).astype(np.float64),
        np.nan,
    )
    if layer.reverse_y:
        data = data[::-1, :]
    if layer.reverse_x:
        data = data[:, ::-1]
    return data


def read_series(layer: Layer, row_index: int, column_index: int) -> np.ndarray:
    raw_row = layer.y.size - 1 - row_index if layer.reverse_y else row_index
    raw_column = layer.x.size - 1 - column_index if layer.reverse_x else column_index
    indexers = []
    for dimension in layer.variable.dimensions:
        if dimension == layer.time_dimension:
            indexers.append(slice(None))
        elif dimension == layer.y_dimension:
            indexers.append(raw_row)
        else:
            indexers.append(raw_column)
    return np.ma.filled(np.ma.asarray(layer.variable[tuple(indexers)]).astype(np.float64), np.nan)


def merge_moments(count: int, mean: float, m2: float, values: np.ndarray) -> tuple[int, float, float]:
    batch_count = values.size
    batch_mean = float(np.sum(values, dtype=np.float64)) / batch_count
    batch_m2 = float(np.sum((values - batch_mean) ** 2, dtype=np.float64))
    total = count + batch_count
    delta = batch_mean - mean
    return total, mean + delta * batch_count / total, m2 + batch_m2 + delta * delta * count * batch_count / total


def difference_palette(low: float, high: float) -> list[str]:
    values = np.linspace(low, high, 256)
    normalized = np.zeros_like(values)
    if low < 0:
        normalized[values < 0] = values[values < 0] / abs(low)
    if high > 0:
        normalized[values > 0] = values[values > 0] / high
    positions = 0.5 + 0.5 * np.sign(normalized) * np.abs(normalized) ** 0.6
    return [to_hex(color) for color in colormaps["RdBu"](positions)]


@dataclass(frozen=True)
class Comparison:
    label_a: str
    label_b: str
    layer_a: Layer
    layer_b: Layer
    times: np.ndarray
    positions_a: np.ndarray
    positions_b: np.ndarray
    color_limit: float


def pair_label(pair: tuple[str, str]) -> str:
    return f"{pair[0]} minus {pair[1]}"


def load_comparison(datasets: dict[str, Dataset], indexes: dict[str, dict[datetime, int]],
                    pair: tuple[str, str], variable: str) -> Comparison:
    label_a, label_b = pair
    layer_a = prepare_layer(datasets[label_a], variable)
    layer_b = prepare_layer(datasets[label_b], variable)
    same_grid = (layer_a.x.shape == layer_b.x.shape and layer_a.y.shape == layer_b.y.shape
                 and np.allclose(layer_a.x, layer_b.x) and np.allclose(layer_a.y, layer_b.y)
                 and layer_a.crs == layer_b.crs)
    if not same_grid:
        raise ValueError(f"{label_a!r} and {label_b!r} are not on the same grid; resample before comparing.")

    common = select_timestamps(sorted(set(indexes[label_a]) & set(indexes[label_b])))
    if not common:
        raise ValueError(f"No common timestamps for {label_a!r} and {label_b!r} in the selected range.")
    positions_a = [indexes[label_a][timestamp] for timestamp in common]
    positions_b = [indexes[label_b][timestamp] for timestamp in common]

    count, mean, m2 = 0, 0.0, 0.0
    for position_a, position_b in tqdm(zip(positions_a, positions_b), total=len(common),
                                       desc=f"{variable}: {label_a} minus {label_b}", unit="timestep"):
        difference = read_field(layer_a, position_a) - read_field(layer_b, position_b)
        valid = difference[np.isfinite(difference)]
        if valid.size:
            count, mean, m2 = merge_moments(count, mean, m2, valid)
    if count == 0:
        raise ValueError(f"No overlapping valid values for {label_a!r} and {label_b!r}.")

    standard_deviation = float(np.sqrt(max(0.0, m2 / count)))
    color_limit = max(abs(mean - OUTLIER_STD_DEVS * standard_deviation),
                      abs(mean + OUTLIER_STD_DEVS * standard_deviation))
    return Comparison(
        label_a=label_a,
        label_b=label_b,
        layer_a=layer_a,
        layer_b=layer_b,
        times=np.array(common, dtype="datetime64[ms]"),
        positions_a=np.array(positions_a, dtype=np.int64),
        positions_b=np.array(positions_b, dtype=np.int64),
        color_limit=float(color_limit) or 0.5,
    )


def get_comparison(datasets: dict[str, Dataset], indexes: dict[str, dict[datetime, int]],
                   cache: dict[tuple[tuple[str, str], str], Comparison],
                   pair: tuple[str, str], variable: str) -> Comparison:
    key = (pair, variable)
    if key not in cache:
        cache[key] = load_comparison(datasets, indexes, pair, variable)
    return cache[key]


def build_document(doc, datasets, indexes, cache):
    pairs = {pair_label(pair): pair for pair in COMPARISON_PAIRS}
    doc.title = "Run comparison"
    state: dict[str, Optional[Comparison]] = {"comparison": None}

    comparison_select = Select(title="Comparison", value=next(iter(pairs)), options=list(pairs), width=260)
    variable_select = Select(title="Variable", value=VARIABLES[0], options=list(VARIABLES), width=150)
    slider = Slider(start=0, end=1, value=0, step=1, title="Time index",
                    sizing_mode="stretch_width", align="center")
    status = Div(text="Click a map pixel to view its history.", sizing_mode="stretch_width")
    time_label = Div(text="", sizing_mode="stretch_width", styles={"text-align": "center"})

    mapper = LinearColorMapper(palette=difference_palette(-1, 1), low=-1, high=1, nan_color="#eeeeee")
    image_source = ColumnDataSource(data=dict(image=[np.zeros((1, 1))], x=[0.0], y=[0.0], dw=[1.0], dh=[1.0]))
    marker_source = ColumnDataSource(data=dict(x=[], y=[]))
    series_source = ColumnDataSource(data=dict(time=[], a=[], b=[], difference=[]))

    map_title = Title(text="Difference")
    map_x_range = Range1d(start=0, end=1)
    map_y_range = Range1d(start=0, end=1)
    map_plot = figure(title=map_title, frame_width=MAP_WIDTH, frame_height=MAP_WIDTH,
                      x_range=map_x_range, y_range=map_y_range,
                      x_axis_label="Easting (m)", y_axis_label="Northing (m)", match_aspect=True,
                      tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
    map_plot.xaxis.ticker = BasicTicker(desired_num_ticks=3)
    map_plot.xaxis.formatter = NumeralTickFormatter(format="0,0")
    image_renderer = map_plot.add_glyph(image_source, Image(image="image", x="x", y="y", dw="dw", dh="dh",
                                                            color_mapper=mapper))
    map_plot.scatter(x="x", y="y", source=marker_source, marker="cross", size=16, line_width=3, color="#d62728")
    map_plot.add_tools(HoverTool(renderers=[image_renderer], tooltips=[("Easting", "$x{0.0}"),
                                                                       ("Northing", "$y{0.0}"),
                                                                       ("Difference (m)", "@image{0.00}")]))
    map_plot.add_layout(ColorBar(color_mapper=mapper, title="m"), "right")

    elevation_title = Title(text="Elevation at selected pixel")
    difference_title = Title(text="Difference at selected pixel")
    elevation_plot = figure(title=elevation_title, width=700, height=300, sizing_mode="stretch_width",
                            x_axis_type="datetime", y_axis_label="Elevation (m)",
                            tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
    elevation_plot.line("time", "a", source=series_source, color="#157a73", line_width=2, legend_label="A")
    elevation_plot.line("time", "b", source=series_source, color="#cc6a27", line_width=2, legend_label="B")
    elevation_plot.legend.location = "top_left"
    difference_plot = figure(title=difference_title, width=700, height=280,
                             sizing_mode="stretch_width", x_axis_type="datetime", x_range=elevation_plot.x_range,
                             y_axis_label="Difference (m)", tools="pan,wheel_zoom,box_zoom,reset,save",
                             active_scroll="wheel_zoom")
    difference_plot.line("time", "difference", source=series_source, color="#b63e45", line_width=2)
    time_markers = [Span(location=0, dimension="height", line_color="#4a4a4a", line_dash="dashed")
                    for _ in range(2)]
    elevation_plot.add_layout(time_markers[0])
    difference_plot.add_layout(time_markers[1])

    def show_frame(index):
        comparison = state["comparison"]
        if comparison is None:
            return
        index = max(0, min(len(comparison.times) - 1, int(index)))
        layer = comparison.layer_a
        frame = (read_field(layer, int(comparison.positions_a[index]))
                 - read_field(comparison.layer_b, int(comparison.positions_b[index])))
        image_source.data = dict(image=[frame], x=[layer.left], y=[layer.bottom], dw=[layer.width], dh=[layer.height])
        marker_time = int(comparison.times[index].astype(np.int64))
        for marker in time_markers:
            marker.location = marker_time
        time_label.text = str(comparison.times[index])[:16].replace("T", " ")

    def apply_selection():
        try:
            comparison = get_comparison(datasets, indexes, cache, pairs[comparison_select.value],
                                        variable_select.value)
        except ValueError as error:
            status.text = f"Cannot load selection: {error}"
            return
        state["comparison"] = comparison
        layer = comparison.layer_a
        map_x_range.start, map_x_range.end = layer.left, layer.left + layer.width
        map_y_range.start, map_y_range.end = layer.bottom, layer.bottom + layer.height
        map_plot.frame_height = round(MAP_WIDTH * layer.height / layer.width)
        map_title.text = f"{pair_label((comparison.label_a, comparison.label_b))}: {variable_select.value}"
        elevation_title.text = f"A = {comparison.label_a}, B = {comparison.label_b}: elevation at selected pixel"
        difference_title.text = f"{pair_label((comparison.label_a, comparison.label_b))} at selected pixel"
        mapper.palette = difference_palette(-comparison.color_limit, comparison.color_limit)
        mapper.low, mapper.high = -comparison.color_limit, comparison.color_limit
        slider.end = len(comparison.times) - 1
        slider.value = 0
        marker_source.data = dict(x=[], y=[])
        series_source.data = dict(time=[], a=[], b=[], difference=[])
        status.text = (f"Fixed color range: +/-{comparison.color_limit:.2f} m "
                       f"({OUTLIER_STD_DEVS:g} sigma); click a map pixel to view its history.")
        show_frame(0)

    def select_pixel(event):
        comparison = state["comparison"]
        if comparison is None:
            return
        layer = comparison.layer_a
        column_index = int(np.floor((event.x - layer.left) / layer.cell_x))
        row_index = int(np.floor((event.y - layer.bottom) / layer.cell_y))
        if not (0 <= row_index < layer.y.size and 0 <= column_index < layer.x.size):
            status.text = "Click inside the raster grid."
            return
        a = read_series(layer, row_index, column_index)[comparison.positions_a]
        b = read_series(comparison.layer_b, row_index, column_index)[comparison.positions_b]
        difference = a - b
        if not np.isfinite(difference).any():
            status.text = "This pixel has no valid data for the selected comparison."
            return
        marker_source.data = dict(x=[layer.left + (column_index + 0.5) * layer.cell_x],
                                  y=[layer.bottom + (row_index + 0.5) * layer.cell_y])
        series_source.data = dict(time=comparison.times, a=a, b=b, difference=difference)
        status.text = (f"Pixel: row {row_index + 1} from south, column {column_index + 1} from west; "
                       f"A = {comparison.label_a}, B = {comparison.label_b}")

    comparison_select.on_change("value", lambda attr, old, new: apply_selection())
    variable_select.on_change("value", lambda attr, old, new: apply_selection())
    slider.on_change("value_throttled", lambda attr, old, new: show_frame(new))
    map_plot.on_event(Tap, select_pixel)
    apply_selection()

    controls = row(comparison_select, variable_select, align="center")
    map_column = column(slider, time_label, map_plot, sizing_mode="stretch_width")
    charts = column(status, elevation_plot, difference_plot, sizing_mode="stretch_width")
    plots = row(map_column, charts, spacing=20, sizing_mode="stretch_width")
    title = Div(text="<h2>Run comparison</h2>", sizing_mode="stretch_width", styles={"text-align": "center"})
    doc.add_root(column(title, controls, plots, sizing_mode="stretch_width", align="center"))


def create_dashboard_server(datasets, indexes, cache, port):
    def stop_if_no_sessions():
        if not server.get_sessions("/"):
            print("Dashboard closed; stopping server.", flush=True)
            server.stop()
            server.io_loop.stop()

    def on_session_destroyed(session_context):
        server.io_loop.add_callback(stop_if_no_sessions)

    def initialize_document(doc):
        build_document(doc, datasets, indexes, cache)
        doc.on_session_destroyed(on_session_destroyed)

    app = Application(FunctionHandler(initialize_document), DocumentLifecycleHandler())
    server = Server({"/": app}, address="127.0.0.1", port=port,
                    allow_websocket_origin=[f"localhost:{port}", f"127.0.0.1:{port}"],
                    check_unused_sessions_milliseconds=1000, unused_session_lifetime_milliseconds=2000)
    return server


# -----------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------


def main() -> None:
    for _, path in INPUT_DATASETS:
        if not path.is_file():
            raise FileNotFoundError(f"Input not found: {path}.")
    with ExitStack() as stack:
        datasets = {label: stack.enter_context(Dataset(path, "r")) for label, path in INPUT_DATASETS}
        indexes = {label: index_dataset(dataset) for label, dataset in datasets.items()}
        cache: dict[tuple[tuple[str, str], str], Comparison] = {}
        server = create_dashboard_server(datasets, indexes, cache, PORT)
        server.start()
        print(f"Dashboard: http://localhost:{PORT}/", flush=True)
        server.show("/")
        server.io_loop.start()


if __name__ == "__main__":
    main()
