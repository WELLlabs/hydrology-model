from dataclasses import dataclass
from math import ceil
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from netCDF4 import Dataset, num2date
from tqdm import tqdm

# ---- Config ----
HERE = Path(__file__).parent
AET_DIR = HERE.parent
RAINFED_DIR = AET_DIR / "Watershed_rainfed_AET_hourly_250m"
CSV_PATH = HERE / "irr_ref_points.csv"
# Delete this file to re-extract after changing the points or the NetCDFs.
CACHE_PATH = HERE / "irr_ref_points_series.csv"
OUT_PATH = HERE / "irr_ref_points_timeseries.png"
NUM_COLS = 2
FIG_WIDTH_PER_COL = 6.0
FIG_HEIGHT_PER_ROW = 2.8
Y_LABEL = "AET (mm/day)"
BLOCK_HOURS = 240


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    paths: tuple[Path, ...]
    variable: str
    x_name: str
    y_name: str
    color: str
    linewidth: float
    zorder: int


SOURCES = (
    Source(
        key="satellite",
        label="Satellite AET",
        paths=(AET_DIR / "Watershed AET hourly 250m v2" / "watershed_AET_hourly_v2_250m_all_years.nc",),
        variable="aet_250m",
        x_name="x_250m",
        y_name="y_250m",
        color="C0",
        linewidth=0.8,
        zorder=1,
    ),
    Source(
        key="rainfed",
        label="Rainfed AET",
        paths=tuple(sorted(RAINFED_DIR.glob("rainfed_AET_hourly_*.nc"))),
        variable="aet",
        x_name="x",
        y_name="y",
        color="C1",
        linewidth=0.8,
        zorder=2,
    ),
    Source(
        key="irrigation",
        label="Irrigation AET",
        paths=(AET_DIR / "Watershed irrigation AET hourly 250m v2" / "irrigation_AET_hourly_250m_all_years.nc",),
        variable="irr",
        x_name="x",
        y_name="y",
        color="C2",
        linewidth=1.0,
        zorder=3,
    ),
)


# ---- Functions ----
def load_points(csv_path: Path) -> pd.DataFrame:
    points = pd.read_csv(csv_path)
    points.columns = points.columns.str.strip()
    return points[points["type"].str.strip() != "Habitation"].reset_index(drop=True)


def extract_points(nc_path: Path, source: Source, points: pd.DataFrame) -> pd.DataFrame:
    # Coordinates are projected (EPSG:32643); nearest grid cell is taken in the same CRS.
    with Dataset(nc_path) as ds:
        variable = ds.variables[source.variable]
        if variable.dimensions != ("time", source.y_name, source.x_name):
            raise ValueError(f"{source.variable!r} must use dimensions (time, {source.y_name}, {source.x_name})")
        x_coords = np.asarray(ds.variables[source.x_name][:], dtype=np.float64)
        y_coords = np.asarray(ds.variables[source.y_name][:], dtype=np.float64)
        time_variable = ds.variables["time"]
        times = num2date(
            time_variable[:],
            units=time_variable.units,
            calendar=getattr(time_variable, "calendar", "standard"),
            only_use_cftime_datetimes=False,
        )
        x_idx = np.array([np.abs(x_coords - lon).argmin() for lon in points["longitude"]])
        y_idx = np.array([np.abs(y_coords - lat).argmin() for lat in points["latitude"]])
        values = np.empty((variable.shape[0], len(points)), dtype=np.float32)
        # Hourly chunks make per-point reads slow, so read full-grid time blocks once.
        for start in tqdm(range(0, variable.shape[0], BLOCK_HOURS), desc=f"{source.key} {nc_path.name}", unit="block"):
            stop = min(start + BLOCK_HOURS, variable.shape[0])
            frame = np.ma.filled(variable[start:stop, :, :].astype(np.float32), np.nan)
            values[start:stop] = frame[:, y_idx, x_idx]
        columns = {
            f"{source.key}_{point_id}": values[:, column]
            for column, point_id in enumerate(points["id"])
        }
    return pd.DataFrame(columns, index=pd.DatetimeIndex(np.asarray(times, dtype=object), name="time"))


def load_source(source: Source, points: pd.DataFrame) -> pd.DataFrame:
    frames = [extract_points(path, source, points) for path in source.paths]
    return pd.concat(frames).sort_index()


def get_series(points: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    expected = [f"{source.key}_{point_id}" for source in SOURCES for point_id in points["id"]]
    if cache_path.exists():
        cached = pd.read_csv(cache_path, index_col="time", parse_dates=True)
        if set(expected).issubset(cached.columns):
            return cached[expected]
    series = pd.concat([load_source(source, points) for source in SOURCES], axis=1)
    series.to_csv(cache_path)
    return series


def to_daily_depth(series: pd.DataFrame) -> pd.DataFrame:
    # Mean hourly rate x 24 gives daily depth (mm/day) and tolerates partial days.
    return series.resample("D").mean() * 24


def plot_point(ax: Axes, daily: pd.DataFrame, point_id: int, title: str) -> None:
    for source in SOURCES:
        ax.plot(
            daily.index,
            daily[f"{source.key}_{point_id}"].to_numpy(),
            color=source.color,
            linewidth=source.linewidth,
            zorder=source.zorder,
        )
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def build_figure(daily: pd.DataFrame, points: pd.DataFrame, num_cols: int) -> Figure:
    num_rows = ceil(len(points) / num_cols)
    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(FIG_WIDTH_PER_COL * num_cols, FIG_HEIGHT_PER_ROW * num_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat_axes = list(axes.flatten())

    for ax, (_, row) in zip(flat_axes, points.iterrows()):
        title = f"{row['type']} (lon={row['longitude']:.1f}, lat={row['latitude']:.1f})"
        plot_point(ax, daily, int(row["id"]), title)

    for ax in flat_axes[len(points):]:
        ax.set_visible(False)

    for ax in flat_axes[(num_rows - 1) * num_cols:len(points)]:
        ax.set_xlabel("Time")
    for ax in axes[:, 0]:
        ax.set_ylabel(Y_LABEL)

    handles = [
        Line2D([0], [0], color=source.color, linewidth=source.linewidth * 2, label=source.label)
        for source in SOURCES
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(SOURCES), frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


# ---- Run ----
if __name__ == "__main__":
    points_df = load_points(CSV_PATH)
    daily_df = to_daily_depth(get_series(points_df, CACHE_PATH))
    figure = build_figure(daily_df, points_df, NUM_COLS)
    figure.savefig(OUT_PATH, dpi=150)
    print(f"Saved {OUT_PATH}")
    plt.show()
