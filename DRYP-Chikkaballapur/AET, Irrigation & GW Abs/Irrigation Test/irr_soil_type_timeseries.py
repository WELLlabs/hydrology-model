from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.figure import Figure
from netCDF4 import Dataset, num2date
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from tqdm import tqdm

# ---- Config ----
HERE = Path(__file__).parent
SOIL_TIF_PATH = HERE / "Soil_Texture.tif"
SOIL_LEGEND_PATH = HERE / "Soil_Map.clr"
NC_PATH = HERE.parent / "Watershed irrigation AET hourly 250m v2" / "irrigation_AET_hourly_250m_all_years.nc"
OUT_CSV_PATH = HERE / "irr_soil_type_timeseries.csv"
OUT_PLOT_PATH = HERE / "irr_soil_type_timeseries.png"
VARIABLE = "irr"
TARGET_CRS = "EPSG:32643"
NODATA = -9999.0
NO_DATA_CLASS = 0
BLOCK_HOURS = 240
Y_LABEL = "Irrigation (mm/hr)"


# ---- Functions ----
def read_legend(legend_path: Path) -> dict[int, str]:
    legend = {}
    for line in legend_path.read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[0].isdigit():
            legend[int(parts[0])] = parts[5].strip()
    return legend


def netcdf_transform(x: np.ndarray, y: np.ndarray) -> Affine:
    dx = abs(x[1] - x[0])
    dy = abs(y[1] - y[0])
    return from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy)


def soil_class_grid(tif_path: Path, transform: Affine, shape: tuple[int, int]) -> np.ndarray:
    with rasterio.open(tif_path) as src:
        source = src.read(1)
        classes = np.zeros(shape, dtype=np.uint8)
        reproject(
            source=source,
            destination=classes,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=NO_DATA_CLASS,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            dst_nodata=NO_DATA_CLASS,
            resampling=Resampling.mode,
        )
    return classes


def calculate_soil_stats(
    nc_path: Path, labels: np.ndarray, legend: dict[int, str], hours: slice = slice(None),
) -> pd.DataFrame:
    flat_labels = labels.ravel()
    order = np.argsort(flat_labels, kind="stable")
    order = order[flat_labels[order] != NO_DATA_CLASS]
    sorted_labels = flat_labels[order]
    present, starts = np.unique(sorted_labels, return_index=True)

    sums, squares, counts = [], [], []
    with Dataset(nc_path, "r") as ds:
        variable = ds.variables[VARIABLE]
        time_variable = ds.variables["time"]
        start_index, stop_index, _ = hours.indices(variable.shape[0])
        for block_start in tqdm(range(start_index, stop_index, BLOCK_HOURS), desc="Hours", unit="block"):
            block_stop = min(block_start + BLOCK_HOURS, stop_index)
            block = np.ma.filled(variable[block_start:block_stop, :, :], np.nan)
            block = block.astype(np.float64).reshape(block_stop - block_start, -1)[:, order]
            valid = np.isfinite(block) & (block != NODATA)
            values = np.where(valid, block, 0.0)
            sums.append(np.add.reduceat(values, starts, axis=1))
            squares.append(np.add.reduceat(values ** 2, starts, axis=1))
            counts.append(np.add.reduceat(valid.astype(np.float64), starts, axis=1))
        times = num2date(
            time_variable[start_index:stop_index],
            time_variable.units,
            getattr(time_variable, "calendar", "standard"),
            only_use_cftime_datetimes=False,
        )

    count = np.vstack(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.vstack(sums) / count
        variance = np.vstack(squares) / count - mean ** 2
    std = np.sqrt(np.clip(variance, 0.0, None))

    columns = {}
    for index, class_id in enumerate(present):
        name = legend[int(class_id)]
        columns[f"{name} mean"] = mean[:, index]
        columns[f"{name} std"] = std[:, index]
    return pd.DataFrame(columns, index=pd.DatetimeIndex(np.asarray(times, dtype=object), name="time"))


def plot_soil_stats(csv_path: Path, out_path: Path) -> Figure:
    stats = pd.read_csv(csv_path, index_col="time", parse_dates=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    for column in stats.columns:
        if column.endswith(" mean"):
            ax.plot(stats.index, stats[column], linewidth=0.5, label=column.removesuffix(" mean"))
    ax.set_xlabel("Time")
    ax.set_ylabel(f"Mean {Y_LABEL}")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Soil type", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.autofmt_xdate()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


# ---- Run ----
if __name__ == "__main__":
    with Dataset(NC_PATH, "r") as ds:
        x_coords = ds.variables["x"][:].astype(np.float64)
        y_coords = ds.variables["y"][:].astype(np.float64)
    legend_map = read_legend(SOIL_LEGEND_PATH)
    grid_transform = netcdf_transform(x_coords, y_coords)
    soil_labels = soil_class_grid(SOIL_TIF_PATH, grid_transform, (len(y_coords), len(x_coords)))
    soil_stats = calculate_soil_stats(NC_PATH, soil_labels, legend_map)
    soil_stats.to_csv(OUT_CSV_PATH, float_format="%.6g")
    print(f"Saved {OUT_CSV_PATH}")
    plot_soil_stats(OUT_CSV_PATH, OUT_PLOT_PATH)
    print(f"Saved {OUT_PLOT_PATH}")
