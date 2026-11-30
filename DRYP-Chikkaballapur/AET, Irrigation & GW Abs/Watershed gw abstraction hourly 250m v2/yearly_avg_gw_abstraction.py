from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

BASE_DIR = Path(__file__).resolve().parent
NC_PATH = BASE_DIR / "gw_abstraction_hourly_250m_all_years.nc"
OUT_PATH = BASE_DIR / "gw_abstraction_hourly_avg_by_year.csv"

ds = xr.open_dataset(NC_PATH)
years = np.unique(ds["time"].dt.year.values)

rows = []
for year in years:
    arr = np.abs(ds["gw_abs"].sel(time=str(year)).values.astype(np.float64))

    # Exclude NaN and zero abstraction values.
    valid = np.isfinite(arr) & (arr != 0)
    count = valid.sum(axis=0)
    total = np.where(valid, arr, 0.0).sum(axis=0)

    # Per-pixel time mean of nonzero values; pixels with no nonzero values are NaN.
    with np.errstate(invalid="ignore", divide="ignore"):
        pixel_mean = np.where(count > 0, total / count, np.nan)

    # Spatial mean and std over pixels that have a valid time mean.
    spatial_mean = float(np.nanmean(pixel_mean))
    spatial_std = float(np.nanstd(pixel_mean))
    n_used = int(np.isfinite(pixel_mean).sum())

    rows.append({
        "year": int(year),
        "avg_hourly_abstraction": f"{spatial_mean:.3f}±{spatial_std:.3f}",
        "n_pixels_used": n_used,
    })
    print(rows[-1])

pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
print(f"Saved {OUT_PATH}")
