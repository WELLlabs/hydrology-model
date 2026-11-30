from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "watershed_ref_well_data.csv"
DRYP_DATA_PATH = SCRIPT_DIR / "DRYP_ref_well_data.csv"
PLOT_PATH = SCRIPT_DIR / "watershed_ref_wells.png"
SAVE_PLOT = True
PLOT_OVERLAP_ONLY = True
N_COLS = 1
SUBPLOT_WIDTH = 8
SUBPLOT_HEIGHT = 2
COMBINED_PATH = SCRIPT_DIR / "ABY-KWRIS-CGWB_Combined.csv"
LOOKUP_PATH = SCRIPT_DIR / "well_id_lookup.json"
SOURCE_COLORS = {"ABY": "tab:blue", "CGWB": "tab:green", "KWRIS": "tab:purple"}

# -----------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------

def load_data(path: Path):
	"""Read the well data with numeric levels and parsed dates, dropping unusable rows."""
	frame = pd.read_csv(path, dtype={"well ID": str}, keep_default_na=False)
	frame["water level"] = -pd.to_numeric(frame["water level"], errors="coerce")
	frame["collection date"] = pd.to_datetime(frame["collection date"], errors="coerce")
	return frame.dropna(subset=["water level", "collection date"])


def load_lookup(path: Path):
	"""Read the well ID lookup JSON written by the build script."""
	with path.open(encoding="utf-8") as file:
		return json.load(file)


def map_ref_wells(ref: pd.DataFrame, lookup: dict):
	"""Map each unique ID of the reference wells to its source and well ID in the reference data."""
	mapping = {}
	for source, well_id in ref[["source", "well ID"]].drop_duplicates().itertuples(index=False):
		for unique_id in lookup["source_to_unique"].get(source, {}).get(well_id, []):
			mapping.setdefault(unique_id, (source, well_id))
	return mapping


def plot_wells(ref: pd.DataFrame, dryp: pd.DataFrame, combined: pd.DataFrame, mapping: dict):
	"""Plot observed data from all sources and DRYP water level time series per unique well as stacked subplots."""
	n_wells = len(mapping)
	n_rows = (n_wells + N_COLS - 1) // N_COLS
	fig, axes = plt.subplots(n_rows, N_COLS, figsize=(SUBPLOT_WIDTH * N_COLS, SUBPLOT_HEIGHT * n_rows), squeeze=False)
	for ax in axes.flat[n_wells:]:
		ax.set_visible(False)
	for ax, (unique_id, (source, well_id)) in zip(axes.flat, mapping.items()):
		ref_well = ref[(ref["source"] == source) & (ref["well ID"] == well_id)].sort_values("collection date")
		village = ref_well["village"].iloc[0]
		well_depth = ref_well["well depth"].iloc[0]
		observed = combined[combined["unique id"] == unique_id].sort_values("collection date")
		dryp_well = dryp[dryp["well ID"] == well_id].sort_values("collection date")
		if PLOT_OVERLAP_ONLY:
			start = max(observed["collection date"].min(), dryp_well["collection date"].min())
			end = min(observed["collection date"].max(), dryp_well["collection date"].max())
			observed = observed[observed["collection date"].between(start, end)]
			dryp_well = dryp_well[dryp_well["collection date"].between(start, end)]
		ax.plot(dryp_well["collection date"], dryp_well["water level"], "-", linewidth=0.8, color="tab:orange", label="DRYP")
		for name, group in observed.groupby("source", sort=False):
			ax.plot(group["collection date"], group["water level"], "o-", markersize=3, linewidth=1, color=SOURCE_COLORS.get(name), label=f"Observed ({name})")
		ax.legend(loc="best")
		ax.set_title(f"{unique_id} - {well_id} - {village} ({int(well_depth)}m)")
		ax.set_ylabel("Water Level Depth (m)")
		ax.invert_yaxis()
		ax.set_xlabel("Date")
		ax.xaxis.set_major_locator(mdates.YearLocator())
		ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
		ax.tick_params(axis="x", labelbottom=True)
		ax.xaxis.set_minor_locator(mdates.MonthLocator())
		ax.grid(True, which="major", alpha=0.8)
		ax.grid(True, which="minor", axis="x", alpha=0.3)
	fig.tight_layout()
	return fig


def main():
	frame = load_data(DATA_PATH)
	dryp = load_data(DRYP_DATA_PATH)
	combined = load_data(COMBINED_PATH)
	mapping = map_ref_wells(frame, load_lookup(LOOKUP_PATH))
	fig = plot_wells(frame, dryp, combined, mapping)
	if SAVE_PLOT:
		fig.savefig(PLOT_PATH, dpi=150)
		print(f"Saved plot to {PLOT_PATH.name}")
	else:
		plt.show()


# -----------------------------------------------------------------------
# Run Script
# -----------------------------------------------------------------------

if __name__ == "__main__":
	main()
