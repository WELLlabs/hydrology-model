from math import ceil
from pathlib import Path
from netCDF4 import Dataset

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

DIRECTORY = Path(__file__).resolve().parent / "ini_2"
INPUT_FILES = [DIRECTORY / f"OBF_hourly_grid_r{run}.nc" for run in (1, 2, 3)]
OUTPUT_SUFFIX = "_spatial"
OVERWRITE = True
SPATIAL_CHUNK = 16
TIME_VARIABLE = "time"

# -----------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------


def copy_attributes(source, destination, excluded=()):
    for name in source.ncattrs():
        if name not in excluded:
            destination.setncattr(name, source.getncattr(name))


def is_spatial_series(variable, time_dimension):
    return variable.ndim == 3 and variable.dimensions[0] == time_dimension


def convert_file(input_path, output_path, overwrite=False):
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if input_path == output_path:
        raise ValueError("The source and output must be different files.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Set OVERWRITE to True to replace it.")
    temporary_path = output_path.with_name(output_path.name + ".partial")
    if temporary_path.exists():
        raise FileExistsError(f"Temporary output already exists: {temporary_path}")

    try:
        with Dataset(input_path) as source, Dataset(temporary_path, "w", format="NETCDF4") as output:
            copy_attributes(source, output)
            time_dimension = source.variables[TIME_VARIABLE].dimensions[0]
            for name, dimension in source.dimensions.items():
                output.createDimension(name, None if dimension.isunlimited() else len(dimension))

            for name, variable in source.variables.items():
                variable.set_auto_maskandscale(False)
                fill_value = getattr(variable, "_FillValue", None)
                if is_spatial_series(variable, time_dimension):
                    time_length, ny, nx = variable.shape
                    chunksizes = (time_length, min(SPATIAL_CHUNK, ny), min(SPATIAL_CHUNK, nx))
                    target = output.createVariable(name, variable.datatype, variable.dimensions,
                                                   fill_value=fill_value, zlib=True, complevel=4,
                                                   shuffle=True, chunksizes=chunksizes)
                else:
                    target = output.createVariable(name, variable.datatype, variable.dimensions,
                                                   fill_value=fill_value)
                copy_attributes(variable, target, ("_FillValue",))
                target.set_auto_maskandscale(False)

                if variable.ndim == 0:
                    target.assignValue(variable.getValue())
                elif not is_spatial_series(variable, time_dimension):
                    target[:] = variable[:]
                else:
                    ny, nx = variable.shape[1:]
                    tiles_total = ceil(ny / SPATIAL_CHUNK) * ceil(nx / SPATIAL_CHUNK)
                    tiles_done = 0
                    for y_start in range(0, ny, SPATIAL_CHUNK):
                        y_slice = slice(y_start, min(y_start + SPATIAL_CHUNK, ny))
                        for x_start in range(0, nx, SPATIAL_CHUNK):
                            x_slice = slice(x_start, min(x_start + SPATIAL_CHUNK, nx))
                            target[:, y_slice, x_slice] = variable[:, y_slice, x_slice]
                            tiles_done += 1
                            print(f"\r{name}: {tiles_done:,} / {tiles_total:,} tiles", end="", flush=True)
                    print()
        temporary_path.replace(output_path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise
    print(f"Created {output_path}", flush=True)


def main():
    for input_path in INPUT_FILES:
        if not input_path.is_file():
            raise FileNotFoundError(f"Input not found: {input_path}.")
        output_path = input_path.with_name(f"{input_path.stem}{OUTPUT_SUFFIX}{input_path.suffix}")
        print(f"Converting {input_path.name}", flush=True)
        convert_file(input_path, output_path, OVERWRITE)


# -----------------------------------------------------------------------
# Run Script
# -----------------------------------------------------------------------

if __name__ == "__main__":
    main()
