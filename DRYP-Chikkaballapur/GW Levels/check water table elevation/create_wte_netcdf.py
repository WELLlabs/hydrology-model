from pathlib import Path
import numpy as np
from netCDF4 import Dataset

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

DIRECTORY = Path(__file__).resolve().parent
INPUT_FILE = DIRECTORY / "OBF_hourly_grid_rainfed.nc"
OUTPUT_FILE = DIRECTORY / "wte_hourly_rainfed.nc"
OVERWRITE = True
TIME_CHUNK = 168
SPATIAL_CHUNK = 16

# -----------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------

def copy_attributes(source, destination, excluded=()):
    for name in source.ncattrs():
        if name not in excluded:
            destination.setncattr(name, source.getncattr(name))


def create_wte_netcdf(input_path, output_path, overwrite=False):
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
            wte = source.variables["wte"]
            if len(wte.dimensions) != 3 or wte.dimensions[0] != "time":
                raise ValueError("WTE must have dimensions (time, y, x).")
            copy_attributes(source, output)
            for name in wte.dimensions:
                output.createDimension(name, len(source.dimensions[name]))
                coordinate = source.variables[name]
                if coordinate.dimensions != (name,):
                    raise ValueError(f"Coordinate {name!r} must be one-dimensional.")
                variable = output.createVariable(name, coordinate.datatype, (name,),
                                                 fill_value=getattr(coordinate, "_FillValue", None))
                copy_attributes(coordinate, variable, ("_FillValue",))
                variable[:] = coordinate[:]

            grid_mapping = getattr(wte, "grid_mapping", None)
            if grid_mapping and grid_mapping in source.variables:
                mapping = source.variables[grid_mapping]
                if mapping.dimensions:
                    raise ValueError("Only scalar grid mapping variables are supported.")
                mapping_output = output.createVariable(grid_mapping, mapping.datatype)
                copy_attributes(mapping, mapping_output, ("_FillValue",))
                mapping_output.assignValue(mapping.getValue())

            chunks = (min(TIME_CHUNK, wte.shape[0]),
                      min(SPATIAL_CHUNK, wte.shape[1]), min(SPATIAL_CHUNK, wte.shape[2]))
            fill_value = np.float32(getattr(wte, "_FillValue", -9999.0))
            result = output.createVariable("wte", "f4", wte.dimensions, fill_value=fill_value,
                                           zlib=True, complevel=4, shuffle=True, chunksizes=chunks)
            copy_attributes(wte, result, ("_FillValue", "scale_factor", "add_offset", "_Unsigned"))
            for start in range(0, wte.shape[0], TIME_CHUNK):
                stop = min(start + TIME_CHUNK, wte.shape[0])
                result[start:stop] = wte[start:stop]
                print(f"\rConverted {stop:,} / {wte.shape[0]:,} hours", end="", flush=True)
            print()
        temporary_path.replace(output_path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise
    print(f"Created {output_path}")


def main():
    create_wte_netcdf(INPUT_FILE, OUTPUT_FILE, OVERWRITE)


# -----------------------------------------------------------------------
# Run Script
# -----------------------------------------------------------------------

if __name__ == "__main__":
    main()