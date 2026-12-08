import numpy as np
from pathlib import Path

directory = Path(
    "/scratch/aymerichg/muchisimocks/data/pks_mlib/"
    "pks_p5_n10000_biasnoisenest_p9_n320000_noise_unit_p5_n10000"
)

zero_files = {}
mask = [
    True, False, True, True, False, True, True, True, True, True, True, True,
    True, True, True, True, True, True, True, True, True, True, True, True,
    True, True, True, True, True, True, True, True
]
for xxxx in range(10000):
    for yy in range(32):
        if yy > 0:
            filename = directory / f"pk_{xxxx}_b{yy}{xxxx:04d}.npy"
        else:
            filename = directory / f"pk_{xxxx}_b{xxxx}.npy"

        if xxxx % 1000 == 0 and yy == 0:
            print(f"Checking file: {filename}")

        if not filename.exists():
            print(f"File does not exist: {filename}")
            continue

        try:
            data = np.load(filename, allow_pickle=True).item()

            if np.any(data['pk'][mask] == 0):
                zero_files.setdefault(xxxx, []).append(yy)

        except Exception as e:
            print(f"Error reading {filename}: {e}")

print(f"Found {len(zero_files)} files containing zero values.")

for xxxx, yy_values in zero_files.items():
    print(f"{xxxx}: {yy_values}")