"""Unpack the downloaded archives next to them. The archives are kept.

DeepJEB-PP: each tar.gz holds one folder (1_surface_meshes/, 2_boundary_conditions/, 3_fea_fields/).
SimJEB: the zips are flat, so each kind goes to its own folder (cad_stp/, fea_fem/, simresults_csv/, ...);
the first and second halves go to the same folder.

Resumable: a finished archive leaves a .done marker and is skipped on the next run.
Stops if the drive gets below 20 GB free.

Usage:  python -I extract_data.py deepjebpp
        python -I extract_data.py simjeb
"""
import glob
import os
import shutil
import sys
import tarfile
import time
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
MIN_FREE = 20e9


def check_space(path):
    free = shutil.disk_usage(path).free
    if free < MIN_FREE:
        raise RuntimeError(f"only {free / 1e9:.1f} GB free, stopping")


def simjeb_folder(zip_name):
    stem = os.path.basename(zip_name)[:-4].replace("SimJEB_", "")
    stem = stem.replace("_firsthalf", "").replace("_secondhalf", "")
    stem = stem.replace("all_", "")
    return stem.replace("_(", "_").replace(")", "")


def main(which):
    base = os.path.join(ROOT, {"deepjebpp": "DeepJEB-PP", "simjeb": "SimJEB"}[which])
    archives = sorted(glob.glob(os.path.join(base, "*.tar.gz")) + glob.glob(os.path.join(base, "*.zip")))
    for arc in archives:
        marker = arc + ".done"
        if os.path.exists(marker):
            print(f"have {os.path.basename(arc)}", flush=True)
            continue
        t0, n = time.time(), 0
        print(f"unpack {os.path.basename(arc)}", flush=True)
        if arc.endswith(".tar.gz"):
            with tarfile.open(arc, "r|gz") as tar:
                for member in tar:
                    tar.extract(member, base, filter="data")
                    n += 1
                    if n % 1000 == 0:
                        check_space(base)
        else:
            dest = os.path.join(base, simjeb_folder(arc))
            with zipfile.ZipFile(arc) as z:
                for member in z.infolist():
                    z.extract(member, dest)
                    n += 1
                    if n % 50 == 0:
                        check_space(base)
        open(marker, "w").close()
        print(f"ok {os.path.basename(arc)}: {n} entries in {time.time() - t0:.0f} s, "
              f"{shutil.disk_usage(base).free / 1e9:.0f} GB free", flush=True)
    print(f"{which}: all archives unpacked", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
