"""Download SimJEB (Harvard Dataverse) and DeepJEB++ (Hugging Face) into data/.

Resumable: rerun the same command after a stop and it continues from the partial file.
Every file is checked against the size and checksum the server publishes.

Usage:  python -I download_data.py simjeb
        python -I download_data.py deepjebpp
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

DV = "https://dataverse.harvard.edu"
DV_DOI = "doi:10.7910/DVN/XFUWJG"
HF_REPO = "KAIST-SmartDesignLab/DeepJEB-PP"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


# Harvard Dataverse refuses Python's default client (403) but serves curl, its documented tool.
def curl_json(url):
    out = subprocess.run(["curl", "-sS", "-L", "--fail", url], capture_output=True, check=True)
    return json.loads(out.stdout)


def curl_fetch(url, path, size, log):
    part = path + ".part"
    for attempt in range(1, 31):
        if size and os.path.exists(part) and os.path.getsize(part) >= size:
            break
        r = subprocess.run(["curl", "-sS", "-L", "--fail", "-C", "-", "-o", part, url])
        if r.returncode == 0 and (not size or os.path.getsize(part) >= size):
            break
        log(f"  retry {attempt} for {os.path.basename(path)}: curl exit {r.returncode}")
        time.sleep(min(60, 5 * attempt))
    else:
        raise RuntimeError(f"gave up on {path}")
    os.replace(part, path)


def simjeb_files():
    """Everything except the Altair .h3d results (same fields as the CSV results)."""
    rows = curl_json(f"{DV}/api/datasets/:persistentId/versions/:latest/files?persistentId={DV_DOI}")["data"]
    out = []
    for row in rows:
        f = row["dataFile"]
        if "(h3d)" in f["filename"]:
            continue
        if f.get("originalFileName"):  # ingested table: fetch the file as uploaded
            out.append((f"{DV}/api/access/datafile/{f['id']}?format=original", f["originalFileName"],
                        f.get("originalFileSize"), "md5", f["md5"]))
        else:
            out.append((f"{DV}/api/access/datafile/{f['id']}", f["filename"], f["filesize"], "md5", f["md5"]))
    return os.path.join(ROOT, "SimJEB"), out


def deepjebpp_files():
    """Main branch (v1.1 fields, torsion about z), pinned to its current commit.
    The torsion patch archive and script are only for v1.0 users, so they are skipped."""
    sha = get_json(f"https://huggingface.co/api/datasets/{HF_REPO}")["sha"]
    tree = get_json(f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{sha}?recursive=true")
    skip = {"3_fea_fields_torsion_z_v1.1.tar.gz", "apply_torsion_patch.py"}
    out = []
    for e in tree:
        if e["type"] != "file" or e["path"] in skip:
            continue
        lfs = e.get("lfs")
        out.append((f"https://huggingface.co/datasets/{HF_REPO}/resolve/{sha}/{e['path']}", e["path"],
                    e["size"], "sha256" if lfs else None, lfs["oid"] if lfs else None))
    dest = os.path.join(ROOT, "DeepJEB-PP")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "REVISION.txt"), "w") as fh:
        fh.write(f"{HF_REPO} commit {sha}\n")
    return dest, out


def checksum(path, kind):
    h = hashlib.new(kind)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, size, log):
    part = path + ".part"
    for attempt in range(1, 31):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if size and have >= size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                mode = "ab" if have else "wb"
                t0, last, got = time.time(), time.time(), 0
                with open(part, mode) as fh:
                    for block in iter(lambda: r.read(1 << 22), b""):
                        fh.write(block)
                        got += len(block)
                        if time.time() - last > 60:
                            done = have + got
                            rate = got / (time.time() - t0) / 1e6
                            pct = f"{100 * done / size:.1f}%" if size else ""
                            log(f"  {os.path.basename(path)}: {done / 1e9:.2f} GB {pct} at {rate:.1f} MB/s")
                            last = time.time()
            if not size or os.path.getsize(part) >= size:
                break
        except Exception as exc:  # network drop: resume from the partial file
            log(f"  retry {attempt} for {os.path.basename(path)}: {exc}")
            time.sleep(min(60, 5 * attempt))
    else:
        raise RuntimeError(f"gave up on {path}")
    os.replace(part, path)


def main(which):
    dest, files = {"simjeb": simjeb_files, "deepjebpp": deepjebpp_files}[which]()
    os.makedirs(dest, exist_ok=True)
    logf = open(os.path.join(dest, "download.log"), "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    total = sum(s or 0 for _, _, s, _, _ in files)
    log(f"{which}: {len(files)} files, {total / 1e9:.1f} GB -> {os.path.abspath(dest)}")
    for url, name, size, kind, digest in files:
        path = os.path.join(dest, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and (not size or os.path.getsize(path) == size):
            log(f"have {name}")
            continue
        log(f"get {name} ({(size or 0) / 1e9:.2f} GB)")
        (curl_fetch if which == "simjeb" else fetch)(url, path, size, log)
        if size and os.path.getsize(path) != size:
            raise RuntimeError(f"{name}: size {os.path.getsize(path)} != {size}")
        if kind and checksum(path, kind) != digest:
            os.remove(path)
            raise RuntimeError(f"{name}: {kind} mismatch, file removed; rerun to fetch again")
        log(f"ok {name}")
    log(f"{which}: all files downloaded and checked")


if __name__ == "__main__":
    main(sys.argv[1])
