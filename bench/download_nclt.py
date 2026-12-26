"""Fetch the parts of NCLT sessions that navfuse reads, about 2.7 MB each:
fixes and odometry from the head of the sensor archive, the ground truth thinned to evenly spaced rows.

    python bench/download_nclt.py 2012-06-15 2012-08-20 --out data/nclt
"""

import argparse
import http.client
import os
import tarfile
import time
from pathlib import Path

HOST = "s3.us-east-2.amazonaws.com"
BUCKET = "/nclt.perl.engin.umich.edu"


class Counted:
    def __init__(self, stream):
        self.stream, self.bytes = stream, 0

    def read(self, n):
        data = self.stream.read(n)
        self.bytes += len(data)
        return data


def request(conn, method, path, first=None, last=None):
    headers = {"User-Agent": "python"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    conn.request(method, path, headers=headers)
    r = conn.getresponse()
    if r.status not in (200, 206):
        raise SystemExit(f"{path}: HTTP {r.status}")
    return r


def extract(stream, folder):
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if name in ("gps.csv", "odometry_mu.csv"):
                (folder / name).write_bytes(tar.extractfile(member).read())
            if name == "odometry_mu.csv":
                return
    raise SystemExit(f"{folder}: no odometry_mu.csv in the archive")


def fetch_head(date, folder, limit):
    conn = http.client.HTTPSConnection(HOST, timeout=40)
    body = Counted(request(conn, "GET", f"{BUCKET}/sensor_data/{date}_sen.tar.gz", 0, limit - 1))
    try:
        extract(body, folder)
    finally:
        conn.close()
    return body.bytes


def fetch_range(conn, path, first, last):
    for attempt in range(4):
        try:
            r = request(conn, "GET", path, first, last)
            return r.read(), len(str(r.headers))
        except (http.client.HTTPException, OSError):
            conn.close()
            time.sleep(0.5 * (attempt + 1))
    raise SystemExit(f"{path}: no answer after 4 tries")


def fetch_truth(date, folder, samples):
    path = f"{BUCKET}/ground_truth/groundtruth_{date}.csv"
    conn = http.client.HTTPSConnection(HOST, timeout=40)
    r = request(conn, "HEAD", path)
    r.read()
    size = int(r.headers["Content-Length"])
    rows, used = [], 0
    for i in range(samples):
        start = int((i + 0.5) / samples * (size - 600))
        text, extra = fetch_range(conn, path, start, start + 299)
        used += len(text) + extra
        rows += [line for line in text.split(b"\n")[1:-1] if line.count(b",") == 6][:1]
    conn.close()
    (folder / "gt_sparse.csv").write_bytes(b"\n".join(rows) + b"\n")
    return used


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dates", nargs="+", metavar="DATE")
    p.add_argument("--out", type=Path, default=Path(os.environ.get("NAVFUSE_DATA", "data")) / "nclt")
    p.add_argument("--samples", type=int, default=420, help="ground truth rows per session")
    p.add_argument("--head-bytes", type=int, default=2_600_000, help="upper limit for the sensor archive")
    args = p.parse_args()

    for date in args.dates:
        folder = args.out / date
        folder.mkdir(parents=True, exist_ok=True)
        jobs = [
            ("odometry_mu.csv", "head", fetch_head, args.head_bytes),
            ("gt_sparse.csv", "truth", fetch_truth, args.samples),
        ]
        for name, what, fetch, amount in jobs:
            if (folder / name).exists():
                print(f"{date} {what}: already here")
                continue
            n = fetch(date, folder, amount)
            with open(args.out / "ledger.tsv", "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{n}\t{what} {date}\n")
            print(f"{date} {what}: {n / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
