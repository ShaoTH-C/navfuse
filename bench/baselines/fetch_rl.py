"""Fetch the filter core of robot_localization and the Eigen headers it needs, 1.5 MB, into bench/baselines/build.

    python bench/baselines/fetch_rl.py

rl_original.cpp compiles these files as they are. ros_filter.cpp, the ROS node around the core, is only there to read.
"""

import hashlib
import os
import tarfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BUILD = Path(__file__).parent / "build"
COMMIT = "fea7fc3dcad81c533121e4aa2fb1087a0565d8cc"  # 3.8.4
SOURCES = f"https://raw.githubusercontent.com/cra-ros-pkg/robot_localization/{COMMIT}/"
INCLUDE = "include/robot_localization"
FILES = {
    "LICENSE": "baec7235ef687e028567622e5ef59d5184c70dc03d609039d9ca33ce0695da5a",
    "src/ekf.cpp": "431331568e9cc042aca3fd06f7f70252ec9a70d32e09a47d9dccc1be678b5660",
    "src/filter_base.cpp": "345543a0dd500a65f74d5778d12f7c03259ba58aacb35677e8b8009aaa235bb4",
    "src/filter_utilities.cpp": "d8a845c8e952c0050bd4378469c6e291f1146ad3b804bcd97409b7df31d7ad42",
    "src/ros_filter.cpp": "164b6ac643a9be92c72343fa010728a8486c72861460e45b7a9e798206b37f73",
    f"{INCLUDE}/ekf.hpp": "e2dd574129305d5cf11f0c010b9670362f17ff7cb9b8da2d24ca1205f077e8e6",
    f"{INCLUDE}/filter_base.hpp": "cffe60583b28e304f9a016de35608e4fa8929afebc4cbafbbdfe0a150721affe",
    f"{INCLUDE}/filter_common.hpp": "8b083e3a70f589ba5e226a3457f663244488eabdc73ff2f0368a397aaeb1a088",
    f"{INCLUDE}/filter_utilities.hpp": "c50e04855dad86bb803fe7282db4050f260f2e8725c8d6cac04a5b897fcaea6b",
    f"{INCLUDE}/measurement.hpp": "421add278dc47fa50c091cfa9e66461371f5fbebe9006ef23a9a34e61e81c9f1",
}
EIGEN = "conda-forge/win-64/eigen-3.4.0-h2d74725_0.tar.bz2"
EIGEN_HOSTS = "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/", "https://conda.anaconda.org/"
EIGEN_SHA256 = "0adf15b86f2d130d7772b8a0792febb5e67a9eb2f63191701a94f686000e46d9"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(urls, path, checksum):
    """Returns the number of bytes loaded; continues a partial file, tries the addresses in turn."""
    if path.exists() and sha256(path) == checksum:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    part, loaded, problem = path.with_name(path.name + ".part"), 0, None
    for url in (u for u in urls for _ in range(3)):
        have = part.stat().st_size if part.exists() else 0
        request = Request(url, headers={"User-Agent": "python"} | ({"Range": f"bytes={have}-"} if have else {}))
        try:
            with urlopen(request, timeout=40) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                size = f.tell() + int(r.headers["Content-Length"])
                while block := r.read(1 << 16):
                    loaded += f.write(block)
        except OSError as e:
            problem = e
            if isinstance(e, HTTPError):
                part.unlink(missing_ok=True)
            continue
        if part.stat().st_size < size:
            problem = "connection closed early"
            continue
        if sha256(part) == checksum:
            part.replace(path)
            return loaded
        problem = "wrong checksum"
        part.unlink()
    raise SystemExit(f"{path.name}: {problem}")


def unpack(archive, folder):
    with tarfile.open(archive) as tar:
        for member in tar:
            _, found, name = member.name.partition("include/eigen3/Eigen/")
            if found and member.isfile():
                target = folder / "Eigen" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())


def main():
    loaded = sum(fetch([SOURCES + name], BUILD / "robot_localization" / name, sha) for name, sha in FILES.items())
    archive = BUILD / "eigen.tar.bz2"
    loaded += fetch([host + EIGEN for host in EIGEN_HOSTS], archive, EIGEN_SHA256)
    if not (BUILD / "eigen/Eigen/Dense").exists():
        unpack(archive, BUILD / "eigen")
    if loaded and "NAVFUSE_DATA" in os.environ:
        with open(Path(os.environ["NAVFUSE_DATA"]) / "ledger.tsv", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{loaded}\trobot_localization {COMMIT[:7]}, eigen 3.4.0\n")
    print(f"{loaded / 1e6:.2f} MB loaded, everything is in {BUILD}")


if __name__ == "__main__":
    main()
