import argparse
import sys

from . import __version__, io
from .api import smooth


def run_smooth(args):
    log = io.read_log(args.folder, args.lever)
    track = smooth(log)
    io.write_track(args.out, track)
    print(f"{args.out}: {len(track.t)} poses, wheel scale {track.scale:.4f}, yaw bias {track.yaw_bias:.1e} rad/s")


def main(argv=None):
    p = argparse.ArgumentParser(prog="navfuse", description="Smooth planar wheel odometry and position fixes.")
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(required=True, metavar="COMMAND")
    s = commands.add_parser("smooth", help="smooth a whole log", description="Smooth the CSV files of one log.")
    s.add_argument("folder", metavar="FOLDER", help="holds odometry.csv and gnss.csv, poses.csv or both")
    s.add_argument("-o", "--out", default="track.csv", metavar="FILE", help="the track (default: %(default)s)")
    s.add_argument(
        "--lever", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="antenna in the body frame, m"
    )
    s.set_defaults(run=run_smooth)
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"navfuse: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
