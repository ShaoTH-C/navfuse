"""Coverage of the smoother's 95 % ellipse on the benchmark sessions, protocol in bench/README.md.

    python bench/covariance.py
"""

import json

import numpy as np

from common import CHI2_95, DEVELOPMENT, HERE, SESSIONS, nf, nis, sessions


def measure(log, truth, model):
    track = nf.smooth(log, gnss_model=model)
    e = nf.metrics.errors(track.at(truth.t), truth.xy)
    return dict(median=float(np.median(e)), rmse=float(np.sqrt((e**2).mean())), nis=nis(track, truth))


def main():
    rows = {name: {m: measure(log, truth, m) for m in ("white", "correlated")} for name, log, truth in sessions()}
    pooled = np.concatenate([rows[name]["white"]["nis"] for name in DEVELOPMENT])
    factor = float(np.quantile(pooled, 0.95) / CHI2_95)
    lines = ["| session | white: median (m) | coverage (%) | correlated: median (m) | coverage (%) | white x factor: coverage (%) |", "|---|--:|--:|--:|--:|--:|"]
    table = []
    for name in SESSIONS:
        w, c = rows[name]["white"], rows[name]["correlated"]
        cov = [float((r <= lim).mean()) for r, lim in ((w["nis"], CHI2_95), (c["nis"], CHI2_95), (w["nis"], CHI2_95 * factor))]
        table.append((w["median"], cov[0], c["median"], cov[1], cov[2], w["rmse"], c["rmse"]))
        mark = " *" if name in DEVELOPMENT else ""
        lines.append(f"| {name}{mark} | {w['median']:.2f} | {100 * cov[0]:.1f} | {c['median']:.2f} | {100 * cov[1]:.1f} | {100 * cov[2]:.1f} |")
    t = np.array(table)
    med = np.median(t, axis=0)
    lines.append(f"| median over sessions | {med[0]:.2f} | {100 * med[1]:.1f} | {med[2]:.2f} | {100 * med[3]:.1f} | {100 * med[4]:.1f} |")
    other = np.array([name not in DEVELOPMENT for name in SESSIONS])
    summary = dict(
        factor=factor,
        median_error_ratio=float(med[2] / med[0]),
        rmse_ratio=float(med[6] / med[5]),
        coverage_correlated=float(med[3]),
        coverage_factor_other7=float(np.median(t[other, 4])),
        coverage_correlated_min=float(t[:, 3].min()),
    )
    lines += [
        "",
        f"Sessions marked * fitted the factor on the white covariance: {factor:.1f}.",
        f"correlated against white, median over sessions: median error x {summary['median_error_ratio']:.3f}, RMSE x {summary['rmse_ratio']:.3f}; "
        f"coverage {100 * med[3]:.1f} %, lowest session {100 * t[:, 3].min():.1f} %.",
        f"white x factor on the seven sessions it was not fitted on: median coverage {100 * summary['coverage_factor_other7']:.1f} %.",
    ]
    text = "\n".join(lines) + "\n"
    (HERE / "results" / "covariance.md").write_text("# Coverage of the smoother's 95 % ellipse\n\n" + text)
    (HERE / "results" / "covariance.json").write_text(json.dumps(dict(summary=summary, sessions=dict(zip(SESSIONS, [list(map(float, r)) for r in table]))), indent=1))
    print(text)


if __name__ == "__main__":
    main()
