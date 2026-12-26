# Reproducing the NCLT comparison

The [University of Michigan NCLT dataset](https://robots.engin.umich.edu/nclt/) supplies consumer GPS, odometry and reference poses. Use the sparse sampler below to match the published tables. The reader keeps finite reference rows strictly inside the odometry interval. Range requests select up to 420 rows per session at evenly spaced byte offsets. `NAVFUSE_DATA` points to the parent of `nclt/` and defaults to `data/`.

From the repository root with `pip install ".[test]"`, a C++17 compiler named `g++` and a connection for the two fetch commands, run

```sh
python bench/download_nclt.py 2012-01-08 2012-02-04 2012-03-31 2012-05-11 2012-06-15 2012-08-20 2012-09-28 2012-10-28 2012-11-04 2012-12-01 2013-02-23 2013-04-05
python bench/baselines/fetch_rl.py
python bench/nclt.py
python bench/covariance.py
python bench/plots.py
```

`nclt.py` reads the [frozen settings](baselines/tuned_original.json). To repeat the search, run `python bench/tune_baseline.py` before `nclt.py`. The fetch script verifies the upstream sources and Eigen headers by checksum. `rl_original.cpp` calls the upstream EKF in planar mode and adds an RTS backward pass. To compare the separate planar implementation with those sources run `python bench/compare_cores.py`.

## Sessions and model selection

- Baseline tuning used 2012-02-04, 06-15, 08-20, 09-28 and 2013-04-05. The grid in [rl.py](baselines/rl.py) varies position and yaw process noise, GPS variance and rejection threshold. Of 96 combinations, the minimum geometric mean of session median errors determines the filter and RTS settings separately. The `published` rows use the FusionCore NCLT settings.
- NavFuse development included 2012-03-31, 06-15 and 2013-01-10. Recovery experiments also used 2012-08-20, 12-01 and 2013-02-23. The January 2013 drive is outside the table.
- The twelve-session comparison informed the default GNSS model. The decision rule required at least 85% median ellipse coverage and median error at most 1.03 times the white model. A separate comparison fits a single multiplier to reach 95% pooled coverage on the five baseline development sessions.

## Scoring

Interpolate each method to the reference times and fit a rigid transform per session and method. No scale fitting is allowed. The tables report median planar distance, root mean squared distance and fraction of reference samples over 5 m. The raw GPS column uses only reference samples within 0.3 s of a fix. The [JSON](results/nclt.json) also contains unaligned results. Relative reductions are medians of per-session ratios.

For coverage, rotate each interpolated marginal position covariance with the same alignment and count squared Mahalanobis distances at most 5.991. The [coverage JSON](results/covariance.json) stores one row per drive, in order of white median error, white coverage, correlated median error, correlated coverage, rescaled white coverage, white RMSE and correlated RMSE. Errors are in metres and coverage is a fraction. Alignment and sparse sampling affect these empirical rates.
