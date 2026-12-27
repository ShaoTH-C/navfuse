# NavFuse

**Planar trajectory estimation from wheel odometry, yaw rate and intermittent GNSS.** NavFuse reconstructs a robot's path and estimates wheel scale, gyro bias and slow receiver drift. A Python API and CSV command line share a Rust solver.

In the [simulated drive](examples/simulated_robot.py), the robot loses GNSS for two minutes. When fixes return, they place it about 40 m east of its true position. The forward filter follows the displaced fixes for part of the drive. The offline smoother uses the full log and rejects all 300 of them.

![GNSS outage](docs/drive.png)

*Figure 1. (a) The 15-minute simulated route and all 3,901 GNSS fixes. Open circles mark fixes the smoother rejected. (b) Position error without alignment around the outage (300–420 s) and the offset (420–480 s). Over the full drive, peak error reached 43.81 m for the filter and 2.15 m for the smoother.*

## Run a drive

Build from this checkout with Python 3.10+, stable Rust and a C linker. The Python runtime needs NumPy. The commands below reproduce the drive in Figure 1.

```sh
python -m pip install .
python examples/simulated_robot.py
```

```python
import navfuse as nf

log, truth = nf.sim.drive(seed=1, duration=900, blackouts=[(300, 420)],
                          wrong_clusters=[(420, 480, 40.0, 0.0, 2.0)])
track = nf.smooth(log)
forward = nf.filter(log)
errors = nf.metrics.errors(track.at(truth.t), truth.xy, align=False)
print(nf.metrics.summary(errors))
print(track.scale, track.yaw_bias, track.gnss_error.shape)
```

For a recorded run, give the streams a common clock in seconds. World coordinates are east and north in metres. Positive yaw turns counterclockwise from east. Body axes point forward and left.

```python
log = nf.Log(lever=(0.32, 0.0))             # antenna offset in body axes, m
log.add_odometry(t, dx, dy, dyaw)           # increments since the previous row
log.add_gnss(t_fix, east, north, sigma=3.0)
log.add_pose(t_pose, x, y, yaw, sigma_xy=0.15, sigma_yaw=0.04)
track = nf.smooth(log, stride=5)
```

- Use `add_wheel_gyro(t, vx, vy, gyro_z)` for velocities in m/s and yaw rate in rad/s. Absolute poses are optional.
- The CSV equivalent is `navfuse smooth my_log -o track.csv --lever 0.32 0`. Supply `odometry.csv` plus `gnss.csv`, `poses.csv` or both. Use the argument names above as column headers, with `t` in each file and an optional `sigma` column in `gnss.csv`. [CSV schema](python/navfuse/io.py).
- `track.at(t)` interpolates east and north and holds the endpoints. `track.cov` contains a 3 × 3 covariance per pose. `forward.events` records recovery decisions. The Python filter initializes from a batch of early observations, then processes the log forward. For streaming with a known start pose, use the Rust [Filter](crates/core/src/filter.rs).

## Why estimate receiver drift?

Successive GNSS fixes can share an offset for tens of seconds. Treating every fix as independent gives a slow-moving cluster more influence as the sample rate increases. The default smoother assigns each node a two-dimensional offset $c_k$ alongside the pose $(p_k,\theta_k)$. A single scale $s$ and yaw-rate bias $b$ apply to the entire run.

![Two-pass smoother](docs/model.png)

*Figure 2. The first pass supplies a trajectory for screening fixes. The second couples neighbouring poses and offsets. Wheel scale and yaw bias form the two shared unknowns.*

For body-frame displacement $d_k$ and turn $\Delta\theta_k$ over $\Delta t_k$, the motion prediction and antenna observation are

$$
\hat p_{k+1}=p_k+sR(\theta_k)d_k,\qquad
\hat\theta_{k+1}=\theta_k+\Delta\theta_k-b\Delta t_k,
\qquad z_j=p(t_j)+R(\theta(t_j))\ell+c(t_j)+\epsilon_j.
$$

The drift follows $c_{k+1}=a_k c_k+\eta_k$ with $a_k=\exp(-\Delta t_k/\tau)$ and $\operatorname{Cov}(\eta_k)=\sigma_c^2(1-a_k^2)I$. Gauss–Newton iterations reweight position residuals. A block tridiagonal factorization and a two-variable Schur complement recover the path and marginal pose covariances in linear time for a fixed number of iterations.

### Choosing a GNSS model

| `nf.smooth` option | State per node | Observation noise | Useful when |
|---|---|---|---|
| `gnss_model="correlated"` (default) | Pose and slow offset | `white × sigma_j` plus drift | Fix errors persist across time |
| `gnss_model="white"` | Pose only | `inflate × sigma_j` | Fix errors are independent or already corrected |

The correlated model starts with a white pass. `inflate` therefore influences the initial track and outlier decisions even in correlated mode. Independent simulated errors can favor the simpler model. See [the estimator contract](docs/model.md) for gating, interpolation, defaults and return arrays.

## NCLT results

On 12 [North Campus Long-Term (NCLT)](https://robots.engin.umich.edu/nclt/) sessions, the median aligned position error was **1.99 m** for the smoother and **3.02 m** for a tuned robot_localization EKF followed by backward smoothing. On 2013-02-23, the nominal 95% position ellipse covered just **54.5%** of reference samples.

![NCLT comparison](docs/sessions.png)

*Figure 3. Each row compares estimates on the same drive. Panel (a) compares the two offline estimates. Panel (b) changes only the GNSS error model in NavFuse. The dashed line marks nominal coverage.*

Per-session statistics use planar distance to sparse reference samples after a rigid alignment for each method and drive. The table gives the **median across sessions** for each column. GPS outages remain in the score. Only the two smoothers use the entire trajectory for correction.

| Method | Median error (m) | RMSE (m) | Samples over 5 m |
|---|---:|---:|---:|
| robot_localization, tuned EKF | 3.29 | 5.12 | 25.4% |
| NavFuse, forward filter | 2.92 | 4.55 | 22.6% |
| Tuned EKF + Rauch–Tung–Striebel smoothing | 3.02 | 4.46 | 24.8% |
| NavFuse, correlated smoother | **1.99** | **2.38** | **0.7%** |

The reference EKF uses [robot_localization 3.8.4](https://github.com/cra-ros-pkg/robot_localization/tree/fea7fc3dcad81c533121e4aa2fb1087a0565d8cc) with a planar measurement configuration. A 96-setting search selected the filter and smoother settings separately on five sessions. On the other seven, the median paired reduction in median error for the smoother was 36.5%. The full 12-session coverage comparison informed the NavFuse default. These seven sessions are outside baseline tuning only.

Changing NavFuse from white to correlated errors raised median 95% ellipse coverage from 31.1% to 98.4%. Median position error rose on four drives. On 2012-11-04 the forward filter still had a median error of 10.37 m after recovery, compared with 2.06 m for the offline smoother. A planar model also absorbs slopes into wheel scale and cannot follow changes in sensor calibration within a run.

[Session scores](bench/results/nclt.md) · [Coverage](bench/results/covariance.md) · [Protocol and reproduction](bench/README.md)

```sh
python -m pip install ".[test]"
python -m pytest -q
cargo test -p navfuse-core --release
python bench/plots.py
```

The [plot script](bench/plots.py) reruns the simulated drive and reads the included NCLT summaries. Dataset-dependent and upstream EKF tests run when their inputs are present.

## Attribution

NavFuse is distributed under the [MIT license](LICENSE). The University of Michigan publishes NCLT under the Open Database License. The benchmark uses the data separately. See the [upstream license](bench/baselines/LICENSE.robot_localization) for robot_localization.
