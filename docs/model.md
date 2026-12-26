# Smoother inputs and outputs

`nf.smooth(log, init=None, **config)` accepts a [Log](../python/navfuse/log.py). The [Rust configuration](../crates/core/src/input.rs) and [binding](../crates/py/src/lib.rs) define the complete option set. All times share a clock. Odometry times increase strictly, fix and pose times may repeat. The first odometry row sets time and its increment is ignored.

## Nodes and measurements

For $n$ odometry samples and stride $h$ (default 5), use $N=\lfloor n/h\rfloor$ nodes at indices $0,h,\ldots,(N-1)h$. At least two nodes are required. Optional `init` has shape `(N,3)` and columns east, north, yaw. Without it, the solver uses a seed filter or, with `init_filter=True`, the forward filter. The start heading estimate uses early displacement over up to 40 m.

Body-frame increments compose in SE(2) between nodes. Position, continuous heading and drift are linearly interpolated between adjacent nodes at each observation time before rotating the antenna offset. External poses have no lever arm or drift term. Their angular residual is wrapped and divided by `sigma_yaw`. Their position residual uses `sigma_xy` with no GNSS multiplier.

## Fix processing

1. Set $\sigma_j$ to the fix's positive per-axis sigma or `gnss_sigma` (3 m). The white solve uses three pose variables per node, a positional residual $g_j=p+R(\theta)\ell-z_j$ and an effective standard deviation `inflate × sigma_j` with `inflate=5`.
2. With `gnss_model="correlated"`, start from the white trajectory. Reject a fix once, before iteration, when $\|g_j\|^2 > G [\sigma_c^2 + (w\sigma_j)^2]$. Defaults are `gate` $G=13.8$, `white` $w=0.5$, and $\sigma_c=$ `corr × gnss_sigma` with `corr=4/3`. The latter is a global 4 m scale even if individual sigmas vary.
3. Each node now has five variables. Add the interpolated offset $c$ to $g_j$ and use $w\sigma_j$ as its independent standard deviation. The offset starts with a zero-mean prior of scale $\sigma_c$. Its transition has a 60 s time constant (`tau`). A rejected fix stays out of this pass.

Both solves multiply each normalized position residual by a robust weight $K/(K+\|g_j\|^2/\sigma_j^2)$, with $K=$ `kernel_c` squared times $\max(1,64 \cdot 2^{-i})$ at iteration $i$ and `kernel_c=2.5`. The weight is fixed during one linear solve. The scale and bias priors have means 1 and 0 and standard deviations 0.02 and 0.001 rad/s. `fit_scale=False` or `fit_bias=False` fixes that parameter at its prior mean.

## Returned arrays

| `Track` field | Shape | Meaning |
|---|---|---|
| `t, x, y, yaw` | each `(N,)` | Seconds, east and north in metres, yaw in $(-\pi,\pi]$ |
| `cov` | `(N,3,3)` | Marginal pose covariances at the last linearization |
| `gnss_error` | `(N,2)` or `(0,2)` | Estimated offset in east and north, or empty for white mode |
| `gnss_weight` | `(n_fixes,)` | Last kernel weights, zero for gated fixes and NaN outside the node time span |
| `scale, yaw_bias` | scalars | True distance per wheel distance, measured minus true yaw rate (rad/s) |
| `iters` | scalar | Iterations in the final solve |

The forward `nf.filter(log)` has its own correlated error model and accepts no `gnss_model` option. Its output has one pose per odometry sample, plus time-varying scale and bias. After a GNSS gap it can propagate two hypotheses, scoring whether to trust the new fixes. `mode` equals 0 for one hypothesis, 1 for the dead-reckoning branch and 2 for the branch using the new fixes.
