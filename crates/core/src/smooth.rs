//! Robust batch smoother: one pose per `stride` odometry samples, one wheel scale, one yaw-rate bias.
//! With `GnssModel::Correlated` a node has five unknowns, the pose and the slow part of the GNSS error.

use crate::filter::{filter, FilterConfig};
use crate::init::seed_filter;
use crate::input::{check, finite, span};
use crate::se2::{antenna, compose, step, wrap, Pose};
use crate::tridiag::System;
use crate::{Config, Error, Gnss, GnssModel, Odometry, Poses};

#[derive(Debug, Clone)]
pub struct Smoothed {
    /// node times
    pub t: Vec<f64>,
    /// `(x, y, th)` per node, heading not wrapped
    pub x: Vec<[f64; 3]>,
    /// 3x3 row by row
    pub cov: Vec<[f64; 9]>,
    /// true distance over wheel distance
    pub scale: f64,
    /// measured minus true yaw rate, rad/s
    pub bias: f64,
    /// kernel weight of every fix, 0 for fixes behind `Config::gate`, NaN for fixes outside the nodes
    pub gnss_weight: Vec<f64>,
    /// slow part of the GNSS error at every node, empty with `GnssModel::White`
    pub gnss_error: Vec<[f64; 2]>,
    pub iters: usize,
    /// sum of the squared residuals at the start of every iteration
    pub cost: Vec<f64>,
}

fn pose<const N: usize>(x: &[f64; N]) -> Pose {
    [x[0], x[1], x[2]]
}

fn widen<const N: usize>(v: [f64; 3]) -> [f64; N] {
    std::array::from_fn(|i| if i < 3 { v[i] } else { 0.0 })
}

/// odometry between two nodes
struct Leg {
    u: Pose,
    dt: f64,
    /// inverse sigmas
    w: [f64; 3],
    /// share of the GNSS error that is left after `dt`
    keep: f64,
    /// inverse sigma of what joins it
    fresh: f64,
}

impl Leg {
    fn new(u: &[Pose], dt: f64, cfg: &Config) -> Self {
        let sum = u.iter().fold([0.0; 3], |a, b| compose(&a, b));
        let len: f64 = u.iter().map(|u| u[0].abs()).sum();
        let xy = 1.0 / (cfg.q_xy.powi(2) * len + 1e-4).sqrt();
        let th = 1.0 / (cfg.q_th.powi(2) * (len + sum[2].abs()) + 1e-8).sqrt();
        let keep = (-dt / cfg.tau).exp();
        Leg {
            u: sum,
            dt,
            w: [xy, xy, th],
            keep,
            fresh: 1.0 / (cfg.slow() * (1.0 - keep * keep)).sqrt(),
        }
    }
}

/// position, and maybe heading, seen at the share `a` of the way from node `k` to node `k + 1`
struct Sight {
    k: usize,
    a: f64,
    z: [f64; 2],
    sigma: f64,
    /// multiplies sigma outside the kernel
    factor: f64,
    lever: [f64; 2],
    gnss: bool,
    used: bool,
    /// heading and its sigma
    th: Option<[f64; 2]>,
}

impl Sight {
    fn between<const N: usize>(&self, x: &[[f64; N]]) -> [f64; N] {
        let (k, a) = (self.k, self.a);
        std::array::from_fn(|i| (1.0 - a) * x[k][i] + a * x[k + 1][i])
    }
}

fn locate(nodes: &[f64], t: f64) -> (usize, f64) {
    let k = nodes.partition_point(|&v| v < t).saturating_sub(1);
    (k, (t - nodes[k]) / (nodes[k + 1] - nodes[k]))
}

struct Problem<'a> {
    legs: Vec<Leg>,
    sights: Vec<Sight>,
    cfg: &'a Config,
}

impl<'a> Problem<'a> {
    /// `t` are the times of the nodes. The fixes come first among the sights.
    fn new(t: &[f64], odo: &Odometry, gnss: &Gnss, poses: &Poses, cfg: &'a Config) -> Self {
        let (st, n) = (cfg.stride, t.len());
        let legs = (1..n)
            .map(|k| Leg::new(&odo.u[(k - 1) * st + 1..=k * st], t[k] - t[k - 1], cfg))
            .collect();
        let factor = match cfg.gnss_model {
            GnssModel::White => cfg.inflate,
            GnssModel::Correlated => cfg.white,
        };
        let fixes = span(gnss.t, t[0], t[n - 1]).map(|j| {
            let (k, a) = locate(t, gnss.t[j]);
            let sigma = if gnss.sigma[j] > 0.0 {
                gnss.sigma[j]
            } else {
                cfg.gnss_sigma
            };
            Sight {
                k,
                a,
                z: gnss.z[j],
                sigma,
                factor,
                lever: cfg.lever,
                gnss: true,
                used: true,
                th: None,
            }
        });
        let external = span(poses.t, t[0], t[n - 1]).map(|j| {
            let (k, a) = locate(t, poses.t[j]);
            let ([x, y, th], [sigma, sigma_th]) = (poses.z[j], poses.sigma[j]);
            Sight {
                k,
                a,
                z: [x, y],
                sigma,
                factor: 1.0,
                lever: [0.0; 2],
                gnss: false,
                used: true,
                th: Some([th, sigma_th]),
            }
        });
        Problem {
            legs,
            sights: fixes.chain(external).collect(),
            cfg,
        }
    }

    /// Leaves out the fixes that are farther from the track than the error model allows.
    fn gate<const N: usize>(&mut self, x: &[[f64; N]]) {
        let cfg = self.cfg;
        for at in self.sights.iter_mut().filter(|at| at.gnss) {
            let (h, _) = antenna(&pose(&at.between(x)), at.lever);
            let d2 = (h[0] - at.z[0]).powi(2) + (h[1] - at.z[1]).powi(2);
            at.used = d2 <= cfg.gate * (cfg.slow() + (cfg.white * at.sigma).powi(2));
        }
    }

    /// Normal equations and cost at `x`, `s`, `b`. The kernel weights go to `weight`.
    fn linearize<const N: usize>(
        &self,
        x: &[[f64; N]],
        s: f64,
        b: f64,
        mu: f64,
        weight: &mut [f64],
    ) -> (System<N>, f64) {
        let cfg = self.cfg;
        let mut sys = System::new(x.len(), 2);
        let mut cost = 0.0;
        let free = [f64::from(cfg.fit_scale), f64::from(cfg.fit_bias)];
        for (k, leg) in self.legs.iter().enumerate() {
            let to = step(&pose(&x[k]), &leg.u, leg.dt, s, b);
            for i in 0..3 {
                let w = leg.w[i];
                let r = w * (x[k + 1][i] - to.x[i]);
                let mut j1 = [0.0; N];
                j1[i] = w;
                sys.add(
                    k,
                    &widen(to.dx[i].map(|d| -w * d)),
                    &j1,
                    &[-w * to.dg[i][0] * free[0], -w * to.dg[i][1] * free[1]],
                    r,
                );
                cost += r * r;
            }
            for i in 3..N {
                let w = leg.fresh;
                let r = w * (x[k + 1][i] - leg.keep * x[k][i]);
                let (mut j0, mut j1) = ([0.0; N], [0.0; N]);
                j0[i] = -w * leg.keep;
                j1[i] = w;
                sys.add(k, &j0, &j1, &[], r);
                cost += r * r;
            }
        }
        let c2 = cfg.kernel_c.powi(2) * mu;
        for (at, weight) in self.sights.iter().zip(weight) {
            if !at.used {
                *weight = 0.0;
                continue;
            }
            let (k, a) = (at.k, at.a);
            let here = at.between(x);
            let (h, by_pose) = antenna(&pose(&here), at.lever);
            let mut g = [h[0] - at.z[0], h[1] - at.z[1]];
            let mut jac = by_pose.map(widen::<N>);
            if at.gnss {
                for i in 3..N {
                    g[i - 3] += here[i];
                    jac[i - 3][i] = 1.0;
                }
            }
            let e2 = (g[0] * g[0] + g[1] * g[1]) / at.sigma.powi(2);
            *weight = c2 / (c2 + e2);
            let w = *weight / (at.sigma * at.factor);
            for i in 0..2 {
                sys.add(
                    k,
                    &jac[i].map(|d| (1.0 - a) * w * d),
                    &jac[i].map(|d| a * w * d),
                    &[],
                    w * g[i],
                );
                cost += (w * g[i]).powi(2);
            }
            if let Some([z, sigma]) = at.th {
                let w = 1.0 / sigma;
                let r = w * wrap(here[2] - z);
                let [j0, j1] = [1.0 - a, a].map(|share| widen([0.0, 0.0, share * w]));
                sys.add(k, &j0, &j1, &[], r);
                cost += r * r;
            }
        }
        for i in 3..N {
            sys.diag[0][i][i] += 1.0 / cfg.slow();
            sys.rhs[0][i] -= x[0][i] / cfg.slow();
            cost += x[0][i].powi(2) / cfg.slow();
        }
        for (i, (off, sigma)) in [(s - 1.0, cfg.scale_prior), (b, cfg.bias_prior)]
            .into_iter()
            .enumerate()
        {
            sys.corner[3 * i] += 1.0 / sigma.powi(2) + 1e-9;
            sys.corner_rhs[i] -= off / sigma.powi(2);
            cost += (off / sigma).powi(2);
        }
        for d in &mut sys.diag {
            for i in 0..N {
                d[i][i] += 1e-9;
            }
        }
        (sys, cost)
    }
}

/// Most likely track for a whole log. `init` holds one pose per node, without it a filter provides the start.
/// `GnssModel::Correlated` takes a second pass, `iters` and `cost` belong to that one.
pub fn smooth(
    odo: &Odometry,
    gnss: &Gnss,
    poses: &Poses,
    init: Option<&[[f64; 3]]>,
    cfg: &Config,
) -> Result<Smoothed, Error> {
    match cfg.gnss_model {
        GnssModel::White => estimate::<3>(odo, gnss, poses, init, cfg),
        GnssModel::Correlated => {
            // the error state would follow a wrong cluster and drag the track along
            let white = Config {
                gnss_model: GnssModel::White,
                ..cfg.clone()
            };
            let first = estimate::<3>(odo, gnss, poses, init, &white)?;
            estimate::<5>(odo, gnss, poses, Some(&first.x), cfg)
        }
    }
}

/// `N` unknowns per node
fn estimate<const N: usize>(
    odo: &Odometry,
    gnss: &Gnss,
    poses: &Poses,
    init: Option<&[[f64; 3]]>,
    cfg: &Config,
) -> Result<Smoothed, Error> {
    let st = cfg.stride;
    cfg.check()?;
    check(odo, gnss, poses, st.saturating_mul(2))?;
    let n = odo.t.len() / st;
    let t: Vec<f64> = (0..n).map(|k| odo.t[k * st]).collect();
    let mut problem = Problem::new(&t, odo, gnss, poses, cfg);

    let mut start: Vec<Pose> = match init {
        Some(x) if x.len() != n => return Err(Error::Length { stream: "init" }),
        Some(x) => {
            finite("init", x, 0)?;
            x.to_vec()
        }
        None => {
            let track = if cfg.init_filter {
                let cfg = FilterConfig {
                    lever: cfg.lever,
                    ..FilterConfig::default()
                };
                filter(odo, gnss, poses, &cfg)?.x
            } else {
                seed_filter(odo, gnss, poses, cfg)
            };
            track.into_iter().step_by(st).take(n).collect()
        }
    };
    for k in 1..n {
        let th = start[k - 1][2] + problem.legs[k - 1].u[2];
        start[k][2] = th + wrap(start[k][2] - th);
    }
    let mut x: Vec<[f64; N]> = start.into_iter().map(widen).collect();
    if cfg.gnss_model == GnssModel::Correlated {
        problem.gate(&x);
    }

    let adrift = !problem.sights.iter().any(|at| at.used);
    let mut weight = vec![1.0; problem.sights.len()];
    let (mut s, mut b) = (1.0, 0.0);
    let mut cost = Vec::new();
    loop {
        let mu = (cfg.mu0 * 0.5f64.powi(cost.len() as i32)).max(1.0);
        let (mut sys, now) = problem.linearize(&x, s, b, mu, &mut weight);
        cost.push(now);
        if adrift {
            // nothing absolute in the log, hold the first node
            for i in 0..3 {
                sys.diag[0][i][i] += 1e6;
            }
        }
        let factor = sys
            .factor()
            .or_else(|_| {
                // no heading in the log either when the robot stands still
                sys.diag[0][2][2] += 0.1;
                sys.factor()
            })
            .map_err(|node| Error::Solver { node })?;
        let (dx, dg) = factor.solve(&sys.rhs, &sys.corner_rhs);
        if let Some(node) = dx.iter().position(|d| d.iter().any(|v| !v.is_finite())) {
            return Err(Error::Solver { node });
        }
        let mut largest = 0.0f64;
        for (x, dx) in x.iter_mut().zip(&dx) {
            for i in 0..N {
                x[i] += dx[i];
            }
            largest = pose(dx).iter().fold(largest, |l, d| l.max(d.abs()));
        }
        s += dg[0];
        b += dg[1];
        let iters = cost.len();
        if iters == cfg.max_iters || iters > 9 && largest < cfg.tol {
            let fixes = span(gnss.t, t[0], t[n - 1]);
            let mut gnss_weight = vec![f64::NAN; gnss.t.len()];
            gnss_weight[fixes.clone()].copy_from_slice(&weight[..fixes.len()]);
            let blocks = factor.marginals();
            return Ok(Smoothed {
                t,
                x: x.iter().map(pose).collect(),
                cov: blocks
                    .iter()
                    .map(|c| std::array::from_fn(|i| c[i / 3][i % 3]))
                    .collect(),
                scale: s,
                bias: b,
                gnss_weight,
                gnss_error: x.iter().filter_map(|x| x[3..].try_into().ok()).collect(),
                iters,
                cost,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::init::dead_reckon;
    use crate::testing::{drive, drive_for, rms, Drive, Rng};
    use std::f64::consts::TAU;

    fn run(d: &Drive, cfg: &Config) -> Smoothed {
        smooth(&d.odo(), &d.gnss(), &Poses::default(), None, cfg).unwrap()
    }

    fn error(d: &Drive, s: &Smoothed) -> f64 {
        rms(s.x.iter(), d.truth.iter().step_by(5))
    }

    /// default settings with either model
    fn both() -> [Config; 2] {
        [GnssModel::White, GnssModel::Correlated].map(|gnss_model| Config {
            gnss_model,
            ..Config::default()
        })
    }

    /// The measurement residuals for the unknowns `v` (nodes, scale, bias), the fixes and one pose at the end.
    fn residuals(d: &Drive, seen: &Poses, cfg: &Config, weight: &[f64], v: &[f64]) -> Vec<f64> {
        let slow = cfg.gnss_model == GnssModel::Correlated;
        let size = if slow { 5 } else { 3 };
        let n = v.len() / size;
        let x: Vec<&[f64]> = v.chunks(size).take(n).collect();
        let (s, b) = (v[size * n], v[size * n + 1]);
        let sb = cfg.corr * cfg.gnss_sigma;
        let mut r = vec![(s - 1.0) / cfg.scale_prior, b / cfg.bias_prior];
        if slow {
            r.extend([x[0][3] / sb, x[0][4] / sb]);
        }
        for k in 1..n {
            let (from, to) = (x[k - 1], x[k]);
            let (mut ux, mut uy, mut turn, mut len) = (0.0, 0.0, 0.0f64, 0.0);
            for u in &d.u[5 * k - 4..=5 * k] {
                ux += turn.cos() * u[0] - turn.sin() * u[1];
                uy += turn.sin() * u[0] + turn.cos() * u[1];
                turn += u[2];
                len += u[0].abs();
            }
            let dt = d.t[5 * k] - d.t[5 * k - 5];
            let (sin, cos) = from[2].sin_cos();
            let xy = (cfg.q_xy.powi(2) * len + 1e-4).sqrt();
            let th = (cfg.q_th.powi(2) * (len + turn.abs()) + 1e-8).sqrt();
            r.push((to[0] - from[0] - s * (cos * ux - sin * uy)) / xy);
            r.push((to[1] - from[1] - s * (sin * ux + cos * uy)) / xy);
            r.push((to[2] - from[2] - turn + b * dt) / th);
            if slow {
                let a = (-dt / cfg.tau).exp();
                let new = sb * (1.0 - a * a).sqrt();
                r.extend([3, 4].map(|i| (to[i] - a * from[i]) / new));
            }
        }
        let at = |t: f64| -> Vec<f64> {
            let k = (0..n - 1).rfind(|&k| d.t[5 * k] < t).unwrap();
            let a = (t - d.t[5 * k]) / (d.t[5 * k + 5] - d.t[5 * k]);
            let ends = x[k].iter().zip(x[k + 1]);
            ends.map(|(p, q)| (1.0 - a) * p + a * q).collect()
        };
        for (j, z) in d.zg.iter().enumerate() {
            let x = at(d.tg[j]);
            let (sin, cos) = x[2].sin_cos();
            let [lx, ly] = cfg.lever;
            let mut g = [
                x[0] + cos * lx - sin * ly - z[0],
                x[1] + sin * lx + cos * ly - z[1],
            ];
            if slow {
                g = [g[0] + x[3], g[1] + x[4]];
            }
            let sigma = if d.sg[j] > 0.0 {
                d.sg[j]
            } else {
                cfg.gnss_sigma
            };
            let factor = if slow { cfg.white } else { cfg.inflate };
            r.extend(g.map(|g| weight[j] * g / (sigma * factor)));
        }
        let (x, z, sigma) = (at(seen.t[0]), seen.z[0], seen.sigma[0]);
        r.extend([0, 1].map(|i| weight[d.zg.len()] * (x[i] - z[i]) / sigma[0]));
        // the pose is one turn ahead
        r.push((x[2] - z[2] + TAU) / sigma[1]);
        r
    }

    /// `linearize` on 12 nodes, 6 fixes and a pose against central differences of `residuals`
    fn compare_rows<const N: usize>(cfg: &Config) {
        let mut d = drive(20);
        d.t.truncate(60);
        d.u.truncate(60);
        let pick = [3, 17, 18, 29, 44, 52];
        d.tg = pick.map(|j| d.tg[j]).to_vec();
        d.zg = pick.map(|j| d.zg[j]).to_vec();
        d.zg[3][0] += 9.0;
        d.sg = vec![0.0, 2.0, 0.0, 0.0, 5.0, 0.0];
        let p = d.truth[31];
        let seen = Poses {
            t: &[6.3],
            z: &[[p[0] + 0.3, p[1] - 0.2, p[2] + 0.04 + TAU]],
            sigma: &[[0.5, 0.1]],
        };

        let (n, band) = (12, 12 * N);
        let mut rng = Rng(21);
        let mut v = Vec::new();
        for truth in d.truth.iter().step_by(5).take(n) {
            let off = [0.5, 0.5, 0.05, 2.0, 2.0].map(|size| size * rng.normal());
            v.extend((0..N).map(|i| off[i] + truth.get(i).unwrap_or(&0.0)));
        }
        v.extend([1.03, 1e-3]);
        let t: Vec<f64> = d.t.iter().copied().step_by(5).collect();
        let x = &v.as_chunks::<N>().0[..n];
        let problem = Problem::new(&t, &d.odo(), &d.gnss(), &seen, cfg);
        let mut weight = [0.0; 7];
        let (sys, cost) = problem.linearize(x, v[band], v[band + 1], 2.0, &mut weight);

        let plain = residuals(&d, &seen, cfg, &[1.0; 7], &v);
        let sights = plain[plain.len() - 15..].as_chunks::<2>().0;
        for (j, g) in sights.iter().enumerate() {
            let factor = match cfg.gnss_model {
                _ if j == 6 => 1.0,
                GnssModel::White => cfg.inflate,
                GnssModel::Correlated => cfg.white,
            };
            let e2 = factor.powi(2) * (g[0].powi(2) + g[1].powi(2));
            assert!((weight[j] - 12.5 / (12.5 + e2)).abs() < 1e-12);
        }

        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let r = residuals(&d, &seen, cfg, &weight, &v);
        assert!((cost / dot(&r, &r) - 1.0).abs() < 1e-9);
        let h = 1e-6;
        let column = |p: usize| -> Vec<f64> {
            let [hi, lo] = [h, -h].map(|by| {
                let mut v = v.clone();
                v[p] += by;
                residuals(&d, &seen, cfg, &weight, &v)
            });
            let ends = hi.iter().zip(&lo);
            ends.map(|(hi, lo)| (hi - lo) / (2.0 * h)).collect()
        };
        let jac: Vec<Vec<f64>> = (0..v.len()).map(column).collect();
        let size: Vec<f64> = jac.iter().map(|j| dot(j, j).sqrt()).collect();
        for p in 0..v.len() {
            let f = if p < band {
                sys.rhs[p / N][p % N]
            } else {
                sys.corner_rhs[p - band]
            };
            let off = (f + dot(&jac[p], &r)) / (size[p] * dot(&r, &r).sqrt());
            assert!(off.abs() < 1e-6, "N {N}, right side {p}: {off:e}");
            for q in p..v.len() {
                let a = if p >= band {
                    sys.corner[2 * (p - band) + q - band]
                } else if q >= band {
                    sys.border[2 * p + q - band]
                } else if q / N == p / N {
                    sys.diag[p / N][p % N][q % N]
                } else if q / N == p / N + 1 {
                    sys.upper[p / N][p % N][q % N]
                } else {
                    0.0
                };
                let off = (a - dot(&jac[p], &jac[q])) / (size[p] * size[q]);
                assert!(off.abs() < 1e-6, "N {N}, entry {p} {q}: {off:e}");
            }
        }
    }

    #[test]
    fn normal_equations_match_finite_differences() {
        let [white, correlated] = both().map(|cfg| Config {
            lever: [0.7, -0.4],
            ..cfg
        });
        compare_rows::<3>(&white);
        compare_rows::<5>(&correlated);
    }

    /// share of the true positions inside the 95 % ellipse
    fn inside(d: &Drive, s: &Smoothed) -> f64 {
        let truth = d.truth.iter().step_by(5);
        let hits = s.x.iter().zip(&s.cov).zip(truth).filter(|((x, c), p)| {
            let (dx, dy) = (x[0] - p[0], x[1] - p[1]);
            let nis = c[4] * dx * dx - 2.0 * c[1] * dx * dy + c[0] * dy * dy;
            nis <= 5.99 * (c[0] * c[4] - c[1] * c[1])
        });
        hits.count() as f64 / s.x.len() as f64
    }

    fn correlation(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
        let mean = |v: &[[f64; 2]], c: usize| v.iter().map(|v| v[c]).sum::<f64>() / v.len() as f64;
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for c in 0..2 {
            let (ma, mb) = (mean(a, c), mean(b, c));
            for (a, b) in a.iter().zip(b) {
                ab += (a[c] - ma) * (b[c] - mb);
                aa += (a[c] - ma).powi(2);
                bb += (b[c] - mb).powi(2);
            }
        }
        ab / (aa * bb).sqrt()
    }

    #[test]
    fn covariance_holds_when_the_fixes_drift() {
        let (mut share, mut square) = ([0.0; 2], [0.0; 2]);
        for seed in 1..=8 {
            let mut d = drive_for(4500, seed, 1.5, 0.0..0.0);
            let drift = d.drift(4.0, 60.0, &mut Rng(seed + 200));
            let drift: Vec<[f64; 2]> = drift.into_iter().step_by(5).collect();
            let [white, correlated] = both().map(|cfg| run(&d, &cfg));
            for (i, s) in [&white, &correlated].into_iter().enumerate() {
                share[i] += inside(&d, s) / 8.0;
                square[i] += error(&d, s).powi(2) / 8.0;
            }
            assert!(white.gnss_error.is_empty());
            let r = correlation(&correlated.gnss_error, &drift);
            assert!(r > 0.7, "seed {seed}: {r}");
        }
        assert!(share[0] < 0.6, "{share:?}");
        assert!((0.88..0.99).contains(&share[1]), "{share:?}");
        assert!(square[1] < 1.15f64.powi(2) * square[0], "{square:?}");
    }

    #[test]
    fn follows_the_truth() {
        for seed in 1..=3 {
            let d = drive(seed);
            for cfg in both() {
                let s = run(&d, &cfg);
                assert_eq!(s.x.len(), 600);
                assert_eq!(s.cost.len(), s.iters);
                assert!(s.iters < 25, "no convergence");
                assert!(error(&d, &s) < 2.0, "{} m", error(&d, &s));
                assert!((s.scale - 1.02).abs() < 0.01, "scale {}", s.scale);
                assert!((s.bias - 2e-4).abs() < 1e-4, "bias {}", s.bias);
            }
        }
    }

    #[test]
    fn a_shifted_stretch_of_fixes_is_ignored() {
        for seed in 4..=6 {
            let mut d = drive(seed);
            d.shift(250.0, 310.0, [24.0, 32.0]);
            for cfg in both() {
                let s = run(&d, &cfg);
                assert!(error(&d, &s) < 2.5, "{} m", error(&d, &s));
                let mean = |w: &[f64]| w.iter().sum::<f64>() / w.len() as f64;
                assert!(mean(&s.gnss_weight[1255..1545]) < 0.1);
                assert!(mean(&s.gnss_weight[..1245]) > 0.6);
            }
            let [_, correlated] = both();
            let open = Config {
                gate: 1e12,
                ..correlated
            };
            let e = error(&d, &run(&d, &open));
            assert!(e > 4.0, "{e} m without the gate");
        }
    }

    #[test]
    fn without_fixes_it_is_dead_reckoning() {
        let d = drive(7);
        for cfg in both() {
            let none = (Gnss::default(), Poses::default());
            let s = smooth(&d.odo(), &none.0, &none.1, None, &cfg).unwrap();
            let want = dead_reckon(&d.u, [0.0; 3]);
            assert!(rms(s.x.iter(), want.iter().step_by(5)) < 1e-6);
            assert!((s.scale - 1.0).abs() < 1e-9 && s.bias.abs() < 1e-9);
            assert!(s.cov[599][0] > 100.0 * s.cov[10][0]);
            assert!(s.gnss_error.iter().all(|c| *c == [0.0; 2]));
        }
    }

    #[test]
    fn external_poses_alone() {
        let d = drive(8);
        let (t, z, sigma) = d.sights(&mut Rng(80));
        let poses = Poses {
            t: &t,
            z: &z,
            sigma: &sigma,
        };
        for cfg in both() {
            let s = smooth(&d.odo(), &Gnss::default(), &poses, None, &cfg).unwrap();
            assert!(error(&d, &s) < 0.1, "{} m", error(&d, &s));
            assert!((s.scale - 1.02).abs() < 0.005, "scale {}", s.scale);
            assert!((s.x[300][2] - d.truth[1500][2]).abs() < 0.05);
        }
    }

    #[test]
    fn antenna_ahead_of_the_wheels() {
        let mut d = drive(9);
        d.antenna_ahead(6.0);
        for cfg in both() {
            assert!(error(&d, &run(&d, &cfg)) > 3.0);
            let lever = Config {
                lever: [6.0, 0.0],
                ..cfg
            };
            let e = error(&d, &run(&d, &lever));
            assert!(e < 2.0, "{e} m");
        }
    }

    #[test]
    fn either_first_guess_ends_at_the_same_track() {
        let mut d = drive(15);
        d.blackout(200.0, 260.0);
        for cfg in both() {
            let filter = Config {
                init_filter: true,
                ..cfg.clone()
            };
            let (a, b) = (run(&d, &cfg), run(&d, &filter));
            assert!(cfg.gnss_model != GnssModel::White || a.cost[0] != b.cost[0]);
            assert!(rms(a.x.iter(), b.x.iter()) < 0.02);
        }
    }

    #[test]
    fn fixed_parameters_stay() {
        let d = drive(10);
        for cfg in both() {
            let scale = Config {
                fit_scale: false,
                ..cfg
            };
            let s = run(&d, &scale);
            assert!(s.scale == 1.0 && s.bias != 0.0);
            let neither = Config {
                fit_bias: false,
                ..scale
            };
            let s = run(&d, &neither);
            assert_eq!((s.scale, s.bias), (1.0, 0.0));
        }
    }

    #[test]
    fn standing_still_leaves_the_heading_open() {
        let mut rng = Rng(11);
        let t: Vec<f64> = (0..500).map(|i| 0.2 * i as f64).collect();
        let u = vec![[0.0; 3]; 500];
        let z: Vec<[f64; 2]> = t
            .iter()
            .map(|_| [5.0 + 3.0 * rng.normal(), 7.0 + 3.0 * rng.normal()])
            .collect();
        let gnss = Gnss {
            t: &t,
            z: &z,
            sigma: &[3.0; 500],
        };
        let odo = Odometry { t: &t, u: &u };
        for cfg in both() {
            let s = smooth(&odo, &gnss, &Poses::default(), None, &cfg).unwrap();
            assert!((s.x[50][0] - 5.0).hypot(s.x[50][1] - 7.0) < 1.0);
            assert!(s.cov[50][8] > 1.0);
        }
    }

    #[test]
    fn covariance_is_symmetric_and_grows_without_fixes() {
        let full = drive(12);
        let mut d = drive(12);
        d.blackout(200.0, 300.0);
        let size = |s: &Smoothed, k: usize| s.cov[k][0] + s.cov[k][4];
        let [white, correlated] = both().map(|cfg| {
            let s = run(&d, &cfg);
            for c in &s.cov {
                assert!(c[0] > 0.0 && c[4] > 0.0 && c[8] > 0.0);
                assert!((c[1] - c[3]).abs() < 1e-9 * (c[0] + c[4]));
            }
            assert!(size(&s, 250) > size(&run(&full, &cfg), 250));
            s
        });
        // a slow error counts for more than 100 s of dead reckoning
        assert!(size(&white, 250) > size(&white, 150));
        assert!(size(&correlated, 150) > 5.0 * size(&white, 150));
    }

    #[test]
    fn fixes_outside_the_nodes_have_no_weight() {
        let mut d = drive(13);
        d.tg.push(700.0);
        d.zg.push([0.0; 2]);
        d.sg.push(0.0);
        for cfg in both() {
            let s = run(&d, &cfg);
            // the last node sits at 599 s
            assert_eq!(s.gnss_weight.len(), 3001);
            assert!(s.gnss_weight[..2995].iter().all(|w| w.is_finite()));
            assert!(s.gnss_weight[2995..].iter().all(|w| w.is_nan()));
        }
    }

    #[test]
    fn bad_input_is_named() {
        let d = drive(14);
        let cfg = Config::default();
        let none = Poses::default();
        let fail = |d: &Drive| smooth(&d.odo(), &d.gnss(), &none, None, &cfg).unwrap_err();

        let short = Odometry {
            t: &d.t[..9],
            u: &d.u[..9],
        };
        let e = smooth(&short, &d.gnss(), &none, None, &cfg).unwrap_err();
        assert_eq!(e, Error::TooFewSamples { got: 9, need: 10 });
        assert_eq!(e.to_string(), "9 odometry samples, at least 10 needed");

        let mut bad = drive(14);
        bad.t[70] = bad.t[69];
        assert_eq!(
            fail(&bad),
            Error::OutOfOrder {
                stream: "odometry",
                index: 70
            }
        );
        let mut bad = drive(14);
        bad.u[5][1] = f64::NAN;
        assert_eq!(
            fail(&bad),
            Error::NotFinite {
                stream: "odometry",
                index: 5
            }
        );
        let mut bad = drive(14);
        bad.zg[8][0] = f64::INFINITY;
        assert_eq!(
            fail(&bad),
            Error::NotFinite {
                stream: "gnss",
                index: 8
            }
        );
        let mut bad = drive(14);
        bad.tg.swap(20, 21);
        assert_eq!(
            fail(&bad),
            Error::OutOfOrder {
                stream: "gnss",
                index: 21
            }
        );
        let mut bad = drive(14);
        bad.sg.pop();
        assert_eq!(fail(&bad), Error::Length { stream: "gnss" });

        let init = vec![[0.0; 3]; 7];
        let e = smooth(&d.odo(), &d.gnss(), &none, Some(&init), &cfg).unwrap_err();
        assert_eq!(e, Error::Length { stream: "init" });
        let cfg = Config {
            inflate: 0.0,
            ..Config::default()
        };
        let e = smooth(&d.odo(), &d.gnss(), &none, None, &cfg).unwrap_err();
        assert_eq!(e, Error::Setting("inflate"));
        let [_, cfg] = both().map(|cfg| Config { corr: 0.0, ..cfg });
        let e = smooth(&d.odo(), &d.gnss(), &none, None, &cfg).unwrap_err();
        assert_eq!(e, Error::Setting("corr"));

        let mut first = drive(14);
        first.u[0] = [f64::NAN; 3];
        assert!(smooth(&first.odo(), &first.gnss(), &none, None, &Config::default()).is_ok());
    }
}
