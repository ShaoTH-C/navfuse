//! Online filter for pose, wheel scale, yaw-rate bias and the slow part of the GNSS error.
//!
//! The first fix after a blackout is often tens of metres off. The filter then forks: one copy trusts the fixes, the
//! other one goes on without them, and the fixes that follow decide which copy stays. Fixes that start late never fork
//! before one of them was used: the noise scale has to see some first.

use crate::init::{late_start_pose, start_pose};
use crate::input::{check, span};
use crate::mat::{inverse, mul, transpose};
use crate::se2::{antenna, pose_error, step, Pose};
use crate::{Error, Gnss, Odometry, Poses};

/// x, y, th, s, b, cx, cy
const N: usize = 7;
/// 99.9 % of chi-square with 3 degrees of freedom
const POSE_GATE: f64 = 16.27;
/// rejected fixes count once in this many seconds
const REJECT_PAUSE: f64 = 2.0;

#[derive(Debug, Clone, PartialEq)]
pub struct FilterConfig {
    /// odometry position noise, m per sqrt(m)
    pub q_xy: f64,
    /// odometry heading noise, rad per sqrt(m or rad)
    pub q_th: f64,
    /// walk of the yaw-rate bias, rad/s per sqrt(s)
    pub q_bias: f64,
    /// for fixes that bring no sigma of their own, m
    pub gnss_sigma: f64,
    /// white part of the fix error, in sigmas of the fix
    pub white: f64,
    /// scale the variance of the white part up while the innovations are larger than expected
    pub adapt: bool,
    /// weight of one fix in that scale
    pub adapt_rate: f64,
    /// largest scale, the smallest is 1
    pub adapt_max: f64,
    /// slow part of the fix error, in units of `gnss_sigma`
    pub corr: f64,
    /// correlation time of the slow part, s
    pub tau: f64,
    /// normalised innovation squared above which a fix is rejected
    pub gate: f64,
    /// antenna in the body frame, m
    pub lever: [f64; 2],
    /// fork after a blackout, otherwise the gate alone decides
    pub recover: bool,
    /// seconds without a used fix after which the next one forks the filter
    pub t_gap: f64,
    /// travel between two fixes that count, m
    pub d_ev: f64,
    /// innovation at which a fix speaks neither for nor against
    pub tau_m: f64,
    /// most that one fix can move the score
    pub cap: f64,
    /// score at which the fixes are trusted
    pub l_trust: f64,
    /// loss of score at which they are dropped
    pub l_drop: f64,
    /// most that a far jump can cost at the start
    pub l_max: f64,
    /// sigmas of dead reckoning that a jump may explain
    pub kappa: f64,
    /// jump that costs nothing, m
    pub floor: f64,
    /// cost at the start for each of up to two drops in the last `t_mem` seconds
    pub pen: f64,
    pub t_mem: f64,
}

impl Default for FilterConfig {
    fn default() -> Self {
        FilterConfig {
            q_xy: 0.03,
            q_th: 0.003,
            q_bias: 1e-6,
            gnss_sigma: 3.0,
            white: 0.5,
            adapt: true,
            adapt_rate: 0.02,
            adapt_max: 16.0,
            corr: 4.0 / 3.0,
            tau: 60.0,
            gate: 13.8,
            lever: [0.0; 2],
            recover: true,
            t_gap: 10.0,
            d_ev: 5.0,
            tau_m: 6.0,
            cap: 4.0,
            l_trust: 8.0,
            l_drop: 10.0,
            l_max: 20.0,
            kappa: 2.0,
            floor: 5.0,
            pen: 8.0,
            t_mem: 120.0,
        }
    }
}

impl FilterConfig {
    fn check(&self) -> Result<(), Error> {
        // name, value, may be zero
        let settings = [
            ("q_xy", self.q_xy, true),
            ("q_th", self.q_th, true),
            ("q_bias", self.q_bias, true),
            ("gnss_sigma", self.gnss_sigma, false),
            ("white", self.white, false),
            ("adapt_rate", self.adapt_rate, true),
            ("adapt_max", self.adapt_max - 1.0, true),
            ("corr", self.corr, true),
            ("tau", self.tau, false),
            ("gate", self.gate, false),
            ("lever", self.lever[0].abs(), true),
            ("lever", self.lever[1].abs(), true),
            ("t_gap", self.t_gap, true),
            ("d_ev", self.d_ev, true),
            ("tau_m", self.tau_m, true),
            ("cap", self.cap, true),
            ("l_trust", self.l_trust, true),
            ("l_drop", self.l_drop, true),
            ("l_max", self.l_max, true),
            ("kappa", self.kappa, true),
            ("floor", self.floor, true),
            ("pen", self.pen, true),
            ("t_mem", self.t_mem, true),
        ];
        let fits = |v: f64, zero: bool| v.is_finite() && (v > 0.0 || zero && v == 0.0);
        match settings.iter().find(|s| !fits(s.1, s.2)) {
            Some(s) => Err(Error::Setting(s.0)),
            None => Ok(()),
        }
    }

    /// variance of the slow part of the fix error
    fn slow(&self) -> f64 {
        (self.corr * self.gnss_sigma).powi(2)
    }
}

/// What became of a fix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixUse {
    Used,
    Rejected,
    /// the filter forked at this fix
    Forked,
    /// arrived while the filter was forked
    Scored,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Event {
    pub t: f64,
    pub kind: u8,
    /// score at the event
    pub value: f64,
}

impl Event {
    pub const FORK: u8 = 1;
    pub const TRUST: u8 = 2;
    pub const DROP: u8 = 3;
}

/// Position a receiver at `lever` reports, and its derivative by the state.
fn receiver(x: &[f64; N], lever: [f64; 2]) -> ([f64; 2], [[f64; N]; 2]) {
    let (h, by_pose) = antenna(&[x[0], x[1], x[2]], lever);
    let mut jac = [[0.0; N]; 2];
    for i in 0..2 {
        jac[i][..3].copy_from_slice(&by_pose[i]);
        jac[i][5 + i] = 1.0;
    }
    ([h[0] + x[5], h[1] + x[6]], jac)
}

#[derive(Debug, Clone)]
struct State {
    x: [f64; N],
    p: [[f64; N]; N],
}

/// a fix as a state sees it
struct Innovation {
    r: [f64; 2],
    /// covariance of state and fix
    ph: [[f64; 2]; N],
    /// inverse covariance of `r`
    info: [[f64; 2]; 2],
    nis: f64,
}

impl State {
    fn new(start: Pose, cfg: &FilterConfig) -> Self {
        let slow = cfg.slow();
        let mut p = [[0.0; N]; N];
        let var = [slow + 4.0, slow + 4.0, 0.05, 4e-4, 4e-8, slow, slow];
        for i in 0..N {
            p[i][i] = var[i];
        }
        for i in 0..2 {
            p[i][5 + i] = -0.9 * slow;
            p[5 + i][i] = -0.9 * slow;
        }
        State {
            x: [start[0], start[1], start[2], 1.0, 0.0, 0.0, 0.0],
            p,
        }
    }

    fn pose(&self) -> Pose {
        [self.x[0], self.x[1], self.x[2]]
    }

    fn predict(&mut self, dt: f64, u: &Pose, cfg: &FilterConfig) {
        let (s, b) = (self.x[3], self.x[4]);
        let next = step(&self.pose(), u, dt, s, b);
        let keep = (-dt / cfg.tau).exp();
        let mut a = [[0.0; N]; N];
        for i in 0..3 {
            a[i][..3].copy_from_slice(&next.dx[i]);
            a[i][3..5].copy_from_slice(&next.dg[i]);
        }
        for i in 3..N {
            a[i][i] = if i < 5 { 1.0 } else { keep };
        }
        self.p = mul(&mul(&a, &self.p), &transpose(&a));
        self.x[..3].copy_from_slice(&next.x);
        self.x[5] *= keep;
        self.x[6] *= keep;

        let d = (s * u[0]).hypot(s * u[1]);
        let xy = cfg.q_xy.powi(2) * d + 1e-7;
        let th = cfg.q_th.powi(2) * (d + (u[2] - b * dt).abs()) + 1e-10;
        let slow = cfg.slow() * (1.0 - keep * keep);
        let q = [xy, xy, th, 0.0, cfg.q_bias.powi(2) * dt, slow, slow];
        for i in 0..N {
            self.p[i][i] += q[i];
        }
    }

    /// `white` is the variance of the white part
    fn innovation(&self, z: [f64; 2], white: f64, lever: [f64; 2]) -> Innovation {
        let (h, jac) = receiver(&self.x, lever);
        let r = [z[0] - h[0], z[1] - h[1]];
        let ph = mul(&self.p, &transpose(&jac));
        let mut s = mul(&jac, &ph);
        s[0][0] += white;
        s[1][1] += white;
        let info = inverse(&s);
        let nis = mul(&mul(&[r], &info), &transpose(&[r]))[0][0];
        Innovation { r, ph, info, nis }
    }

    fn update(&mut self, seen: &Innovation) {
        let gain = mul(&seen.ph, &seen.info);
        let less = mul(&gain, &transpose(&seen.ph));
        for i in 0..N {
            self.x[i] += gain[i][0] * seen.r[0] + gain[i][1] * seen.r[1];
            for j in i..N {
                self.p[i][j] -= less[i][j];
                self.p[j][i] = self.p[i][j];
            }
        }
    }

    /// One component after the other. Their normalised innovations add up to the one of the whole pose.
    fn update_pose(&mut self, z: &Pose, sigma: [f64; 2]) {
        let mut next = self.clone();
        let mut nis = 0.0;
        for (c, sigma) in [sigma[0], sigma[0], sigma[1]].into_iter().enumerate() {
            let r = pose_error(&next.pose(), z)[c];
            let row = next.p[c];
            let s = row[c] + sigma.powi(2);
            nis += r * r / s;
            for i in 0..N {
                next.x[i] -= row[i] / s * r;
                for j in 0..N {
                    next.p[i][j] -= row[i] * row[j] / s;
                }
            }
        }
        if nis <= POSE_GATE {
            *self = next;
        }
    }
}

#[derive(Debug, Clone)]
struct Fork {
    /// the copy that follows the fixes
    trust: State,
    /// score at the start
    start: f64,
    /// time and travel at the last fix that counted
    t: f64,
    dist: f64,
}

/// Causal filter: every odometry increment, then the fixes up to that time. All inputs have to be finite.
#[derive(Debug, Clone)]
pub struct Filter {
    cfg: FilterConfig,
    /// while forked the copy without the new fixes
    main: State,
    fork: Option<Fork>,
    score: f64,
    events: Vec<Event>,
    /// time and travel since the start
    clock: f64,
    dist: f64,
    /// time of the last used fix, before that the start. None if no fix came within `t_gap`, until one is used
    t_used: Option<f64>,
    noise_scale: f64,
}

impl Filter {
    pub fn new(start: [f64; 3], cfg: FilterConfig) -> Self {
        Filter {
            main: State::new(start, &cfg),
            cfg,
            fork: None,
            score: 0.0,
            events: Vec::new(),
            clock: 0.0,
            dist: 0.0,
            t_used: None,
            noise_scale: 1.0,
        }
    }

    /// Body-frame increment `(dx, dy, dth)` of the last `dt` seconds.
    pub fn odometry(&mut self, dt: f64, u: [f64; 3]) {
        self.main.predict(dt, &u, &self.cfg);
        if let Some(fork) = &mut self.fork {
            fork.trust.predict(dt, &u, &self.cfg);
        }
        self.clock += dt;
        self.dist += u[0].hypot(u[1]);
    }

    /// GNSS fix of time `t`. A sigma of 0 or less stands for `FilterConfig::gnss_sigma`.
    pub fn fix(&mut self, t: f64, z: [f64; 2], sigma: f64) -> FixUse {
        let cfg = &self.cfg;
        let sigma = if sigma > 0.0 { sigma } else { cfg.gnss_sigma };
        let white = (cfg.white * sigma).powi(2) * self.noise_scale;
        if self.t_used.is_none() && self.clock < cfg.t_gap {
            self.t_used = Some(t - self.clock);
        }
        let blackout = self.t_used.is_some_and(|last| t - last >= cfg.t_gap);

        let Some(fork) = &mut self.fork else {
            let seen = self.main.innovation(z, white, cfg.lever);
            if cfg.recover && blackout {
                let d2 = seen.r[0].powi(2) + seen.r[1].powi(2);
                let spread = 0.5 * (self.main.p[0][0] + self.main.p[1][1]);
                let var = cfg.kappa.powi(2) * spread + cfg.floor.powi(2) + cfg.slow() + white;
                let drops = self
                    .events
                    .iter()
                    .filter(|e| e.kind == Event::DROP && t - e.t < cfg.t_mem)
                    .count();
                let jump = ((d2 / var - cfg.tau_m) / 2.0).max(0.0).min(cfg.l_max);
                self.score = -jump - cfg.pen * drops.min(2) as f64;

                let mut trust = self.main.clone();
                trust.p[0][0] += d2;
                trust.p[1][1] += d2;
                trust.update(&trust.innovation(z, white, cfg.lever));
                self.fork = Some(Fork {
                    trust,
                    start: self.score,
                    t,
                    dist: self.dist,
                });
                self.log(t, Event::FORK);
                return FixUse::Forked;
            }
            if seen.nis <= cfg.gate {
                self.main.update(&seen);
                self.t_used = Some(t);
                if cfg.adapt {
                    let by = 1.0 + cfg.adapt_rate * (seen.nis / 2.0 - 1.0);
                    self.noise_scale = (self.noise_scale * by).max(1.0).min(cfg.adapt_max);
                }
                return FixUse::Used;
            }
            return FixUse::Rejected;
        };

        let seen = fork.trust.innovation(z, white, cfg.lever);
        let moved = self.dist - fork.dist >= cfg.d_ev;
        let rejected = seen.nis > cfg.gate;
        if moved || rejected && t - fork.t >= REJECT_PAUSE {
            // standing still proves nothing in favour of the fixes
            let most = if moved { cfg.cap } else { 0.0 };
            self.score += ((cfg.tau_m - seen.nis) / 2.0).min(most).max(-cfg.cap);
            fork.t = t;
            fork.dist = self.dist;
        }
        if !rejected {
            fork.trust.update(&seen);
        }
        if self.score >= cfg.l_trust {
            self.main = fork.trust.clone();
            self.t_used = Some(t);
            self.fork = None;
            self.log(t, Event::TRUST);
        } else if self.score <= fork.start.min(0.0) - cfg.l_drop {
            // the next fix forks again
            self.t_used = Some(t - cfg.t_gap);
            self.fork = None;
            self.log(t, Event::DROP);
        }
        FixUse::Scored
    }

    /// Pose from another source with `(sigma_xy, sigma_th)`. Has no say in whether the fixes are trusted.
    pub fn external_pose(&mut self, z: [f64; 3], sigma: [f64; 2]) {
        self.main.update_pose(&z, sigma);
        if let Some(fork) = &mut self.fork {
            fork.trust.update_pose(&z, sigma);
        }
    }

    fn log(&mut self, t: f64, kind: u8) {
        self.events.push(Event {
            t,
            kind,
            value: self.score,
        });
    }

    fn output(&self) -> &State {
        match &self.fork {
            Some(fork) if self.score > 0.0 => &fork.trust,
            _ => &self.main,
        }
    }

    /// `(x, y, th)`, heading not wrapped.
    pub fn pose(&self) -> [f64; 3] {
        self.output().pose()
    }

    /// Covariance of the pose, 3x3 row by row.
    pub fn cov(&self) -> [f64; 9] {
        let p = &self.output().p;
        std::array::from_fn(|i| p[i / 3][i % 3])
    }

    pub fn scale(&self) -> f64 {
        self.output().x[3]
    }

    pub fn bias(&self) -> f64 {
        self.output().x[4]
    }

    /// 0 one filter, 1 forked and the output ignores the new fixes, 2 forked and the output follows them.
    pub fn mode(&self) -> u8 {
        match self.fork {
            None => 0,
            Some(_) => 1 + u8::from(self.score > 0.0),
        }
    }

    /// Log-odds that the fixes since the fork are right. Keeps its last value once that is settled.
    pub fn score(&self) -> f64 {
        self.score
    }

    /// Factor on the variance of the white part of the fix error. Stays as it is while forked.
    pub fn noise_scale(&self) -> f64 {
        self.noise_scale
    }

    pub fn events(&self) -> &[Event] {
        &self.events
    }
}

/// One row per odometry sample, each from the data up to that sample.
#[derive(Debug, Clone)]
pub struct Filtered {
    pub t: Vec<f64>,
    /// `(x, y, th)`, heading not wrapped
    pub x: Vec<[f64; 3]>,
    /// 3x3 row by row
    pub cov: Vec<[f64; 9]>,
    /// true distance over wheel distance
    pub scale: Vec<f64>,
    /// measured minus true yaw rate, rad/s
    pub bias: Vec<f64>,
    /// see `Filter::mode`
    pub mode: Vec<u8>,
    pub score: Vec<f64>,
    /// see `Filter::noise_scale`
    pub noise_scale: Vec<f64>,
    /// one per fix: `FixUse` as a number, 255 for fixes outside the odometry
    pub fix_use: Vec<u8>,
    pub events: Vec<Event>,
}

/// Runs the online filter over a log.
pub fn filter(
    odo: &Odometry,
    gnss: &Gnss,
    poses: &Poses,
    cfg: &FilterConfig,
) -> Result<Filtered, Error> {
    cfg.check()?;
    check(odo, gnss, poses, 2)?;
    let n = odo.t.len();
    let fixes = span(gnss.t, odo.t[0], odo.t[n - 1]);
    let external = span(poses.t, odo.t[0], odo.t[n - 1]);
    let (seen, sights) = (gnss.cut(&fixes), poses.cut(&external));
    let late = seen.t.first().is_some_and(|t| t - odo.t[0] >= cfg.t_gap);
    let start = if late { late_start_pose } else { start_pose }(odo, &seen, &sights);

    let mut f = Filter::new(start, cfg.clone());
    if !late {
        f.t_used = Some(odo.t[0]);
    }
    let mut out = Filtered {
        t: odo.t.to_vec(),
        x: Vec::with_capacity(n),
        cov: Vec::with_capacity(n),
        scale: Vec::with_capacity(n),
        bias: Vec::with_capacity(n),
        mode: Vec::with_capacity(n),
        score: Vec::with_capacity(n),
        noise_scale: Vec::with_capacity(n),
        fix_use: vec![255; gnss.t.len()],
        events: Vec::new(),
    };
    let (mut fixes, mut external) = (fixes.peekable(), external.peekable());
    for (i, &t) in odo.t.iter().enumerate() {
        if i > 0 {
            f.odometry(t - odo.t[i - 1], odo.u[i]);
        }
        while let Some(j) = fixes.next_if(|&j| gnss.t[j] <= t) {
            out.fix_use[j] = f.fix(gnss.t[j], gnss.z[j], gnss.sigma[j]) as u8;
        }
        while let Some(j) = external.next_if(|&j| poses.t[j] <= t) {
            f.external_pose(poses.z[j], poses.sigma[j]);
        }
        out.x.push(f.pose());
        out.cov.push(f.cov());
        out.scale.push(f.scale());
        out.bias.push(f.bias());
        out.mode.push(f.mode());
        out.score.push(f.score());
        out.noise_scale.push(f.noise_scale());
    }
    out.events = f.events;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{drive, drive_with, mismatch, rms, Drive, Rng};
    use std::ops::RangeInclusive;

    fn run(d: &Drive, cfg: &FilterConfig) -> Filtered {
        filter(&d.odo(), &d.gnss(), &Poses::default(), cfg).unwrap()
    }

    fn settings(adapt: bool) -> FilterConfig {
        FilterConfig {
            adapt,
            ..FilterConfig::default()
        }
    }

    /// every seed with and without noise adaptation
    fn cases(seeds: RangeInclusive<u64>) -> impl Iterator<Item = (u64, FilterConfig)> {
        seeds.flat_map(|seed| [false, true].map(|adapt| (seed, settings(adapt))))
    }

    fn gate_only(cfg: &FilterConfig) -> FilterConfig {
        FilterConfig {
            recover: false,
            ..cfg.clone()
        }
    }

    fn times(f: &Filtered, kind: u8) -> Vec<f64> {
        f.events
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.t)
            .collect()
    }

    fn error(d: &Drive, f: &Filtered, from: usize, len: usize) -> f64 {
        rms(f.x[from..].iter().take(len), d.truth[from..].iter())
    }

    fn largest(v: &[f64]) -> f64 {
        v.iter().copied().fold(0.0, f64::max)
    }

    fn largest_error(d: &Drive, f: &Filtered) -> f64 {
        (0..f.t.len()).fold(0.0, |e, i| error(d, f, i, 1).max(e))
    }

    /// the wheels slip during a blackout, the first 40 s of fixes after it are wrong
    fn misled(seed: u64) -> Drive {
        let mut d = drive_with(seed, 1.5, 0.0..0.0);
        d.blackout(200.0, 320.0);
        d.u[1150][2] += 0.5;
        d.stray(320.0..360.0, [36.0, -48.0], 3.0, &mut Rng(seed + 100));
        d
    }

    #[test]
    fn receiver_jacobian() {
        let mut rng = Rng(1);
        for _ in 0..100 {
            let mut x = [0.0; N].map(|_: f64| rng.normal());
            x[0] *= 20.0;
            x[1] *= 20.0;
            let lever = [rng.normal(), rng.normal()];
            assert!(mismatch(|x| receiver(x, lever).0, &x, &receiver(&x, lever).1) < 1e-6);
        }
    }

    #[test]
    fn follows_the_truth() {
        for (seed, cfg) in cases(1..=3) {
            let d = drive(seed);
            let f = run(&d, &cfg);
            let e = error(&d, &f, 0, 3001);
            assert!(e < 2.5, "{e} m");
            assert!(f.events.is_empty());
            assert!((f.scale[3000] - 1.02).abs() < 0.015, "{}", f.scale[3000]);
        }
    }

    #[test]
    fn trusts_good_fixes_after_a_blackout() {
        for (seed, cfg) in cases(1..=3) {
            let mut d = drive_with(seed, 1.5, 0.0..0.0);
            d.blackout(200.0, 320.0);
            let f = run(&d, &cfg);
            let kinds: Vec<u8> = f.events.iter().map(|e| e.kind).collect();
            assert_eq!(kinds, [Event::FORK, Event::TRUST]);
            let [fork, trust] = [f.events[0].t, f.events[1].t];
            assert!((320.0..321.0).contains(&fork));
            // at 1.5 m/s
            assert!(1.5 * (trust - fork) < 40.0, "{:?}", f.events);
            let from = f.t.partition_point(|&t| t < trust);
            let e = error(&d, &f, from, 300);
            assert!(e < 3.0, "{e} m");
            assert!(f.cov[1595][0] > 4.0 * f.cov[990][0]);
        }
    }

    #[test]
    fn waits_until_wrong_fixes_are_over() {
        for (seed, cfg) in cases(3..=5) {
            let d = misled(seed);
            let f = run(&d, &cfg);
            assert!(!times(&f, Event::DROP).is_empty());
            let trusts = times(&f, Event::TRUST);
            assert!(trusts.len() == 1 && trusts[0] > 360.0, "{:?}", f.events);

            let plain = run(&d, &gate_only(&cfg));
            let (e, without) = (largest_error(&d, &f), largest_error(&d, &plain));
            assert!(e < without, "{e} m, {without} m");
            let (e, without) = (error(&d, &f, 2700, 301), error(&d, &plain, 2700, 301));
            assert!(e < 3.0 && without > 30.0, "{e} m, {without} m");
        }
    }

    #[test]
    fn standing_still_proves_nothing() {
        for (seed, cfg) in cases(1..=3) {
            let mut d = drive_with(seed, 1.5, 300.0..420.0);
            d.blackout(200.0, 320.0);
            d.shift(320.0, 420.0, [40.0, -30.0]);
            let f = run(&d, &cfg);
            assert!(f.mode[1601..2100].iter().all(|&m| m == 1));
            let trusts = times(&f, Event::TRUST);
            assert!(trusts.len() == 1 && trusts[0] > 420.0, "{:?}", f.events);
            assert!(error(&d, &f, 1601, 499) < 10.0);
        }
    }

    #[test]
    fn rows_agree_with_the_events() {
        for (seed, cfg) in cases(4..=4) {
            let d = misled(seed);
            let f = run(&d, &cfg);
            for i in 0..f.t.len() {
                let last = f.events.iter().rev().find(|e| e.t <= f.t[i]);
                if last.is_some_and(|e| e.kind == Event::FORK) {
                    assert_eq!(f.mode[i], 1 + u8::from(f.score[i] > 0.0));
                } else {
                    assert_eq!(f.mode[i], 0);
                    assert_eq!(f.score[i], last.map_or(0.0, |e| e.value));
                }
            }
            assert!(f.mode.contains(&2));
            let count = |u: FixUse| f.fix_use.iter().filter(|&&v| v == u as u8).count();
            assert_eq!(count(FixUse::Forked), times(&f, Event::FORK).len());
            assert!(count(FixUse::Scored) > 100 && count(FixUse::Used) > 1000);

            let f = run(&d, &gate_only(&cfg));
            assert!(f.events.is_empty());
            assert!(f.mode.iter().all(|&m| m == 0) && f.score.iter().all(|&s| s == 0.0));
            assert!(f.fix_use.iter().all(|&u| u <= FixUse::Rejected as u8));
        }
    }

    #[test]
    fn noisy_fixes_raise_the_noise_scale() {
        for seed in 1..=3 {
            let d = drive(seed);
            let f = run(&d, &settings(true));
            let r = f.noise_scale[3000];
            assert!((2.0..8.0).contains(&r), "{r}");
            let e = error(&d, &f, 0, 3001);
            assert!(e < 3.0, "{e} m");

            let low = FilterConfig {
                adapt_max: 2.0,
                ..settings(true)
            };
            assert_eq!(largest(&run(&d, &low).noise_scale), 2.0);
            assert_eq!(largest(&run(&d, &settings(false)).noise_scale), 1.0);
        }
    }

    #[test]
    fn trusts_noisy_fixes_after_a_blackout() {
        for seed in 1..=3 {
            let mut d = drive(seed);
            d.blackout(200.0, 320.0);
            let f = run(&d, &settings(true));
            let first = d.tg[d.tg.partition_point(|&t| t < 320.0)];
            let trust = times(&f, Event::TRUST)[0];
            assert!(1.5 * (trust - first) < 60.0, "{:?}", f.events);
            let e = error(&d, &f, 2000, 1001);
            assert!(e < 3.0, "{e} m");
            let [i, j] = [first, trust].map(|at| f.t.partition_point(|&t| t < at));
            assert!(f.noise_scale[i..=j].iter().all(|&r| r == f.noise_scale[i]));

            let f = run(&d, &settings(false));
            assert!(times(&f, Event::TRUST).is_empty(), "{:?}", f.events);
        }
    }

    #[test]
    fn fixes_as_modelled_leave_the_noise_scale_low() {
        for seed in 1..=3 {
            let mut d = drive_with(seed, 1.5, 0.0..0.0);
            d.drift(4.0, 60.0, &mut Rng(seed + 200));
            let r = largest(&run(&d, &settings(true)).noise_scale);
            assert!(r < 2.0, "{r}");
        }
    }

    #[test]
    fn no_fork_before_a_late_first_fix_is_used() {
        let mut f = Filter::new([0.0; 3], FilterConfig::default());
        let mut t = 1000.0;
        let mut ahead = |f: &mut Filter, seconds: f64, off: f64| {
            for _ in 0..(5.0 * seconds) as usize {
                f.odometry(0.2, [0.3, 0.0, 0.0]);
            }
            t += seconds;
            f.fix(t, [1.5 * (t - 1000.0) + off, 0.0], 0.0)
        };
        let mut early = f.clone();
        assert_eq!(ahead(&mut f, 12.0, 42.0), FixUse::Rejected);
        assert_eq!(ahead(&mut f, 12.0, 42.0), FixUse::Rejected);
        assert_eq!(ahead(&mut f, 1.0, 1.0), FixUse::Used);
        assert_eq!(ahead(&mut f, 9.0, 42.0), FixUse::Rejected);
        assert_eq!(ahead(&mut f, 1.0, 42.0), FixUse::Forked);
        assert_eq!((f.mode(), f.events().len()), (1, 1));

        for _ in 0..20 {
            early.odometry(0.2, [0.3, 0.0, 0.0]);
        }
        assert_eq!(early.fix(1004.0, [48.0, 0.0], 0.0), FixUse::Rejected);
        for _ in 0..30 {
            early.odometry(0.2, [0.3, 0.0, 0.0]);
        }
        assert_eq!(early.fix(1010.0, [57.0, 0.0], 0.0), FixUse::Forked);
    }

    #[test]
    fn fixes_that_start_late() {
        for seed in 1..=3 {
            for (first, noise) in [(20.0, 1.5), (20.0, 3.0), (60.0, 1.5), (60.0, 3.0)] {
                let mut d = drive_with(seed, noise, 0.0..0.0);
                d.blackout(0.0, first);
                d.blackout(200.0, 320.0);
                let f = run(&d, &settings(true));
                assert_eq!(f.fix_use[0], FixUse::Used as u8);
                assert!(f.events[0].t > 320.0, "{:?}", f.events);
                assert!(!times(&f, Event::TRUST).is_empty(), "{:?}", f.events);
                let from = 5 * first as usize + 50;
                let [e, last] =
                    [(from, 1000 - from), (2000, 1001)].map(|(i, n)| error(&d, &f, i, n));
                assert!(e < 3.0 && last < 3.0, "{e} m, {last} m");
            }
        }
    }

    #[test]
    fn external_poses_alone() {
        let d = drive(8);
        let (t, mut z, sigma) = d.sights(&mut Rng(80));
        z[200][0] += 30.0;
        let poses = Poses {
            t: &t,
            z: &z,
            sigma: &sigma,
        };
        let f = filter(&d.odo(), &Gnss::default(), &poses, &FilterConfig::default()).unwrap();
        let e = error(&d, &f, 0, 3001);
        assert!(e < 0.2, "{e} m");
        assert!((f.scale[3000] - 1.02).abs() < 0.005, "{}", f.scale[3000]);
        assert!(f.events.is_empty());
    }

    #[test]
    fn antenna_ahead_of_the_wheels() {
        for (seed, cfg) in cases(9..=9) {
            let mut d = drive(seed);
            d.antenna_ahead(6.0);
            let without = error(&d, &run(&d, &cfg), 0, 3001);
            let lever = FilterConfig {
                lever: [6.0, 0.0],
                ..cfg
            };
            let e = error(&d, &run(&d, &lever), 0, 3001);
            assert!(e < 2.5 && without > 3.0, "{e} m, {without} m");
        }
    }

    #[test]
    fn bad_input_is_named() {
        let mut d = drive(14);
        let none = Poses::default();
        let cfg = FilterConfig::default();
        let one = Odometry {
            t: &d.t[..1],
            u: &d.u[..1],
        };
        let e = filter(&one, &d.gnss(), &none, &cfg).unwrap_err();
        assert_eq!(e, Error::TooFewSamples { got: 1, need: 2 });
        let cfg = FilterConfig { tau: 0.0, ..cfg };
        let e = filter(&d.odo(), &d.gnss(), &none, &cfg).unwrap_err();
        assert_eq!(e, Error::Setting("tau"));
        let cfg = FilterConfig {
            adapt_max: 0.5,
            ..FilterConfig::default()
        };
        let e = filter(&d.odo(), &d.gnss(), &none, &cfg).unwrap_err();
        assert_eq!(e, Error::Setting("adapt_max"));

        d.tg.push(700.0);
        d.zg.push([0.0; 2]);
        d.sg.push(0.0);
        let f = run(&d, &FilterConfig::default());
        assert_eq!((f.fix_use[0], f.fix_use[3000]), (0, 255));
        d.zg[8][0] = f64::NAN;
        let e = filter(&d.odo(), &d.gnss(), &none, &FilterConfig::default()).unwrap_err();
        let (stream, index) = ("gnss", 8);
        assert_eq!(e, Error::NotFinite { stream, index });
    }
}
