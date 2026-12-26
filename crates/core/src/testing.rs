use crate::se2::{compose, wrap, Pose};
use crate::{Gnss, Odometry};
use std::f64::consts::{PI, TAU};
use std::ops::Range;

/// splitmix64
pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (TAU * self.uniform()).cos()
    }
}

pub struct Drive {
    pub t: Vec<f64>,
    pub u: Vec<Pose>,
    pub truth: Vec<Pose>,
    pub tg: Vec<f64>,
    pub zg: Vec<[f64; 2]>,
    pub sg: Vec<f64>,
}

impl Drive {
    pub fn odo(&self) -> Odometry<'_> {
        Odometry {
            t: &self.t,
            u: &self.u,
        }
    }

    pub fn gnss(&self) -> Gnss<'_> {
        Gnss {
            t: &self.tg,
            z: &self.zg,
            sigma: &self.sg,
        }
    }

    /// moves the fixes of a stretch of time
    pub fn shift(&mut self, from: f64, to: f64, by: [f64; 2]) {
        for (t, z) in self.tg.iter().zip(&mut self.zg) {
            if (from..to).contains(t) {
                *z = [z[0] + by[0], z[1] + by[1]];
            }
        }
    }

    pub fn blackout(&mut self, from: f64, to: f64) {
        let keep: Vec<usize> = (0..self.tg.len())
            .filter(|&i| !(from..to).contains(&self.tg[i]))
            .collect();
        self.tg = keep.iter().map(|&i| self.tg[i]).collect();
        self.zg = keep.iter().map(|&i| self.zg[i]).collect();
        self.sg = keep.iter().map(|&i| self.sg[i]).collect();
    }

    /// wrong fixes that start `off` away and wander from there, `walk` in m per sqrt(s)
    pub fn stray(&mut self, during: Range<f64>, mut off: [f64; 2], walk: f64, rng: &mut Rng) {
        let mut last = during.start;
        for (t, z) in self.tg.iter().zip(&mut self.zg) {
            if during.contains(t) {
                for c in 0..2 {
                    off[c] += walk * (t - last).sqrt() * rng.normal();
                    z[c] += off[c];
                }
                last = *t;
            }
        }
    }

    /// slow error of `sigma` m on every fix, forgotten after `tau` seconds
    pub fn drift(&mut self, sigma: f64, tau: f64, rng: &mut Rng) -> Vec<[f64; 2]> {
        let mut off = [0; 2].map(|_| sigma * rng.normal());
        let mut last = self.tg[0];
        let mut all = Vec::with_capacity(self.tg.len());
        for (t, z) in self.tg.iter().zip(&mut self.zg) {
            let keep = (-(t - last) / tau).exp();
            for c in 0..2 {
                off[c] = keep * off[c] + sigma * (1.0 - keep * keep).sqrt() * rng.normal();
                z[c] += off[c];
            }
            last = *t;
            all.push(off);
        }
        all
    }

    /// moves the fixes `by` m forward in the body frame
    pub fn antenna_ahead(&mut self, by: f64) {
        for (i, z) in self.zg.iter_mut().enumerate() {
            let th = 0.5 * (self.truth[i][2] + self.truth[i + 1][2]);
            *z = [z[0] + by * th.cos(), z[1] + by * th.sin()];
        }
    }

    /// every 7th true pose with 0.1 m and 0.02 rad of noise: times, poses, sigmas
    pub fn sights(&self, rng: &mut Rng) -> (Vec<f64>, Vec<Pose>, Vec<[f64; 2]>) {
        let t: Vec<f64> = self.t.iter().copied().step_by(7).collect();
        let seen = self.truth.iter().step_by(7).map(|x| {
            [
                x[0] + 0.1 * rng.normal(),
                x[1] + 0.1 * rng.normal(),
                wrap(x[2] + 0.02 * rng.normal()),
            ]
        });
        let sigma = vec![[0.1, 0.02]; t.len()];
        (t, seen.collect(), sigma)
    }
}

/// 600 s at 1.5 m/s: 45 m straights and quarter turns. Wheels read 2 % short, the gyro drifts 2e-4 rad/s, fixes have 3 m noise.
pub fn drive(seed: u64) -> Drive {
    drive_with(seed, 3.0, 0.0..0.0)
}

/// the same with another noise on the fixes and a stop
pub fn drive_with(seed: u64, noise: f64, stop: Range<f64>) -> Drive {
    drive_for(3000, seed, noise, stop)
}

/// the same with another number of odometry steps
pub fn drive_for(steps: usize, seed: u64, noise: f64, stop: Range<f64>) -> Drive {
    let mut rng = Rng(seed);
    let dt = 0.2;
    let mut x = [12.0, -30.0, 0.8];
    let mut d = Drive {
        t: vec![0.0],
        u: vec![[0.0; 3]],
        truth: vec![x],
        tg: vec![],
        zg: vec![],
        sg: vec![],
    };
    for i in 1..=steps {
        let rate = match (i % 200 < 150, i / 200 % 3) {
            (true, _) => 0.0,
            (false, 2) => -PI / 20.0,
            _ => PI / 20.0,
        };
        let t = i as f64 * dt;
        let go = f64::from(!stop.contains(&t));
        let step = [go * 1.5 * dt, 0.0, go * rate * dt];
        let next = compose(&x, &step);
        d.t.push(t);
        d.truth.push(next);
        d.u.push([
            step[0] / 1.02 + go * 2e-3 * rng.normal(),
            go * 2e-3 * rng.normal(),
            step[2] + 2e-4 * dt + 2e-4 * rng.normal(),
        ]);
        d.tg.push(t - 0.5 * dt);
        d.zg.push([0, 1].map(|c| 0.5 * (x[c] + next[c]) + noise * rng.normal()));
        d.sg.push(0.0);
        x = next;
    }
    d
}

/// relative distance of `jac` from central differences
pub fn mismatch<const R: usize, const C: usize>(
    f: impl Fn(&[f64; C]) -> [f64; R],
    x: &[f64; C],
    jac: &[[f64; C]; R],
) -> f64 {
    let h = 1e-6;
    let (mut off, mut size) = (0.0f64, 0.0f64);
    for c in 0..C {
        let (mut hi, mut lo) = (*x, *x);
        hi[c] += h;
        lo[c] -= h;
        let (hi, lo) = (f(&hi), f(&lo));
        for r in 0..R {
            off = off.max(((hi[r] - lo[r]) / (2.0 * h) - jac[r][c]).abs());
            size = size.max(jac[r][c].abs());
        }
    }
    off / size
}

/// distance between two tracks, root mean square
pub fn rms<'a>(a: impl Iterator<Item = &'a Pose>, b: impl Iterator<Item = &'a Pose>) -> f64 {
    let d2: Vec<f64> = a
        .zip(b)
        .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))
        .collect();
    (d2.iter().sum::<f64>() / d2.len() as f64).sqrt()
}
