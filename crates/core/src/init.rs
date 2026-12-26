//! Start pose and a rough track to start the smoother from.

use crate::input::span;
use crate::mat::{inverse, mul, transpose};
use crate::se2::{antenna, compose, pose_error, step, wrap, Pose};
use crate::{Config, Gnss, Odometry, Poses};

/// gate in sigmas
const GATE: f64 = 3.72;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
}

fn middle(p: &[[f64; 2]]) -> [f64; 2] {
    [0, 1].map(|c| median(p.iter().map(|p| p[c]).collect()))
}

/// Poses at every odometry sample from the increments alone.
pub fn dead_reckon(u: &[Pose], start: Pose) -> Vec<Pose> {
    let mut x = start;
    let mut track = vec![x];
    for u in &u[1..] {
        x = compose(&x, u);
        track.push(x);
    }
    track
}

/// Position from the first fixes, heading from the first 40 m of travel. Without fixes the first external pose, or zero.
pub fn start_pose(odo: &Odometry, gnss: &Gnss, poses: &Poses) -> Pose {
    let m = gnss.t.len();
    if m == 0 {
        return poses.z.first().copied().unwrap_or_default();
    }
    let path = dead_reckon(odo.u, [0.0; 3]);
    let reach: Vec<f64> = path.iter().map(|p| p[0].hypot(p[1])).collect();
    let k = reach
        .iter()
        .position(|&r| r > 40.0)
        .or_else(|| (0..reach.len()).max_by(|&a, &b| reach[a].total_cmp(&reach[b])))
        .unwrap_or(0);
    let j = gnss.t.partition_point(|&t| t < odo.t[k]);
    let p0 = middle(&gnss.z[..m.min(25)]);
    let p1 = middle(&gnss.z[j.saturating_sub(5)..m.min(j + 5)]);
    let th = (p1[1] - p0[1]).atan2(p1[0] - p0[0]) - path[k][1].atan2(path[k][0]);
    [p0[0], p0[1], wrap(th)]
}

/// The same when the robot has been driving for a while before the first fix: the pose there, taken back along the odometry.
pub fn late_start_pose(odo: &Odometry, gnss: &Gnss, poses: &Poses) -> Pose {
    let i = odo.t.partition_point(|&t| t < gnss.t[0]);
    let rest = Odometry {
        t: &odo.t[i..],
        u: &odo.u[i..],
    };
    let there = start_pose(&rest, gnss, poses);
    let moved = dead_reckon(&odo.u[..=i], [0.0; 3])[i];
    let th = wrap(there[2] - moved[2]);
    let by = compose(&[0.0, 0.0, th], &moved);
    [there[0] - by[0], there[1] - by[1], th]
}

/// Track at every odometry sample from a gated filter. After 50 rejected fixes in a row that agree with each other
/// it jumps to them.
pub fn seed_filter(odo: &Odometry, gnss: &Gnss, poses: &Poses, cfg: &Config) -> Vec<Pose> {
    let (from, to) = (odo.t[0], odo.t[odo.t.len() - 1]);
    let gnss = gnss.cut(&span(gnss.t, from, to));
    let poses = poses.cut(&span(poses.t, from, to));

    let mut x = start_pose(odo, &gnss, &poses);
    let mut p = [[25.0, 0.0, 0.0], [0.0, 25.0, 0.0], [0.0, 0.0, 0.05]];
    let var = (cfg.gnss_sigma * cfg.inflate).powi(2);
    let mut offsets: Vec<[f64; 2]> = Vec::new();
    let mut rejected = 0;
    let (mut g, mut e) = (0, 0);
    let mut track = Vec::with_capacity(odo.t.len());
    for (i, u) in odo.u.iter().enumerate() {
        if i > 0 {
            let next = step(&x, u, 0.0, 1.0, 0.0);
            let d = u[0].hypot(u[1]);
            let q_xy = cfg.q_xy.powi(2) * d + 1e-6;
            x = next.x;
            p = mul(&mul(&next.dx, &p), &transpose(&next.dx));
            p[0][0] += q_xy;
            p[1][1] += q_xy;
            p[2][2] += cfg.q_th.powi(2) * (d + u[2].abs()) + 1e-9;
        }
        while g < gnss.t.len() && gnss.t[g] <= odo.t[i] {
            let (h, jac) = antenna(&x, cfg.lever);
            let r = [gnss.z[g][0] - h[0], gnss.z[g][1] - h[1]];
            g += 1;
            if offsets.len() == 50 {
                offsets.remove(0);
            }
            offsets.push(r);

            let ph = mul(&p, &transpose(&jac));
            let mut s = mul(&jac, &ph);
            s[0][0] += var;
            s[1][1] += var;
            let inv = inverse(&s);
            let gain = mul(&ph, &inv);
            let nis = r[0] * (inv[0][0] * r[0] + inv[0][1] * r[1])
                + r[1] * (inv[1][0] * r[0] + inv[1][1] * r[1]);
            if nis > GATE * GATE {
                rejected += 1;
                if rejected >= 50 {
                    let by = middle(&offsets);
                    let spread = median(
                        offsets
                            .iter()
                            .map(|o| (o[0] - by[0]).hypot(o[1] - by[1]))
                            .collect(),
                    );
                    if spread < 4.0 {
                        x = [x[0] + by[0], x[1] + by[1], x[2]];
                        p = [
                            [25.0, 0.0, 0.0],
                            [0.0, 25.0, 0.0],
                            [0.0, 0.0, p[2][2].max(0.02)],
                        ];
                        rejected = 0;
                        offsets.clear();
                    }
                }
                continue;
            }
            rejected = 0;
            let less = mul(&gain, &transpose(&ph));
            for a in 0..3 {
                x[a] += gain[a][0] * r[0] + gain[a][1] * r[1];
                for b in 0..3 {
                    p[a][b] -= less[a][b];
                }
            }
        }
        while e < poses.t.len() && poses.t[e] <= odo.t[i] {
            let sigma = poses.sigma[e];
            for (c, sigma) in [sigma[0], sigma[0], sigma[1]].into_iter().enumerate() {
                let r = pose_error(&x, &poses.z[e])[c];
                let row = p[c];
                let s = row[c] + sigma.powi(2);
                for a in 0..3 {
                    x[a] -= row[a] / s * r;
                    for b in 0..3 {
                        p[a][b] -= row[a] * row[b] / s;
                    }
                }
            }
            e += 1;
        }
        track.push(x);
    }
    track
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{drive, rms};

    #[test]
    fn start_heading_from_the_first_forty_metres() {
        let d = drive(1);
        let x = start_pose(&d.odo(), &d.gnss(), &Poses::default());
        assert!((x[2] - 0.8).abs() < 0.1, "{x:?}");
        assert!((x[0] - 12.0).hypot(x[1] + 30.0) < 6.0, "{x:?}");
    }

    #[test]
    fn start_of_a_log_with_a_late_first_fix() {
        for seed in 1..=3 {
            let mut d = drive(seed);
            d.blackout(0.0, 60.0);
            let x = late_start_pose(&d.odo(), &d.gnss(), &Poses::default());
            let track = dead_reckon(&d.u, x);
            // the median of 25 fixes is half of 25 steps ahead
            let e = (track[312][0] - d.truth[312][0]).hypot(track[312][1] - d.truth[312][1]);
            assert!(e < 6.0, "{e} m");
            assert!((x[2] - 0.8).abs() < 0.15, "{x:?}");
        }
    }

    #[test]
    fn follows_the_fixes() {
        let d = drive(2);
        let x = seed_filter(&d.odo(), &d.gnss(), &Poses::default(), &Config::default());
        assert_eq!(x.len(), d.t.len());
        assert!(rms(x.iter(), d.truth.iter()) < 5.0);
    }

    #[test]
    fn jumps_after_fifty_rejected_fixes() {
        let mut d = drive(3);
        d.shift(300.0, 1e9, [150.0, -90.0]);
        let x = seed_filter(&d.odo(), &d.gnss(), &Poses::default(), &Config::default());
        let off = |i: usize| [x[i][0] - d.truth[i][0], x[i][1] - d.truth[i][1]];
        let before = off(1525);
        assert!(before[0].hypot(before[1]) < 10.0, "{before:?}");
        let after = off(1600);
        assert!(
            (after[0] - 150.0).hypot(after[1] + 90.0) < 10.0,
            "{after:?}"
        );
    }

    #[test]
    fn dead_reckoning_without_fixes() {
        let d = drive(4);
        let x = seed_filter(
            &d.odo(),
            &Gnss::default(),
            &Poses::default(),
            &Config::default(),
        );
        let want = dead_reckon(&d.u, [0.0; 3]);
        assert!(rms(x.iter(), want.iter()) < 1e-9);
    }
}
