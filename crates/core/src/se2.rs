//! Planar poses `(x, y, th)` and the measurement models with their derivatives.

use std::f64::consts::{PI, TAU};

pub type Pose = [f64; 3];

/// Angle in (-pi, pi].
pub fn wrap(a: f64) -> f64 {
    PI - (PI - a).rem_euclid(TAU)
}

pub fn rotate(th: f64, v: [f64; 2]) -> [f64; 2] {
    let (s, c) = th.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

/// Pose `b` given in the frame of `a`. Headings add up without wrapping.
pub fn compose(a: &Pose, b: &Pose) -> Pose {
    let d = rotate(a[2], [b[0], b[1]]);
    [a[0] + d[0], a[1] + d[1], a[2] + b[2]]
}

pub struct Step {
    pub x: Pose,
    /// by the start pose
    pub dx: [[f64; 3]; 3],
    /// by wheel scale and yaw-rate bias
    pub dg: [[f64; 2]; 3],
}

/// Pose after the odometry increment `u` over `dt` seconds with wheel scale `s` and yaw-rate bias `b`.
pub fn step(x: &Pose, u: &Pose, dt: f64, s: f64, b: f64) -> Step {
    let d = rotate(x[2], [u[0], u[1]]);
    Step {
        x: [x[0] + s * d[0], x[1] + s * d[1], x[2] + u[2] - b * dt],
        dx: [[1.0, 0.0, -s * d[1]], [0.0, 1.0, s * d[0]], [0.0, 0.0, 1.0]],
        dg: [[d[0], 0.0], [d[1], 0.0], [0.0, -dt]],
    }
}

/// Position of an antenna at `lever` in the body frame, and its derivative by the pose.
pub fn antenna(x: &Pose, lever: [f64; 2]) -> ([f64; 2], [[f64; 3]; 2]) {
    let d = rotate(x[2], lever);
    (
        [x[0] + d[0], x[1] + d[1]],
        [[1.0, 0.0, -d[1]], [0.0, 1.0, d[0]]],
    )
}

/// Pose minus measured pose with the heading wrapped. The derivative by `x` is the identity.
pub fn pose_error(x: &Pose, z: &Pose) -> Pose {
    [x[0] - z[0], x[1] - z[1], wrap(x[2] - z[2])]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{mismatch, Rng};

    fn pose(rng: &mut Rng) -> Pose {
        [20.0 * rng.normal(), 20.0 * rng.normal(), 3.0 * rng.normal()]
    }

    #[test]
    fn odometry_jacobians() {
        let mut rng = Rng(1);
        for _ in 0..100 {
            let x = pose(&mut rng);
            let u = [1.5 * rng.normal(), 0.3 * rng.normal(), 0.5 * rng.normal()];
            let dt = 0.1 + rng.uniform();
            let g = [1.0 + 0.05 * rng.normal(), 0.01 * rng.normal()];
            let at = step(&x, &u, dt, g[0], g[1]);
            assert!(mismatch(|x| step(x, &u, dt, g[0], g[1]).x, &x, &at.dx) < 1e-6);
            assert!(mismatch(|g| step(&x, &u, dt, g[0], g[1]).x, &g, &at.dg) < 1e-6);
        }
    }

    #[test]
    fn antenna_jacobian() {
        let mut rng = Rng(2);
        for _ in 0..100 {
            let x = pose(&mut rng);
            let lever = [rng.normal(), rng.normal()];
            assert!(mismatch(|x| antenna(x, lever).0, &x, &antenna(&x, lever).1) < 1e-6);
        }
    }

    #[test]
    fn pose_error_jacobian() {
        let mut rng = Rng(3);
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..100 {
            let (x, z) = (pose(&mut rng), pose(&mut rng));
            assert!(mismatch(|x| pose_error(x, &z), &x, &eye) < 1e-6);
        }
    }

    #[test]
    fn four_right_angles_close_a_square() {
        let side = [2.0, 0.0, PI / 2.0];
        let end = (0..4).fold([3.0, -1.0, 0.3], |x, _| compose(&x, &side));
        assert!((end[0] - 3.0).abs() < 1e-12 && (end[1] + 1.0).abs() < 1e-12);
        assert!((end[2] - 0.3 - TAU).abs() < 1e-12);
    }

    #[test]
    fn wrap_keeps_plus_pi() {
        assert_eq!(wrap(PI), PI);
        assert_eq!(wrap(-PI), PI);
        assert!((wrap(0.1 + 5.0 * TAU) - 0.1).abs() < 1e-12);
        assert!((wrap(-0.1 - 5.0 * TAU) + 0.1).abs() < 1e-12);
    }
}
