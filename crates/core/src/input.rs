use std::fmt;
use std::ops::Range;

/// What the smoother takes the errors of the fixes for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GnssModel {
    /// independent, their sigmas widened by `Config::inflate`
    White,
    /// a slow drift, estimated along with the poses, plus independent noise
    #[default]
    Correlated,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// odometry samples per node
    pub stride: usize,
    /// odometry position noise, m per sqrt(m)
    pub q_xy: f64,
    /// odometry heading noise, rad per sqrt(m or rad)
    pub q_th: f64,
    /// for fixes that bring no sigma of their own, m
    pub gnss_sigma: f64,
    pub gnss_model: GnssModel,
    /// `White`: factor on GNSS sigmas, fix errors are correlated in time
    pub inflate: f64,
    /// `Correlated`: independent part of the fix error, in sigmas of the fix
    pub white: f64,
    /// `Correlated`: slow part of the fix error, in units of `gnss_sigma`
    pub corr: f64,
    /// `Correlated`: correlation time of the slow part, s
    pub tau: f64,
    /// `Correlated`: fixes are left out when their squared distance from the `White` track is above this many variances
    pub gate: f64,
    /// width of the robust kernel in sigmas
    pub kernel_c: f64,
    /// widening of the kernel at the first iteration, halved every step
    pub mu0: f64,
    pub max_iters: usize,
    /// largest pose update of a converged step, m and rad
    pub tol: f64,
    pub scale_prior: f64,
    /// rad/s
    pub bias_prior: f64,
    /// antenna in the body frame, m
    pub lever: [f64; 2],
    pub fit_scale: bool,
    pub fit_bias: bool,
    /// first guess from the online filter
    pub init_filter: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            stride: 5,
            q_xy: 0.02,
            q_th: 0.002,
            gnss_sigma: 3.0,
            gnss_model: GnssModel::default(),
            inflate: 5.0,
            white: 0.5,
            corr: 4.0 / 3.0,
            tau: 60.0,
            gate: 13.8,
            kernel_c: 2.5,
            mu0: 64.0,
            max_iters: 25,
            tol: 1e-3,
            scale_prior: 0.02,
            bias_prior: 1e-3,
            lever: [0.0; 2],
            fit_scale: true,
            fit_bias: true,
            init_filter: false,
        }
    }
}

/// Body-frame increments `(dx, dy, dth)`, row `i` from `t[i - 1]` to `t[i]`. Row 0 is ignored.
#[derive(Debug, Clone, Copy)]
pub struct Odometry<'a> {
    pub t: &'a [f64],
    pub u: &'a [[f64; 3]],
}

/// Antenna positions `(east, north)`. A sigma of 0 or less stands for `Config::gnss_sigma`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gnss<'a> {
    pub t: &'a [f64],
    pub z: &'a [[f64; 2]],
    pub sigma: &'a [f64],
}

/// Poses `(x, y, th)` from another source with `(sigma_xy, sigma_th)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Poses<'a> {
    pub t: &'a [f64],
    pub z: &'a [[f64; 3]],
    pub sigma: &'a [[f64; 2]],
}

impl<'a> Gnss<'a> {
    pub(crate) fn cut(&self, r: &Range<usize>) -> Gnss<'a> {
        Gnss {
            t: &self.t[r.clone()],
            z: &self.z[r.clone()],
            sigma: &self.sigma[r.clone()],
        }
    }
}

impl<'a> Poses<'a> {
    pub(crate) fn cut(&self, r: &Range<usize>) -> Poses<'a> {
        Poses {
            t: &self.t[r.clone()],
            z: &self.z[r.clone()],
            sigma: &self.sigma[r.clone()],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    TooFewSamples { got: usize, need: usize },
    OutOfOrder { stream: &'static str, index: usize },
    NotFinite { stream: &'static str, index: usize },
    BadSigma { stream: &'static str, index: usize },
    Length { stream: &'static str },
    Setting(&'static str),
    Solver { node: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::TooFewSamples { got, need } => {
                write!(f, "{got} odometry samples, at least {need} needed")
            }
            Error::OutOfOrder { stream, index } => {
                write!(f, "{stream} times are not increasing at index {index}")
            }
            Error::NotFinite { stream, index } => write!(
                f,
                "{stream} has a value that is not finite at index {index}"
            ),
            Error::BadSigma { stream, index } => {
                write!(f, "{stream} sigma has to be positive at index {index}")
            }
            Error::Length { stream } => write!(f, "{stream} arrays have the wrong length"),
            Error::Setting(name) => write!(f, "setting {name} is out of range"),
            Error::Solver { node } => write!(f, "normal equations break down at node {node}"),
        }
    }
}

impl std::error::Error for Error {}

/// Indices of the sorted times in `from..=to`.
pub(crate) fn span(t: &[f64], from: f64, to: f64) -> Range<usize> {
    t.partition_point(|&v| v < from)..t.partition_point(|&v| v <= to)
}

impl Config {
    pub(crate) fn check(&self) -> Result<(), Error> {
        let above = |v: f64| v.is_finite() && v > 0.0;
        let settings = [
            ("stride", self.stride > 0),
            ("q_xy", self.q_xy == 0.0 || above(self.q_xy)),
            ("q_th", self.q_th == 0.0 || above(self.q_th)),
            ("gnss_sigma", above(self.gnss_sigma)),
            ("inflate", above(self.inflate)),
            ("white", above(self.white)),
            ("corr", above(self.corr)),
            ("tau", above(self.tau)),
            ("gate", above(self.gate)),
            ("kernel_c", above(self.kernel_c)),
            ("mu0", self.mu0.is_finite()),
            ("max_iters", self.max_iters > 0),
            ("tol", self.tol.is_finite()),
            ("scale_prior", above(self.scale_prior)),
            ("bias_prior", above(self.bias_prior)),
            ("lever", self.lever.iter().all(|l| l.is_finite())),
        ];
        match settings.iter().find(|s| !s.1) {
            Some(s) => Err(Error::Setting(s.0)),
            None => Ok(()),
        }
    }

    /// variance of the slow part of the fix error
    pub(crate) fn slow(&self) -> f64 {
        (self.corr * self.gnss_sigma).powi(2)
    }
}

fn times(stream: &'static str, t: &[f64], strict: bool) -> Result<(), Error> {
    for index in 0..t.len() {
        if !t[index].is_finite() {
            return Err(Error::NotFinite { stream, index });
        }
        if index > 0 && (t[index] < t[index - 1] || strict && t[index] == t[index - 1]) {
            return Err(Error::OutOfOrder { stream, index });
        }
    }
    Ok(())
}

pub(crate) fn finite<const N: usize>(
    stream: &'static str,
    rows: &[[f64; N]],
    from: usize,
) -> Result<(), Error> {
    match (from..rows.len()).find(|&i| rows[i].iter().any(|v| !v.is_finite())) {
        Some(index) => Err(Error::NotFinite { stream, index }),
        None => Ok(()),
    }
}

/// `need` is the smallest number of odometry samples
pub(crate) fn check(odo: &Odometry, gnss: &Gnss, poses: &Poses, need: usize) -> Result<(), Error> {
    let (n, m, k) = (odo.t.len(), gnss.t.len(), poses.t.len());
    if n < need {
        return Err(Error::TooFewSamples { got: n, need });
    }
    let lengths = [
        ("odometry", odo.u.len() == n),
        ("gnss", gnss.z.len() == m && gnss.sigma.len() == m),
        ("poses", poses.z.len() == k && poses.sigma.len() == k),
    ];
    if let Some(l) = lengths.iter().find(|l| !l.1) {
        return Err(Error::Length { stream: l.0 });
    }
    times("odometry", odo.t, true)?;
    finite("odometry", odo.u, 1)?;
    times("gnss", gnss.t, false)?;
    finite("gnss", gnss.z, 0)?;
    if let Some(index) = gnss.sigma.iter().position(|s| !s.is_finite()) {
        return Err(Error::NotFinite {
            stream: "gnss",
            index,
        });
    }
    times("poses", poses.t, false)?;
    finite("poses", poses.z, 0)?;
    finite("poses", poses.sigma, 0)?;
    if let Some(index) = poses.sigma.iter().position(|s| s[0] <= 0.0 || s[1] <= 0.0) {
        return Err(Error::BadSigma {
            stream: "poses",
            index,
        });
    }
    Ok(())
}
