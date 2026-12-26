use navfuse_core::{Config, Error, FilterConfig, Gnss, GnssModel, Odometry, Poses};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn rows<const N: usize>(name: &str, a: &PyReadonlyArray2<f64>) -> PyResult<Vec<[f64; N]>> {
    let a = a.as_array();
    if a.ncols() != N {
        return Err(PyValueError::new_err(format!(
            "{name} needs {N} columns, got {}",
            a.ncols()
        )));
    }
    Ok(a.outer_iter()
        .map(|r| std::array::from_fn(|i| r[i]))
        .collect())
}

/// Overrides the fields of a config that the dict names. `field => read` sends the value through `read`.
macro_rules! settings {
    ($cfg:ident from $given:ident: $($field:ident $(=> $read:ident)?)+) => {
        for (key, v) in $given {
            let key: String = key.extract()?;
            match key.as_str() {
                $(stringify!($field) => $cfg.$field = v.extract()$(.and_then($read))??,)+
                _ => return Err(PyValueError::new_err(format!("unknown setting {key}"))),
            }
        }
    };
}

fn model(name: String) -> PyResult<GnssModel> {
    match name.as_str() {
        "white" => Ok(GnssModel::White),
        "correlated" => Ok(GnssModel::Correlated),
        _ => Err(PyValueError::new_err(format!("unknown gnss_model {name}"))),
    }
}

struct Streams {
    odo: (Vec<f64>, Vec<[f64; 3]>),
    gnss: (Vec<f64>, Vec<[f64; 2]>, Vec<f64>),
    poses: (Vec<f64>, Vec<[f64; 3]>, Vec<[f64; 2]>),
}

impl Streams {
    #[allow(clippy::too_many_arguments)]
    fn new(
        t_o: PyReadonlyArray1<f64>,
        u: PyReadonlyArray2<f64>,
        t_g: PyReadonlyArray1<f64>,
        z_g: PyReadonlyArray2<f64>,
        s_g: PyReadonlyArray1<f64>,
        t_p: PyReadonlyArray1<f64>,
        z_p: PyReadonlyArray2<f64>,
        s_p: PyReadonlyArray2<f64>,
    ) -> PyResult<Self> {
        let column = |a: PyReadonlyArray1<f64>| a.as_array().to_vec();
        Ok(Streams {
            odo: (column(t_o), rows("u", &u)?),
            gnss: (column(t_g), rows("z_g", &z_g)?, column(s_g)),
            poses: (column(t_p), rows("z_p", &z_p)?, rows("s_p", &s_p)?),
        })
    }

    fn run<T: Send>(
        &self,
        py: Python,
        f: impl FnOnce(&Odometry, &Gnss, &Poses) -> Result<T, Error> + Send,
    ) -> PyResult<T> {
        let odo = Odometry {
            t: &self.odo.0,
            u: &self.odo.1,
        };
        let gnss = Gnss {
            t: &self.gnss.0,
            z: &self.gnss.1,
            sigma: &self.gnss.2,
        };
        let poses = Poses {
            t: &self.poses.0,
            z: &self.poses.1,
            sigma: &self.poses.2,
        };
        py.detach(|| f(&odo, &gnss, &poses)).map_err(|e| match e {
            Error::Solver { .. } => PyRuntimeError::new_err(e.to_string()),
            _ => PyValueError::new_err(e.to_string()),
        })
    }
}

fn track<'py>(
    py: Python<'py>,
    t: Vec<f64>,
    x: Vec<[f64; 3]>,
    cov: Vec<[f64; 9]>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = t.len();
    let d = PyDict::new(py);
    d.set_item("t", t.into_pyarray(py))?;
    d.set_item("x", x.into_flattened().into_pyarray(py).reshape([n, 3])?)?;
    d.set_item(
        "cov",
        cov.into_flattened().into_pyarray(py).reshape([n, 3, 3])?,
    )?;
    Ok(d)
}

/// Batch smoother on flat float64 arrays.
/// Returns t, x (n, 3), cov (n, 3, 3), scale, bias, gnss_weight, gnss_error (n, 2), iters, cost.
/// gnss_model: "white" or "correlated". gnss_error has no rows with "white".
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn smooth<'py>(
    py: Python<'py>,
    t_o: PyReadonlyArray1<'py, f64>,
    u: PyReadonlyArray2<'py, f64>,
    t_g: PyReadonlyArray1<'py, f64>,
    z_g: PyReadonlyArray2<'py, f64>,
    s_g: PyReadonlyArray1<'py, f64>,
    t_p: PyReadonlyArray1<'py, f64>,
    z_p: PyReadonlyArray2<'py, f64>,
    s_p: PyReadonlyArray2<'py, f64>,
    init: Option<PyReadonlyArray2<'py, f64>>,
    cfg: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut c = Config::default();
    settings!(c from cfg: stride q_xy q_th gnss_sigma gnss_model => model inflate white corr tau gate
        kernel_c mu0 max_iters tol scale_prior bias_prior lever fit_scale fit_bias init_filter);
    let streams = Streams::new(t_o, u, t_g, z_g, s_g, t_p, z_p, s_p)?;
    let init = init.map(|x| rows("init", &x)).transpose()?;
    let out = streams.run(py, |odo, gnss, poses| {
        navfuse_core::smooth(odo, gnss, poses, init.as_deref(), &c)
    })?;

    let d = track(py, out.t, out.x, out.cov)?;
    d.set_item("scale", out.scale)?;
    d.set_item("bias", out.bias)?;
    d.set_item("gnss_weight", out.gnss_weight.into_pyarray(py))?;
    let n = out.gnss_error.len();
    let error = out.gnss_error.into_flattened().into_pyarray(py);
    d.set_item("gnss_error", error.reshape([n, 2])?)?;
    d.set_item("iters", out.iters)?;
    d.set_item("cost", out.cost.into_pyarray(py))?;
    Ok(d)
}

/// Online filter on the same arrays, one row per odometry sample.
/// Returns t, x (n, 3), cov (n, 3, 3), scale, bias, mode, score, noise_scale, fix_use, events (k, 3: time, kind, value).
/// mode: 0 one filter, 1 forked without the new fixes, 2 forked with them.
/// noise_scale: factor on the white variance of the fixes.
/// fix_use: 0 used, 1 rejected, 2 forked the filter, 3 scored, 255 outside the odometry.
/// kind: 1 fork, 2 fixes trusted, 3 fixes dropped.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn filter<'py>(
    py: Python<'py>,
    t_o: PyReadonlyArray1<'py, f64>,
    u: PyReadonlyArray2<'py, f64>,
    t_g: PyReadonlyArray1<'py, f64>,
    z_g: PyReadonlyArray2<'py, f64>,
    s_g: PyReadonlyArray1<'py, f64>,
    t_p: PyReadonlyArray1<'py, f64>,
    z_p: PyReadonlyArray2<'py, f64>,
    s_p: PyReadonlyArray2<'py, f64>,
    cfg: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut c = FilterConfig::default();
    settings!(c from cfg: q_xy q_th q_bias gnss_sigma white adapt adapt_rate adapt_max corr tau gate
        lever recover t_gap d_ev tau_m cap l_trust l_drop l_max kappa floor pen t_mem);
    let streams = Streams::new(t_o, u, t_g, z_g, s_g, t_p, z_p, s_p)?;
    let out = streams.run(py, |odo, gnss, poses| {
        navfuse_core::filter(odo, gnss, poses, &c)
    })?;

    let events: Vec<f64> = out
        .events
        .iter()
        .flat_map(|e| [e.t, e.kind.into(), e.value])
        .collect();
    let d = track(py, out.t, out.x, out.cov)?;
    d.set_item("scale", out.scale.into_pyarray(py))?;
    d.set_item("bias", out.bias.into_pyarray(py))?;
    d.set_item("mode", out.mode.into_pyarray(py))?;
    d.set_item("score", out.score.into_pyarray(py))?;
    d.set_item("noise_scale", out.noise_scale.into_pyarray(py))?;
    d.set_item("fix_use", out.fix_use.into_pyarray(py))?;
    d.set_item(
        "events",
        events.into_pyarray(py).reshape([out.events.len(), 3])?,
    )?;
    Ok(d)
}

#[pymodule]
#[pyo3(name = "_core")]
fn exports(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(smooth, m)?)?;
    m.add_function(wrap_pyfunction!(filter, m)?)
}
