//! Symmetric positive definite systems with NxN blocks on three diagonals and a dense border:
//!
//! ```text
//! [ A   B ] [x]   [f]
//! [ B'  C ] [y] = [g]
//! ```

use crate::mat::{mul, transpose};

pub type Block<const N: usize> = [[f64; N]; N];

/// A pivot below this share of its diagonal entry counts as zero.
const PIVOT: f64 = 1e-11;

pub struct System<const N: usize> {
    pub diag: Vec<Block<N>>,
    /// blocks (k, k + 1)
    pub upper: Vec<Block<N>>,
    pub rhs: Vec<[f64; N]>,
    /// Nn x m, row by row
    pub border: Vec<f64>,
    /// m x m
    pub corner: Vec<f64>,
    pub corner_rhs: Vec<f64>,
}

pub struct Factor<const N: usize> {
    /// Cholesky factors of the pivot blocks D
    chol: Vec<Block<N>>,
    /// D^-1 times the upper block
    gain: Vec<Block<N>>,
    /// A^-1 B
    w: Vec<f64>,
    /// Cholesky factor of C - B' A^-1 B
    schur: Vec<f64>,
    m: usize,
}

/// Lower factor in place, false when a pivot vanishes next to its entry in `scale`.
fn cholesky(a: &mut [f64], scale: &[f64]) -> bool {
    let n = scale.len();
    for i in 0..n {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum();
            let v = a[i * n + j] - dot;
            if i > j {
                a[i * n + j] = v / a[j * n + j];
            } else if v > PIVOT * scale[i] {
                a[i * n + i] = v.sqrt();
            } else {
                return false;
            }
        }
    }
    true
}

fn cholesky_solve(l: &[f64], b: &mut [f64]) {
    let n = b.len();
    for i in 0..n {
        let dot: f64 = (0..i).map(|k| l[i * n + k] * b[k]).sum();
        b[i] = (b[i] - dot) / l[i * n + i];
    }
    for i in (0..n).rev() {
        let dot: f64 = (i + 1..n).map(|k| l[k * n + i] * b[k]).sum();
        b[i] = (b[i] - dot) / l[i * n + i];
    }
}

impl<const N: usize> System<N> {
    /// Zeros for `n` nodes and `m` border columns.
    pub fn new(n: usize, m: usize) -> Self {
        System {
            diag: vec![[[0.0; N]; N]; n],
            upper: vec![[[0.0; N]; N]; n - 1],
            rhs: vec![[0.0; N]; n],
            border: vec![0.0; N * n * m],
            corner: vec![0.0; m * m],
            corner_rhs: vec![0.0; m],
        }
    }

    /// Adds the least squares row `r` with derivatives `j0` by node `k`, `j1` by node `k + 1` and `jb` by the border.
    /// An empty `jb` stands for zeros.
    pub fn add(&mut self, k: usize, j0: &[f64; N], j1: &[f64; N], jb: &[f64], r: f64) {
        let m = self.corner_rhs.len();
        for i in 0..N {
            for j in 0..N {
                self.diag[k][i][j] += j0[i] * j0[j];
                self.diag[k + 1][i][j] += j1[i] * j1[j];
                self.upper[k][i][j] += j0[i] * j1[j];
            }
            self.rhs[k][i] -= j0[i] * r;
            self.rhs[k + 1][i] -= j1[i] * r;
            for (c, b) in jb.iter().enumerate() {
                self.border[(N * k + i) * m + c] += j0[i] * b;
                self.border[(N * k + N + i) * m + c] += j1[i] * b;
            }
        }
        for (c, b) in jb.iter().enumerate() {
            for (d, e) in jb.iter().enumerate() {
                self.corner[c * m + d] += b * e;
            }
            self.corner_rhs[c] -= b * r;
        }
    }

    /// Block LDL' of the band and Schur complement of the border.
    /// Fails with the first node whose pivot block is not positive definite, `n` stands for the border.
    pub fn factor(&self) -> Result<Factor<N>, usize> {
        let (n, m) = (self.diag.len(), self.corner_rhs.len());
        let mut f = Factor {
            chol: Vec::with_capacity(n),
            gain: Vec::with_capacity(n),
            w: self.border.clone(),
            schur: self.corner.clone(),
            m,
        };
        for k in 0..n {
            let mut d = self.diag[k];
            let scale: [f64; N] = std::array::from_fn(|i| d[i][i]);
            if k > 0 {
                let fill = mul(&transpose(&self.upper[k - 1]), &f.gain[k - 1]);
                for i in 0..N {
                    for j in 0..N {
                        d[i][j] -= fill[i][j];
                    }
                }
            }
            if !cholesky(d.as_flattened_mut(), &scale) {
                return Err(k);
            }
            if k + 1 < n {
                let mut columns = transpose(&self.upper[k]);
                for c in &mut columns {
                    cholesky_solve(d.as_flattened(), c);
                }
                f.gain.push(transpose(&columns));
            }
            f.chol.push(d);
        }

        let mut w = std::mem::take(&mut f.w);
        f.band_solve(&mut w, m);
        for i in 0..N * n {
            for c in 0..m {
                for d in 0..m {
                    f.schur[c * m + d] -= self.border[i * m + c] * w[i * m + d];
                }
            }
        }
        f.w = w;
        let scale: Vec<f64> = (0..m).map(|c| self.corner[c * m + c]).collect();
        if !cholesky(&mut f.schur, &scale) {
            return Err(n);
        }
        Ok(f)
    }
}

impl<const N: usize> Factor<N> {
    /// Solves A v = v in place, `v` holds `cols` columns row by row.
    fn band_solve(&self, v: &mut [f64], cols: usize) {
        let n = self.chol.len();
        for c in 0..cols {
            let at = |k: usize, i: usize| (N * k + i) * cols + c;
            for k in 1..n {
                for i in 0..N {
                    for j in 0..N {
                        v[at(k, i)] -= self.gain[k - 1][j][i] * v[at(k - 1, j)];
                    }
                }
            }
            for k in (0..n).rev() {
                let mut b: [f64; N] = std::array::from_fn(|i| v[at(k, i)]);
                cholesky_solve(self.chol[k].as_flattened(), &mut b);
                for i in 0..N {
                    if k + 1 < n {
                        for j in 0..N {
                            b[i] -= self.gain[k][i][j] * v[at(k + 1, j)];
                        }
                    }
                    v[at(k, i)] = b[i];
                }
            }
        }
    }

    /// `x` and `y` for the right hand sides `f` and `g`.
    pub fn solve(&self, f: &[[f64; N]], g: &[f64]) -> (Vec<[f64; N]>, Vec<f64>) {
        let m = self.m;
        let mut x = f.to_vec();
        let mut y = g.to_vec();
        self.band_solve(x.as_flattened_mut(), 1);
        for (i, f) in f.as_flattened().iter().enumerate() {
            for c in 0..m {
                y[c] -= self.w[i * m + c] * f;
            }
        }
        cholesky_solve(&self.schur, &mut y);
        for (i, x) in x.as_flattened_mut().iter_mut().enumerate() {
            for c in 0..m {
                *x -= self.w[i * m + c] * y[c];
            }
        }
        (x, y)
    }

    /// Diagonal blocks of the inverse for all nodes.
    pub fn marginals(&self) -> Vec<Block<N>> {
        let (n, m) = (self.chol.len(), self.m);
        let mut corner = vec![0.0; m * m];
        for c in 0..m {
            corner[c * m + c] = 1.0;
            cholesky_solve(&self.schur, &mut corner[c * m..(c + 1) * m]);
        }
        let mut out = vec![[[0.0; N]; N]; n];
        let mut band = [[0.0; N]; N];
        for k in (0..n).rev() {
            let mut inv = [[0.0; N]; N];
            for (i, row) in inv.iter_mut().enumerate() {
                row[i] = 1.0;
                cholesky_solve(self.chol[k].as_flattened(), row);
            }
            if k + 1 < n {
                let fill = mul(&mul(&self.gain[k], &band), &transpose(&self.gain[k]));
                for i in 0..N {
                    for j in 0..N {
                        inv[i][j] += fill[i][j];
                    }
                }
            }
            band = inv;
            let w = &self.w[N * k * m..N * (k + 1) * m];
            for i in 0..N {
                for j in 0..N {
                    let mut v = band[i][j];
                    for c in 0..m {
                        for d in 0..m {
                            v += w[i * m + c] * corner[c * m + d] * w[j * m + d];
                        }
                    }
                    out[k][i][j] = v;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    type Dense = Vec<Vec<f64>>;

    fn gauss(mut a: Dense, mut b: Dense) -> Dense {
        let n = a.len();
        for c in 0..n {
            let p = (c..n)
                .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
                .unwrap();
            a.swap(c, p);
            b.swap(c, p);
            for r in (0..n).filter(|&r| r != c) {
                let f = a[r][c] / a[c][c];
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                for k in 0..b[r].len() {
                    b[r][k] -= f * b[c][k];
                }
            }
        }
        for r in 0..n {
            for v in &mut b[r] {
                *v /= a[r][r];
            }
        }
        b
    }

    /// J'J + 0.1 I with random rows that touch two neighbours and the border
    fn random_spd<const N: usize>(n: usize, m: usize, rng: &mut Rng) -> Dense {
        let size = N * n + m;
        let mut a = vec![vec![0.0; size]; size];
        for i in 0..size {
            a[i][i] = 0.1;
        }
        for row in 0..4 * n {
            let k = row / 4;
            let mut j = vec![0.0; size];
            for i in (N * k..(N * k + 2 * N).min(N * n)).chain(N * n..size) {
                j[i] = rng.normal();
            }
            for r in 0..size {
                for c in 0..size {
                    a[r][c] += j[r] * j[c];
                }
            }
        }
        a
    }

    fn banded<const N: usize>(a: &Dense, f: &[f64], n: usize, m: usize) -> System<N> {
        let mut sys = System::new(n, m);
        for k in 0..n {
            for i in 0..N {
                let row = &a[N * k + i];
                for j in 0..N {
                    sys.diag[k][i][j] = row[N * k + j];
                    if k + 1 < n {
                        sys.upper[k][i][j] = row[N * k + N + j];
                    }
                }
                for c in 0..m {
                    sys.border[(N * k + i) * m + c] = row[N * n + c];
                }
                sys.rhs[k][i] = f[N * k + i];
            }
        }
        for c in 0..m {
            for d in 0..m {
                sys.corner[c * m + d] = a[N * n + c][N * n + d];
            }
            sys.corner_rhs[c] = f[N * n + c];
        }
        sys
    }

    fn solve<const N: usize>(sys: &System<N>) -> Vec<f64> {
        let (x, y) = sys.factor().unwrap().solve(&sys.rhs, &sys.corner_rhs);
        x.into_iter().flatten().chain(y).collect()
    }

    fn relative(got: impl Iterator<Item = f64>, want: impl Iterator<Item = f64>) -> f64 {
        let (mut off, mut size) = (0.0f64, 0.0f64);
        for (g, w) in got.zip(want) {
            off = off.max((g - w).abs());
            size = size.max(w.abs());
        }
        off / size
    }

    fn dense_elimination<const N: usize>(rng: &mut Rng) {
        for n in [1, 2, 7, 40] {
            for m in [0, 1, 2, 5, 8] {
                let size = N * n + m;
                let a = random_spd::<N>(n, m, rng);
                let f: Vec<f64> = (0..size).map(|_| rng.normal()).collect();
                let sys = banded::<N>(&a, &f, n, m);

                // the identity next to f gives the inverse and the solution in one go
                let mut b = vec![vec![0.0; size + 1]; size];
                for i in 0..size {
                    b[i][i] = 1.0;
                    b[i][size] = f[i];
                }
                let dense = gauss(a, b);
                let off = relative(solve(&sys).into_iter(), dense.iter().map(|r| r[size]));
                assert!(off < 1e-9, "solution N {N} n {n} m {m}: {off:e}");

                let blocks =
                    (0..n).flat_map(|k| (0..N * N).map(move |i| (N * k + i / N, N * k + i % N)));
                let got = sys.factor().unwrap().marginals();
                let off = relative(
                    got.into_iter().flatten().flatten(),
                    blocks.map(|(r, c)| dense[r][c]),
                );
                assert!(off < 1e-8, "marginals N {N} n {n} m {m}: {off:e}");
            }
        }
    }

    #[test]
    fn matches_dense_elimination() {
        let mut rng = Rng(4);
        dense_elimination::<3>(&mut rng);
        dense_elimination::<5>(&mut rng);
    }

    fn sum_of_rows<const N: usize>(rng: &mut Rng) {
        let (n, m, size) = (3, 2, 3 * N + 2);
        let mut sys = System::<N>::new(n, m);
        let mut a = vec![vec![0.0; size]; size];
        let mut f = vec![0.0; size];
        for row in 0..40 {
            let k = row % 2;
            let j: Vec<f64> = (0..2 * N + m).map(|_| rng.normal()).collect();
            let r = rng.normal();
            let [j0, j1] = [0, N].map(|from| std::array::from_fn(|i| j[from + i]));
            sys.add(k, &j0, &j1, &j[2 * N..], r);
            let at = |i: usize| if i < 2 * N { N * k + i } else { N + i };
            for p in 0..j.len() {
                f[at(p)] -= j[p] * r;
                for q in 0..j.len() {
                    a[at(p)][at(q)] += j[p] * j[q];
                }
            }
        }
        let want = solve(&banded::<N>(&a, &f, n, m));
        assert!(relative(solve(&sys).into_iter(), want.into_iter()) < 1e-10);
    }

    #[test]
    fn rows_add_up_to_the_normal_equations() {
        let mut rng = Rng(5);
        sum_of_rows::<3>(&mut rng);
        sum_of_rows::<5>(&mut rng);
    }

    fn missing_pivot<const N: usize>() {
        let mut sys = System::<N>::new(3, 1);
        for d in &mut sys.diag {
            for i in 0..N {
                d[i][i] = 1.0;
            }
        }
        assert_eq!(sys.factor().err(), Some(3));
        sys.corner[0] = 1.0;
        assert!(sys.factor().is_ok());
        sys.diag[1][N - 1][N - 1] = 0.0;
        assert_eq!(sys.factor().err(), Some(1));
        sys.diag[1][N - 1][N - 1] = f64::NAN;
        assert_eq!(sys.factor().err(), Some(1));
    }

    #[test]
    fn names_the_node_without_a_pivot() {
        missing_pivot::<3>();
        missing_pivot::<5>();
    }
}
