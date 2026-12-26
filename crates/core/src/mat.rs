pub fn mul<const R: usize, const K: usize, const C: usize>(
    a: &[[f64; K]; R],
    b: &[[f64; C]; K],
) -> [[f64; C]; R] {
    let mut m = [[0.0; C]; R];
    for i in 0..R {
        for j in 0..C {
            for k in 0..K {
                m[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    m
}

pub fn inverse(a: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [
        [a[1][1] / det, -a[0][1] / det],
        [-a[1][0] / det, a[0][0] / det],
    ]
}

pub fn transpose<const R: usize, const C: usize>(a: &[[f64; C]; R]) -> [[f64; R]; C] {
    let mut m = [[0.0; R]; C];
    for i in 0..R {
        for j in 0..C {
            m[j][i] = a[i][j];
        }
    }
    m
}
