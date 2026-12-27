use super::{Bounds, EPS, Factors, Problem, Result, Roots, dqds, ensure};

impl Problem<'_> {
    pub(super) fn initial(&self, start: usize, end: usize) -> Result<(Factors, Roots)> {
        let n = end - start;
        let d = &self.d[start..end];
        let e = &self.e[start..end - 1];
        let bounds = Bounds::enclosing(&self.rows[start..end]);
        let left = edge(d, e, bounds, self.pivot, 1)?.max(bounds.lower);
        let right = edge(d, e, bounds, self.pivot, n)?.min(bounds.upper);
        let width = right - left;
        let count = |x: f64| {
            let mut t = d[0] - x;
            let mut below = usize::from(t <= 0.);
            for i in 1..n {
                t = (d[i] - x) - (e[i - 1] * e[i - 1]) / t;
                below += usize::from(t <= 0.);
            }
            below
        };
        // choose the end with more nearby eigenvalues, leaving room for the shift to back off
        let positive = count(left + 0.25 * width) + count(right - 0.25 * width) > n;
        let sign = if positive { 1. } else { -1. };
        let size = self.d.len() as f64;
        let mut shift = if positive { left } else { right };
        let mut step = (width * EPS)
            .mul_add(size, 2. * self.pivot)
            .max(2. * EPS * shift.abs());
        let mut diag = vec![0.; n];
        let mut l = vec![0.; n - 1];
        for attempt in 1..=6 {
            diag[0] = d[0] - shift;
            for i in 0..n - 1 {
                l[i] = e[i] * (1. / diag[i]);
                diag[i + 1] = (-l[i]).mul_add(e[i], d[i + 1] - shift);
            }
            if diag
                .iter()
                .all(|&x| sign * x >= 0. && x.abs() <= 64. * width)
            {
                break;
            }
            ensure!(
                attempt < 6,
                "failed to factor the shifted tridiagonal matrix"
            );
            if attempt == 5 {
                let edge = if positive { bounds.lower } else { bounds.upper };
                shift = (-sign * 2. * width * EPS).mul_add(size, edge) - sign * 4. * self.pivot;
            } else {
                shift -= sign * step;
                step *= 2.;
            }
        }
        perturb(&mut diag, &mut l);

        let q: Vec<_> = diag.iter().map(|v| v.abs()).collect();
        let off: Vec<_> = l.iter().zip(&q).map(|(v, x)| v * v * x).collect();
        let mut shifted = dqds::eigenvalues(&q, &off)?;
        if positive {
            shifted.reverse();
        } else {
            for v in &mut shifted {
                *v = -*v;
            }
        }
        let tol = (n as f64).ln() * 4. * EPS;
        let error: Vec<_> = shifted.iter().map(|x| tol * x.abs()).collect();
        let mut gap = vec![0.; n];
        for i in 0..n - 1 {
            gap[i] = (shifted[i + 1] - error[i + 1] - (shifted[i] + error[i])).max(0.);
        }
        gap[n - 1] = (self.bounds.upper - shift - (shifted[n - 1] + error[n - 1])).max(0.);
        let values = shifted.iter().map(|x| x + shift).collect();
        Ok((
            Factors { d: diag, l, shift },
            Roots {
                shifted,
                error,
                gap,
                values,
            },
        ))
    }
}

// dlarrk bisects the two extreme roots before choosing a representation
fn edge(d: &[f64], e: &[f64], bounds: Bounds, pivot: f64, index: usize) -> Result<f64> {
    let norm = bounds.lower.abs().max(bounds.upper.abs());
    let margin = 2. * norm * EPS;
    let mut left = (-margin).mul_add(d.len() as f64, bounds.lower) - 4. * pivot;
    let mut right = margin.mul_add(d.len() as f64, bounds.upper) + 4. * pivot;
    let mut remaining = ((norm + pivot).ln() - pivot.ln()) / 2_f64.ln() + 3.;
    loop {
        let mid = 0.5 * (left + right);
        let width = (right - left).abs();
        if width < (4. * pivot).max(EPS.sqrt() * left.abs().max(right.abs())) {
            let sign = if index == 1 { -1. } else { 1. };
            let x = mid + sign * 0.5 * width;
            return Ok((sign * 100. * EPS).mul_add(x.abs(), x));
        }
        ensure!(remaining > 0., "failed to bracket a covariance eigenvalue");
        remaining -= 1.;
        let mut t = d[0] - mid;
        let mut below = 0;
        for i in 0..d.len() {
            if i > 0 {
                t = d[i] - (e[i - 1] * e[i - 1]) / t - mid;
            }
            if t.abs() < pivot {
                t = -pivot;
            }
            below += usize::from(t <= 0.);
        }
        if below >= index {
            right = mid;
        } else {
            left = mid;
        }
    }
}

// dlarnv starts from four base 4096 digits set to one for each block
fn perturb(d: &mut [f64], l: &mut [f64]) {
    let mut seed = 0x001001001001_u64;
    let mut next = || {
        seed = seed.wrapping_mul(33952834046453) & ((1 << 48) - 1);
        seed as f64 / ((1_u64 << 47) as f64) - 1.
    };
    let last = d.len() - 1;
    for v in &mut d[..last] {
        *v *= 1. + 8. * EPS * next();
    }
    d[last] *= 1. + 4. * EPS * next();
    for v in l {
        *v *= 1. + 8. * EPS * next();
    }
}
