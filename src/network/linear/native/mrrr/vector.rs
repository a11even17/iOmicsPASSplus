use super::{EPS, Result, Roots, Transform, ensure};
use crate::math::{self, Fma};

struct Estimate {
    twist: usize,
    negative: usize,
    inverse_norm: f64,
    residual: f64,
    correction: f64,
}

impl Transform<'_> {
    // dlar1v joins the two factorizations where the inverse column has the largest norm
    fn estimate(
        &self,
        lambda: f64,
        twist: Option<usize>,
        gap: f64,
        z: &mut [f64],
        work: &mut [f64],
    ) -> Estimate {
        let n = z.len();
        let (d, l) = (&self.factors.d, &self.factors.l);
        let (lo, hi) = twist.map_or((0, n - 1), |r| (r, r));
        let (lower, work) = work.split_at_mut(n);
        let (upper, work) = work.split_at_mut(n);
        let (s, p) = work.split_at_mut(n);
        let (mut left, mut right) = (0, 0);
        let mut slow = false;
        s[0] = 0.;
        for retry in [false, true] {
            left = 0;
            let mut t = -lambda;
            for i in 0..hi {
                let mut pivot = d[i] + t;
                if retry && pivot.abs() < self.pivot {
                    pivot = -self.pivot;
                }
                lower[i] = self.ld[i] / pivot;
                left += usize::from(i < lo && pivot < 0.);
                s[i + 1] = if retry && lower[i] == 0. {
                    self.lld[i]
                } else {
                    t * lower[i] * l[i]
                };
                t = s[i + 1] - lambda;
            }
            if !t.is_nan() {
                break;
            }
            slow = true;
        }
        p[n - 1] = d[n - 1] - lambda;
        for retry in [false, true] {
            right = 0;
            for i in (lo..n - 1).rev() {
                let mut pivot = self.lld[i] + p[i + 1];
                if retry && pivot.abs() < self.pivot {
                    pivot = -self.pivot;
                }
                let ratio = d[i] / pivot;
                right += usize::from(pivot < 0.);
                upper[i] = l[i] * ratio;
                p[i] = if retry && ratio == 0. {
                    d[i] - lambda
                } else {
                    p[i + 1].fma(ratio, -lambda)
                };
            }
            if !p[lo].is_nan() {
                break;
            }
            slow = true;
        }

        let negative = left + right + usize::from(s[lo] + p[lo] < 0.);
        let (mut r, mut gamma) = (lo, f64::INFINITY);
        for i in lo..=hi {
            let mut candidate = s[i] + p[i];
            if candidate == 0. {
                candidate = EPS * s[i];
            }
            if candidate.abs() <= gamma.abs() {
                r = i;
                gamma = candidate;
            }
        }

        z[r] = 1.;
        let mut sum = 1.;
        for i in (0..r).rev() {
            z[i] = if slow && z[i + 1] == 0. {
                -(self.ld[i + 1] / self.ld[i]) * z[i + 2]
            } else {
                -lower[i] * z[i + 1]
            };
            if (z[i].abs() + z[i + 1].abs()) * self.ld[i].abs() < gap {
                z[..=i].fill(0.);
                break;
            }
            sum = z[i].fma(z[i], sum);
        }
        for i in r..n - 1 {
            z[i + 1] = if slow && z[i] == 0. {
                -(self.ld[i - 1] / self.ld[i]) * z[i - 1]
            } else {
                -upper[i] * z[i]
            };
            if (z[i].abs() + z[i + 1].abs()) * self.ld[i].abs() < gap {
                z[i + 1..].fill(0.);
                break;
            }
            sum = z[i + 1].fma(z[i + 1], sum);
        }
        let inverse = 1. / sum;
        let inverse_norm = inverse.sqrt();
        Estimate {
            twist: r,
            negative,
            inverse_norm,
            residual: gamma.abs() * inverse_norm,
            correction: gamma * inverse,
        }
    }

    pub(super) fn vector(
        &self,
        roots: &mut Roots,
        k: usize,
        z: &mut [f64],
        work: &mut [f64],
    ) -> Result<()> {
        let n = z.len();
        let mut lambda = roots.shifted[k];
        let mut left = lambda - roots.error[k];
        let mut right = lambda + roots.error[k];
        let edge = EPS * left.abs().max(right.abs());
        let lgap = if k == 0 { edge } else { roots.gap[k - 1] };
        let rgap = if k == n - 1 { edge } else { roots.gap[k] };
        let gap = lgap.min(rgap);
        let gap_tol = if k == 0 || k == n - 1 { 0. } else { EPS * gap };
        let saved = std::mem::replace(&mut roots.gap[k], gap);
        let tolerance = 4. * math::ln(n as f64) * EPS;
        let mut twist = None;
        let (mut bisect, mut used_bisection, mut updated) = (false, false, false);
        let mut best = (f64::INFINITY, lambda);
        let mut iteration = 0;
        let mut estimate = loop {
            if bisect {
                self.refine(roots, k..k + 1, (0., 2. * EPS), twist)?;
                lambda = roots.shifted[k];
                twist = None;
                used_bisection = true;
            }
            let est = self.estimate(lambda, twist, gap_tol, z, work);
            twist = Some(est.twist);
            if est.residual < best.0 {
                best = (est.residual, lambda);
            }
            iteration += 1;
            if used_bisection
                || est.residual <= tolerance * gap
                || est.correction.abs() <= 2. * EPS * lambda.abs()
            {
                break est;
            }
            // accept a rayleigh correction only if it moves toward this root and stays bracketed
            let down = k < est.negative;
            let next = lambda + est.correction;
            if (est.correction < 0.) == down && next <= right && next >= left {
                updated = true;
                if down {
                    right = lambda;
                } else {
                    left = lambda;
                }
                roots.shifted[k] = 0.5 * (right + left);
                roots.error[k] = 0.5 * (right - left);
                lambda = next;
            } else {
                bisect = true;
            }
            if right - left < 2. * EPS * lambda.abs() {
                used_bisection = true;
            } else if iteration >= 10 {
                bisect = true;
            }
            ensure!(iteration <= 10, "covariance eigenvector did not converge");
        };
        if updated && used_bisection && best.0 <= estimate.residual {
            lambda = best.1;
            estimate = self.estimate(lambda, twist, gap_tol, z, work);
        }
        for v in z {
            *v *= estimate.inverse_norm;
        }
        roots.shifted[k] = lambda;
        roots.values[k] = lambda + self.factors.shift;
        if k > 0 {
            roots.gap[k - 1] = roots.gap[k - 1].max(roots.separation(k - 1));
        }
        if k < n - 1 {
            roots.gap[k] = saved.max(roots.separation(k));
        }
        Ok(())
    }
}
