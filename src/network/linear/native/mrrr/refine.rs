use super::{EPS, Result, Roots, Transform, ensure};
use crate::math::{self, Fma};
use std::ops::Range;

struct Interval {
    left: f64,
    right: f64,
}

impl Interval {
    fn new(x: f64, err: f64) -> Self {
        Self {
            left: x - err,
            right: x + err,
        }
    }

    fn magnitude(&self) -> f64 {
        self.left.abs().max(self.right.abs())
    }

    fn bracket(&mut self, index: usize, err: f64, count: &impl Fn(f64) -> usize) -> Result<()> {
        let mut step = err;
        while count(self.left) > index {
            ensure!(
                step > 0. && step.is_finite(),
                "failed to find the lower eigenvalue bound"
            );
            self.left -= step;
            step *= 2.;
        }
        step = err;
        while count(self.right) <= index {
            ensure!(
                step > 0. && step.is_finite(),
                "failed to find the upper eigenvalue bound"
            );
            self.right += step;
            step *= 2.;
        }
        Ok(())
    }

    fn bisect(
        mut self,
        index: usize,
        steps: usize,
        count: impl Fn(f64) -> usize,
        converged: impl Fn(f64, f64) -> bool,
    ) -> (f64, f64) {
        for i in 0..=steps {
            let mid = 0.5 * (self.left + self.right);
            let radius = self.right - mid;
            if converged(radius, self.magnitude()) || i == steps {
                return (mid, radius);
            }
            if count(mid) <= index {
                self.left = mid;
            } else {
                self.right = mid;
            }
        }
        unreachable!()
    }
}

fn iterations(diameter: f64, pivot: f64) -> usize {
    ((math::ln(diameter + pivot) - math::ln(pivot)) / std::f64::consts::LN_2) as usize + 2
}

impl Transform<'_> {
    // dlaneg counts negative pivots from both ends up to the twist index
    fn count(&self, x: f64, twist: usize) -> usize {
        let d = &self.factors.d;
        let mut count = 0;
        let mut t = -x;
        for (&diag, &off) in d[..twist].iter().zip(&self.lld) {
            let p = diag + t;
            count += usize::from(p < 0.);
            let ratio = t / p;
            let r = if ratio.is_nan() { 1. } else { ratio };
            t = r.fma(off, -x);
        }
        let mut p = d[d.len() - 1] - x;
        for i in (twist..self.lld.len()).rev() {
            let v = self.lld[i] + p;
            count += usize::from(v < 0.);
            let ratio = p / v;
            let r = if ratio.is_nan() { 1. } else { ratio };
            p = r.fma(d[i], -x);
        }
        count + usize::from((t + x) + p < 0.)
    }

    // dlarrb only updates intervals that weren't already converged at the initial check
    pub(super) fn refine(
        &self,
        roots: &mut Roots,
        range: Range<usize>,
        tolerances: (f64, f64),
        twist: Option<usize>,
    ) -> Result<()> {
        let count = |x| self.count(x, twist.unwrap_or(self.factors.d.len() - 1));
        let steps = iterations(self.diameter, self.pivot);
        let tolerance = |gap: f64, size: f64| {
            (tolerances.0 * gap)
                .max(tolerances.1 * size)
                .max(2. * self.pivot)
        };
        for i in range.clone() {
            let mut bounds = Interval::new(roots.shifted[i], roots.error[i]);
            bounds.bracket(i, roots.error[i], &count)?;
            let gap = |first| roots.gap[i].min(roots.gap[i.saturating_sub(1).max(first)]);
            if (bounds.right - bounds.left).abs() * 0.5
                <= tolerance(gap(range.start), bounds.magnitude())
            {
                continue;
            }
            let gap = gap(0);
            (roots.shifted[i], roots.error[i]) =
                bounds.bisect(i, steps, count, |w, x| w <= tolerance(gap, x));
        }
        for i in range.start + 1..range.end {
            roots.gap[i - 1] =
                (roots.shifted[i] - roots.error[i] - roots.shifted[i - 1] - roots.error[i - 1])
                    .max(0.);
        }
        Ok(())
    }
}

impl Roots {
    // dlarrj does the final bisection on the original tridiagonal when dlarrr allows it
    pub(super) fn polish(&mut self, d: &[f64], e: &[f64], pivot: f64, norm: f64) -> Result<()> {
        let steps = iterations(norm, pivot);
        let count = |x| {
            let mut p = d[0] - x;
            let mut below = usize::from(p < 0.);
            for i in 1..d.len() {
                p = d[i] - x - (e[i - 1] * e[i - 1]) / p;
                below += usize::from(p < 0.);
            }
            below
        };
        let done = |w: f64, x: f64| w < 4. * EPS * x;
        for (i, x) in self.values.iter_mut().enumerate() {
            let mut bounds = Interval::new(*x, self.error[i]);
            if done(bounds.right - *x, bounds.magnitude()) {
                continue;
            }
            bounds.bracket(i, self.error[i], &count)?;
            *x = bounds.bisect(i, steps, count, done).0;
        }
        Ok(())
    }
}
