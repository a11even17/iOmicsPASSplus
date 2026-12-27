use super::{EPS, Factors, Result, Roots, Transform, ensure};
use std::ops::Range;

struct Candidate {
    factors: Factors,
    growth: f64,
    valid: bool,
}

impl Transform<'_> {
    fn candidate(&self, shift: f64) -> Candidate {
        let mut s = -shift;
        let mut d = Vec::with_capacity(self.factors.d.len());
        let mut l = Vec::with_capacity(self.ld.len());
        let mut growth = 0_f64;
        let mut valid = true;
        for (i, &diag) in self.factors.d.iter().enumerate() {
            let mut x = diag + s;
            if x.abs() < self.pivot {
                x = -self.pivot;
                valid = false;
            }
            valid &= x.is_finite();
            d.push(x);
            growth = growth.max(x.abs());
            if i < self.ld.len() {
                let v = self.ld[i] / x;
                l.push(v);
                s = (s * v).mul_add(self.factors.l[i], -shift);
            }
        }
        Candidate {
            factors: Factors { d, l, shift },
            growth,
            valid,
        }
    }

    // dlarrf tries both sides of a cluster before widening the interval
    fn choose(&self, roots: &Roots, range: Range<usize>, separation: f64) -> Result<Factors> {
        let (first, last) = (range.start, range.end - 1);
        let a = roots.shifted[first];
        let b = roots.shifted[last];
        let width = (b - a).abs() + roots.error[last] + roots.error[first];
        let average = width / (last - first) as f64;
        let mut left = a.min(b) - roots.error[first];
        let mut right = a.max(b) + roots.error[last];
        left -= left.abs() * 4. * EPS;
        right += right.abs() * 4. * EPS;
        let limit = 0.25 * separation + 2. * self.pivot;
        let growth = 8. * self.diameter;
        let scale = self.ld.len() as f64 * separation;
        let mut best = (1. / f64::MIN_POSITIVE, left);
        for _ in 0..2 {
            let l = self.candidate(left);
            if l.valid && l.growth <= growth {
                return Ok(l.factors);
            }
            let r = self.candidate(right);
            if r.valid && r.growth <= growth {
                return Ok(r.factors);
            }
            for v in [&l, &r] {
                if v.valid && v.growth <= best.0 {
                    best = (v.growth, v.factors.shift);
                }
            }
            if l.valid
                && r.valid
                && width < separation / 128.
                && l.growth.min(r.growth) < scale / (self.diameter * EPS.sqrt())
            {
                let (x, y) = if r.growth <= l.growth { (r, l) } else { (l, r) };
                let d = &x.factors.d;
                let l = &y.factors.l;
                let mut max = d[d.len() - 1].abs();
                let (mut norm, mut product) = (1., 1.);
                for i in (0..l.len()).rev() {
                    product *= if product <= EPS {
                        (d[i + 1] * l[i + 1]) / (d[i] * l[i])
                    } else {
                        l[i].abs()
                    };
                    norm = product.mul_add(product, norm);
                    max = max.max((d[i] * product).abs());
                }
                if max / (self.diameter * norm.sqrt()) <= 8. {
                    return Ok(x.factors);
                }
            }
            left -= limit.min(0.5 * average.max(roots.gap[first]));
            right += limit.min(0.5 * average.max(roots.gap[last - 1]));
        }
        ensure!(
            best.0 < scale / (self.diameter * EPS),
            "failed to separate clustered covariance eigenvalues"
        );
        Ok(self.candidate(best.1).factors)
    }

    pub(super) fn cluster(
        &self,
        roots: &mut Roots,
        range: Range<usize>,
        lower: f64,
    ) -> Result<Factors> {
        let (first, last) = (range.start, range.end - 1);
        let left_gap = if first == 0 {
            (roots.values[0] - roots.error[0] - lower).max(0.)
        } else {
            roots.gap[first - 1]
        };
        let gap = left_gap.min(roots.gap[last]);
        for k in [first, last] {
            self.refine(roots, k..k + 1, (2. * EPS, 2. * EPS), None)?;
        }
        let mut child = self.choose(roots, range.clone(), gap)?;
        for i in range {
            let mut extra = 3. * EPS * roots.shifted[i].abs();
            roots.shifted[i] -= child.shift;
            extra += 4. * EPS * roots.shifted[i].abs();
            roots.error[i] += extra;
        }
        child.shift += self.factors.shift;
        Ok(child)
    }
}
