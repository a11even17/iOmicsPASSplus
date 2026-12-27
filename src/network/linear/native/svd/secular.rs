use super::{EPS, Result};
use anyhow::bail;

// dlasd4 needs both distances to each pole, recomputing them from the rounded root loses precision
pub(super) struct Equation<'a> {
    pub d: &'a [f64],
    pub z: &'a [f64],
    pub rho: f64,
    pub minus: &'a mut [f64],
    pub plus: &'a mut [f64],
}

fn square(x: f64) -> f64 {
    x * x
}

fn offset(x: f64, step: f64) -> f64 {
    step / (x + x.mul_add(x, step).abs().sqrt())
}

fn smaller(a: f64, b: f64, c: f64) -> f64 {
    let disc = a.mul_add(a, -4. * b * c).abs().sqrt();
    if c == 0. {
        b / a
    } else if a <= 0. {
        (a - disc) / (2. * c)
    } else {
        2. * b / (a + disc)
    }
}

fn larger(a: f64, b: f64, c: f64) -> f64 {
    let disc = a.mul_add(a, -4. * b * c).abs().sqrt();
    if a >= 0. {
        (a + disc) / (2. * c)
    } else {
        2. * b / (a - disc)
    }
}

impl Equation<'_> {
    pub(super) fn root(&mut self, i: usize) -> Result<f64> {
        if self.d.len() == 2 {
            return Ok(self.pair(i));
        }
        if i == self.d.len() - 1 {
            self.last()
        } else {
            self.inner(i)
        }
    }

    fn distance(&self, i: usize) -> f64 {
        self.plus[i] * self.minus[i]
    }

    fn initialize(&mut self, origin: f64, tau: f64) {
        for j in 0..self.d.len() {
            self.plus[j] = self.d[j] + origin + tau;
            self.minus[j] = (self.d[j] - origin) - tau;
        }
    }

    fn advance(&mut self, eta: f64) {
        for (a, b) in self.plus.iter_mut().zip(self.minus.iter_mut()) {
            *a += eta;
            *b -= eta;
        }
    }

    fn sum(&self, range: impl Iterator<Item = usize>) -> f64 {
        range.map(|j| square(self.z[j]) / self.distance(j)).sum()
    }

    fn terms(&self, range: impl Iterator<Item = usize>, error: &mut f64) -> (f64, f64) {
        let (mut value, mut slope) = (0., 0.);
        for j in range {
            let x = self.z[j] / self.distance(j);
            value = self.z[j].mul_add(x, value);
            slope = x.mul_add(x, slope);
            *error += value;
        }
        (value, slope)
    }

    // dlasd5 solves the last two poles directly
    fn pair(&mut self, i: usize) -> f64 {
        let (a, b) = (self.d[0], self.d[1]);
        let (x, y) = (self.z[0], self.z[1]);
        let diff = b - a;
        let span = diff * (b + a);
        let rho = self.rho;
        let total = rho * (x * x + y * y);
        let w = 1. + 4. * rho * (y * y / 3_f64.mul_add(b, a) - x * x / 3_f64.mul_add(a, b)) / diff;
        let (sigma, tau) = if i == 0 && w > 0. {
            let p = span + total;
            let q = rho * x * x * span;
            let tau = offset(a, 2. * q / (p + p.mul_add(p, -4. * q).abs().sqrt()));
            self.minus.copy_from_slice(&[-tau, diff - tau]);
            self.plus[0] = 2. * a + tau;
            self.plus[1] = a + tau + b;
            (a, tau)
        } else {
            let p = total - span;
            let q = rho * y * y * span;
            let disc = p.mul_add(p, 4. * q).sqrt();
            let step = if i == 0 {
                if p > 0. {
                    -2. * q / (p + disc)
                } else {
                    0.5 * (p - disc)
                }
            } else if p > 0. {
                0.5 * (p + disc)
            } else {
                2. * q / (-p + disc)
            };
            let tau = offset(b, step);
            self.minus.copy_from_slice(&[-(diff + tau), -tau]);
            self.plus[0] = a + tau + b;
            self.plus[1] = 2. * b + tau;
            (b, tau)
        };
        sigma + tau
    }

    fn last(&mut self) -> Result<f64> {
        let i = self.d.len() - 1;
        let (a, b) = (self.d[i - 1], self.d[i]);
        let (x, y) = (self.z[i - 1], self.z[i]);
        let rho = self.rho;
        let inv = 1. / rho;
        self.initialize(b, (rho / 2.) / (b + (b * b + rho / 2.).sqrt()));
        let c = inv + self.sum(0..i - 1);
        let w = c + x * x / self.distance(i - 1) + y * y / self.distance(i);
        let top = (b * b + rho).sqrt();
        let tau = if w <= 0. && c <= x * x / ((a + top) * (b - a + rho / (b + top))) + y * y / rho {
            rho
        } else {
            let span = (b - a) * (b + a);
            let p = (-c).mul_add(span, x * x) + y * y;
            let q = y * y * span;
            let disc = p.mul_add(p, 4. * q * c).sqrt();
            let step = if p < 0. {
                2. * q / (disc - p)
            } else {
                (p + disc) / (2. * c)
            };
            step / (b + (b * b + step).sqrt())
        };
        let mut sigma = b + tau;
        self.initialize(b, tau);
        for iteration in 1..400 {
            let mut error = 0.;
            let (psi, dpsi) = self.terms(0..i, &mut error);
            let t = y / self.distance(i);
            let dphi = t * t;
            error = (-y).mul_add(t, 8. * (-y).mul_add(t, -psi) + error.abs()) + inv;
            let w = y.mul_add(t, inv) + psi;
            if w.abs() <= EPS * error {
                return Ok(sigma);
            }
            let (l, r) = (self.distance(i - 1), self.distance(i));
            let mut c = (-r).mul_add(dphi, (-l).mul_add(dpsi, w));
            let p = if iteration == 1 {
                (-r * l).mul_add(dpsi + dphi, (l + r) * w)
            } else {
                (l + r).mul_add(w, -r * l * (dpsi + dphi))
            };
            let q = r * l * w;
            if iteration == 1 {
                c = c.abs();
            }
            let mut eta = if iteration == 1 && c == 0. {
                rho - sigma * sigma
            } else {
                larger(p, q, c)
            };
            if w * eta > 0. {
                eta = -w / (dpsi + dphi);
            }
            if iteration == 1 {
                if eta - r > rho {
                    eta = rho + r;
                }
            } else if eta - r <= 0. {
                eta *= 0.5;
            }
            eta = if iteration == 1 {
                eta / (sigma + (eta + sigma * sigma).sqrt())
            } else {
                offset(sigma, eta)
            };
            sigma += eta;
            self.advance(eta);
        }
        bail!("the largest singular value did not converge")
    }
}

struct Evaluation {
    value: f64,
    slope: f64,
    left: f64,
    right: f64,
    other: f64,
    error: f64,
    three: bool,
}

impl Equation<'_> {
    fn evaluate(&self, origin: usize, from_left: bool) -> Evaluation {
        let mut error = 0.;
        let (psi, left) = self.terms(0..origin, &mut error);
        error = error.abs();
        let (phi, right) = self.terms((origin + 1..self.d.len()).rev(), &mut error);
        let inv = 1. / self.rho;
        let rest = inv + phi + psi;
        let three = if from_left { rest < 0. } else { rest > 0. };
        let t = self.z[origin] / self.distance(origin);
        let term = self.z[origin] * t;
        let value = rest + term;
        let slope = t.mul_add(t, left + right);
        let error = 3_f64.mul_add(term.abs(), 8. * (phi - psi) + error + 2. * inv);
        Evaluation {
            value,
            slope,
            left,
            right,
            other: inv + psi + phi,
            error,
            three,
        }
    }

    fn two_poles(
        &self,
        i: usize,
        origin: usize,
        span: f64,
        switched: bool,
        eval: &Evaluation,
    ) -> f64 {
        let (l, r) = (self.distance(i), self.distance(i + 1));
        let w = eval.value;
        let slope = eval.slope;
        let mut left = eval.left;
        let mut right = eval.right;
        let c = if switched {
            let t = self.z[origin] / self.distance(origin);
            if i == origin {
                left += t * t;
            } else {
                right += t * t;
            }
            (-r).mul_add(right, (-l).mul_add(left, w))
        } else if origin == i {
            span.mul_add(square(self.z[i] / l), (-r).mul_add(slope, w))
        } else {
            (-span).mul_add(square(self.z[i + 1] / r), (-l).mul_add(slope, w))
        };
        let mut a = (l + r).mul_add(w, -l * r * slope);
        let b = l * r * w;
        if c == 0. && a == 0. {
            a = if switched {
                (l * l).mul_add(left, r * r * right)
            } else {
                let other = if origin == i { r } else { l };
                self.z[origin].mul_add(self.z[origin], other * other * (left + right))
            };
        }
        smaller(a, b, c)
    }

    fn three_poles(
        &self,
        origin: usize,
        from_left: bool,
        iteration: usize,
        switched: bool,
        eval: &Evaluation,
    ) -> Option<f64> {
        let (lo, hi) = (origin - 1, origin + 1);
        let (l, r) = (self.distance(lo), self.distance(hi));
        let (a, b) = (eval.left, eval.right);
        let (c, z1, z3) = if switched {
            (
                (-r).mul_add(b, (-l).mul_add(a, eval.other)),
                l * l * a,
                r * r * b,
            )
        } else if from_left {
            let t = square(self.z[lo] / l);
            let span = (self.d[lo] - self.d[hi]) * (self.d[lo] + self.d[hi]);
            let c = (-span).mul_add(t, (-r).mul_add(a + b, eval.other));
            (c, square(self.z[lo]), r * r * ((a - t).max(0.) + b))
        } else {
            let t = square(self.z[hi] / r);
            let span = (self.d[hi] - self.d[lo]) * (self.d[hi] + self.d[lo]);
            let c = (-span).mul_add(t, (-l).mul_add(a + b, eval.other));
            (c, l * l * (a + (b - t).max(0.)), square(self.z[hi]))
        };
        let poles = [l, self.distance(origin), r];
        let weights = [z1, square(self.z[origin]), z3];
        cubic(iteration, from_left, c, poles, weights, eval.value)
    }

    fn inner(&mut self, i: usize) -> Result<f64> {
        let (a, b) = (self.d[i], self.d[i + 1]);
        let (x, y) = (self.z[i], self.z[i + 1]);
        let span = (b - a) * (b + a);
        let mid = ((a * a + b * b) * 0.5).sqrt();
        let initial = 0.5 * span / (a + mid);
        self.initialize(a, initial);
        let c = 1. / self.rho + self.sum(0..i) + self.sum((i + 2..self.d.len()).rev());
        let w = c + x * x / self.distance(i) + y * y / self.distance(i + 1);
        let from_left = w > 0.;
        let origin = if from_left { i } else { i + 1 };
        let geometric = from_left && a <= EPS.sqrt() * b && x.abs() <= EPS.sqrt() && a > 0.;
        let (mut lower, mut upper, mut tau) = if from_left {
            let p = c * span + x * x + y * y;
            let q = x * x * span;
            let disc = p.mul_add(p, -4. * q * c).abs().sqrt();
            let step = if p > 0. {
                2. * q / (p + disc)
            } else {
                (p - disc) / (2. * c)
            };
            let tau = if geometric {
                (10. * a).min(initial)
            } else {
                step / (a + (a * a + step).sqrt())
            };
            (0., initial, tau)
        } else {
            let p = c * span - x * x - y * y;
            let q = y * y * span;
            let disc = p.mul_add(p, 4. * q * c).abs().sqrt();
            let step = if p < 0. {
                2. * q / (p - disc)
            } else {
                -(p + disc) / (2. * c)
            };
            (
                -0.5 * span / (b + mid),
                0.,
                step / (b + (b * b + step).abs().sqrt()),
            )
        };
        let mut sigma = self.d[origin] + tau;
        self.initialize(self.d[origin], tau);
        let mut eval = self.evaluate(origin, from_left);
        let mut three = eval.three && origin != 0 && origin + 1 < self.d.len();
        let mut switched = false;
        for iteration in 2..=400 {
            let w = eval.value;
            if w.abs() <= EPS * eval.error {
                return Ok(sigma);
            }
            if w <= 0. {
                lower = lower.max(tau);
            } else {
                upper = upper.min(tau);
            }
            let candidate = if three {
                self.three_poles(origin, from_left, iteration, switched, &eval)
            } else {
                None
            };
            let mut eta = candidate.unwrap_or_else(|| {
                three = false;
                self.two_poles(i, origin, span, switched, &eval)
            });
            if w * eta >= 0. {
                eta = -w / eval.slope;
            }
            eta = offset(sigma, eta);
            if tau + eta > upper || tau + eta < lower {
                let bound = if w < 0. { upper } else { lower };
                eta = if geometric && ((w < 0. && tau > 0.) || (w >= 0. && lower > 0.)) {
                    (bound * tau).sqrt() - tau
                } else {
                    (bound - tau) * 0.5
                };
            }
            tau += eta;
            sigma += eta;
            self.advance(eta);
            eval = self.evaluate(origin, from_left);
            if iteration == 2 {
                let direction = if from_left { -eval.value } else { eval.value };
                switched = direction > w.abs() / 10.;
            } else if eval.value * w > 0. && eval.value.abs() > w.abs() / 10. {
                switched = !switched;
            }
        }
        bail!("singular value did not converge between neighboring poles")
    }
}

// dlaed6 uses a third pole when the two nearest poles alone give an unreliable step
fn cubic(
    iteration: usize,
    from_left: bool,
    rho: f64,
    mut d: [f64; 3],
    mut z: [f64; 3],
    initial: f64,
) -> Option<f64> {
    let (l, r, other) = if from_left { (1, 2, 0) } else { (0, 1, 2) };
    let mut low = if initial < 0. { 0. } else { d[l] };
    let mut high = if initial < 0. { d[r] } else { 0. };
    let scaled = |a: f64, b: f64, c: f64| {
        let s = a.abs().max(b.abs()).max(c.abs());
        smaller(a / s, b / s, c / s)
    };
    let mut tau = 0.;
    if iteration == 2 {
        let half = if from_left {
            (d[2] - d[1]) * 0.5
        } else {
            (d[0] - d[1]) * 0.5
        };
        let c = rho + z[other] / ((d[other] - d[1]) - half);
        let a = c.mul_add(d[l] + d[r], z[l]) + z[r];
        let b = z[r].mul_add(d[l], (c * d[l]).mul_add(d[r], z[l] * d[r]));
        tau = scaled(a, b, c);
        if tau < low || tau > high {
            tau = (low + high) * 0.5;
        }
        if d.contains(&tau) {
            tau = 0.;
        } else {
            let mut f = initial;
            for i in 0..3 {
                f += tau * z[i] / (d[i] * (d[i] - tau));
            }
            if f <= 0. {
                low = tau;
            } else {
                high = tau;
            }
            if initial.abs() <= f.abs() {
                tau = 0.;
            }
        }
    }
    let small = f64::from_bits((1023 - 340) << 52);
    let distance = (d[l] - tau).abs().min((d[r] - tau).abs());
    let scale = if distance <= small * small {
        small * small
    } else if distance <= small {
        small
    } else {
        1.
    };
    if scale != 1. {
        for i in 0..3 {
            d[i] /= scale;
            z[i] /= scale;
        }
        low /= scale;
        high /= scale;
        tau /= scale;
    }

    for iter in 1..=40 {
        let (mut sum, mut slope, mut second, mut error) = (0., 0., 0., 0.);
        for i in 0..3 {
            if d[i] == tau {
                return Some(tau * scale);
            }
            let t = 1. / (d[i] - tau);
            let x = z[i] * t;
            let y = x * t;
            sum += x / d[i];
            error += (x / d[i]).abs();
            slope += y;
            second = y.mul_add(t, second);
        }
        let f = tau.mul_add(sum, initial);
        let error = tau
            .abs()
            .mul_add(slope, 8. * tau.abs().mul_add(error, initial.abs()));
        if (iter == 1 && f == 0.)
            || (iter > 1 && (f.abs() <= 4. * EPS * error || high - low <= 4. * EPS * tau.abs()))
        {
            return Some(tau * scale);
        }
        if f <= 0. {
            low = tau;
        } else {
            high = tau;
        }
        let (x, y) = (d[l] - tau, d[r] - tau);
        let a = (x + y).mul_add(f, -x * y * slope);
        let b = x * y * f;
        let c = (x * y).mul_add(second, (-(x + y)).mul_add(slope, f));
        let mut eta = scaled(a, b, c);
        if f * eta >= 0. {
            eta = -f / slope;
        }
        tau += eta;
        if tau < low || tau > high {
            tau = (low + high) * 0.5;
        }
    }
    None
}
