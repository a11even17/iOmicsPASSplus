// dlasq2 through dlasq6, restricted to positive qd arrays and ieee arithmetic
use anyhow::{Result, ensure};

const EPS: f64 = f64::EPSILON;
const TOL: f64 = 100. * EPS;
const TOL2: f64 = TOL * TOL;

#[derive(Clone, Copy, Default)]
struct Entry {
    q: [f64; 2],
    e: [f64; 2],
}

// the two copies alternate between sweeps so a failed shift can be retried
#[derive(Default)]
struct State {
    min: [f64; 3],
    last: [f64; 3],
    kind: i32,
    g: f64,
    tau: f64,
    sigma: f64,
    error: f64,
    max: f64,
}

pub(super) fn eigenvalues(q: &[f64], e: &[f64]) -> Result<Vec<f64>> {
    let n = q.len();
    let mut z = vec![Entry::default(); n];
    for (i, v) in z.iter_mut().enumerate() {
        v.q[0] = q[i];
        if i + 1 < n {
            v.e[0] = e[i];
        }
    }
    if n == 2 {
        (z[0].q[0], z[1].q[0]) = pair(q[0], e[0], q[1]);
    } else if n > 2 && e.iter().any(|&x| x != 0.) {
        solve(&mut z)?;
    }
    let mut values: Vec<_> = z.iter().map(|v| v.q[0]).collect();
    values.sort_unstable_by(|a, b| b.total_cmp(a));
    Ok(values)
}

fn pair(mut big: f64, off: f64, mut small: f64) -> (f64, f64) {
    if small > big {
        std::mem::swap(&mut big, &mut small);
    }
    let t = 0.5 * ((big - small) + off);
    if off > small * TOL2 && t != 0. {
        let s = small * (off / t);
        let den = if s <= t {
            t * (1. + (1. + s / t).sqrt())
        } else {
            t.sqrt().mul_add((t + s).sqrt(), t)
        };
        let top = big + (small * (off / den) + off);
        small *= big / top;
        big = top;
    }
    (big, small)
}

fn reverse(z: &mut [Entry]) {
    let n = z.len();
    for i in 0..n / 2 {
        let j = n - 1 - i;
        let tmp = z[i].q;
        z[i].q = z[j].q;
        z[j].q = tmp;
        let tmp = z[i].e;
        z[i].e = z[j - 1].e;
        z[j - 1].e = tmp;
    }
}

// avoid losing the ratio to underflow when the adjacent pivots are far apart
fn unshifted(d: f64, e: f64, q: f64) -> (f64, f64) {
    let sum = d + e;
    if sum == 0. {
        (q, 0.)
    } else if f64::MIN_POSITIVE * q < sum && f64::MIN_POSITIVE * sum < q {
        let r = q / sum;
        (d * r, e * r)
    } else {
        (q * (d / sum), q * (e / sum))
    }
}

fn initial(z: &mut [Entry], p: usize) {
    let n = z.len();
    let mut d = z[n - 1].q[p];
    for v in z[..n - 1].iter_mut().rev() {
        if v.e[p] <= TOL2 * d {
            v.e[p] = -0.;
            d = v.q[p];
        } else {
            d = v.q[p] * (d / (d + v.e[p]));
        }
    }
    d = z[0].q[p];
    for i in 0..n - 1 {
        let next = z[i + 1].q[p];
        let v = &mut z[i];
        if v.e[p] <= TOL2 * d {
            v.e[p] = -0.;
            v.q[1 - p] = d;
            v.e[1 - p] = 0.;
            d = next;
        } else {
            v.q[1 - p] = d + v.e[p];
            (d, v.e[1 - p]) = unshifted(d, v.e[p], next);
        }
    }
    z[n - 1].q[1 - p] = d;
}

fn solve(z: &mut [Entry]) -> Result<()> {
    let mut end = z.len();
    if 1.5 * z[0].q[0] < z[end - 1].q[0] {
        reverse(z);
    }
    initial(z, 0);
    initial(z, 1);
    let mut state = State::default();
    while end != 0 {
        state.sigma = if end == z.len() { 0. } else { -z[end - 1].e[0] };
        ensure!(state.sigma >= 0., "invalid shift in covariance eigenvalues");
        state.error = 0.;
        let mut start = end - 1;
        let mut qmin = z[start].q[0];
        let mut emax = 0_f64;
        state.max = qmin;
        while start > 0 && z[start - 1].e[0] > 0. {
            if qmin >= 4. * emax {
                qmin = qmin.min(z[start].q[0]);
                emax = emax.max(z[start - 1].e[0]);
            }
            start -= 1;
            state.max = state.max.max(z[start].q[0] + z[start].e[0]);
        }
        let mut flipped = false;
        if end - start > 2 {
            let mut d = z[start].q[0];
            let (mut best, mut k) = (d, start);
            for i in start + 1..end {
                d = z[i].q[0] * (d / (d + z[i - 1].e[0]));
                if d <= best {
                    best = d;
                    k = i;
                }
            }
            if 2 * (k - start) < end - 1 - k && best <= 0.5 * z[end - 1].q[0] {
                reverse(&mut z[start..end]);
                flipped = true;
            }
        }
        state.min[0] = -(-2. * qmin.sqrt()).mul_add(emax.sqrt(), qmin).max(0.);
        let mut p = 0;
        let mut remaining = 100 * (end - start);
        while end > start {
            ensure!(
                remaining > 0,
                "shifted covariance eigenvalues did not converge"
            );
            remaining -= 1;
            let before = end;
            if !flipped {
                end = start + state.deflate(&mut z[start..end], p);
                if end == start {
                    break;
                }
            }
            flipped = false;
            state.step(&mut z[start..end], p, before - end);
            p = 1 - p;
            if p == 0
                && end - start >= 4
                && (z[end - 1].e[1] <= TOL2 * state.max || z[end - 1].e[0] <= TOL2 * state.sigma)
            {
                // an inner split stores the accumulated shift in the unused off-diagonal
                state.max = z[start].q[0];
                let mut min = z[start].e;
                let range = start..end - 3;
                for i in range {
                    if z[i].e[1] <= TOL2 * z[i].q[0] || z[i].e[0] <= TOL2 * state.sigma {
                        z[i].e[0] = -state.sigma;
                        start = i + 1;
                        state.max = 0.;
                        min = z[start].e;
                    } else {
                        state.max = state.max.max(z[i + 1].q[0]);
                        min[0] = min[0].min(z[i].e[0]);
                        min[1] = min[1].min(z[i].e[1]);
                    }
                }
                z[end - 1].e = min;
            }
        }
    }
    Ok(())
}

impl State {
    fn deflate(&self, z: &mut [Entry], p: usize) -> usize {
        let mut n = z.len();
        while n != 0 {
            if n == 1
                || (n > 2
                    && (z[n - 2].e[p] <= TOL2 * (self.sigma + z[n - 1].q[p])
                        || z[n - 2].e[1 - p] <= TOL2 * z[n - 2].q[p]))
            {
                z[n - 1].q[0] = z[n - 1].q[p] + self.sigma;
                n -= 1;
            } else if n == 2
                || z[n - 3].e[p] <= TOL2 * self.sigma
                || z[n - 3].e[1 - p] <= TOL2 * z[n - 3].q[p]
            {
                let (a, b) = pair(z[n - 2].q[p], z[n - 2].e[p], z[n - 1].q[p]);
                z[n - 2].q[0] = a + self.sigma;
                z[n - 1].q[0] = b + self.sigma;
                n -= 2;
            } else {
                break;
            }
        }
        n
    }

    fn step(&mut self, z: &mut [Entry], p: usize, removed: usize) {
        let n = z.len();
        if (self.min[0] <= 0. || removed > 0) && 1.5 * z[0].q[p] < z[n - 1].q[p] {
            reverse(z);
            if n <= 5 {
                z[n - 1].e = z[0].e;
            }
            self.min[2] = self.min[2].min(z[n - 1].e[p]);
            for i in 0..2 {
                z[n - 1].e[i] = z[n - 1].e[i].min(z[0].e[i]).min(z[1].e[i]);
            }
            self.max = self.max.max(z[0].q[p]).max(z[1].q[p]);
            self.min[0] = -0.;
        }
        if let Some(shift) = self.shift(z, p, removed) {
            self.tau = shift;
        }
        loop {
            self.sweep(z, p, false);
            let [min, prev, _] = self.min;
            if min >= 0. && prev >= 0. {
                break;
            }
            if min < 0.
                && prev > 0.
                && z[n - 2].e[1 - p] < TOL * (self.sigma + self.last[1])
                && self.last[0].abs() < TOL * self.sigma
            {
                z[n - 1].q[1 - p] = 0.;
                self.min[0] = 0.;
                break;
            }
            if min < 0. && self.tau != 0. {
                if self.kind < -22 {
                    self.tau = 0.;
                } else if prev > 0. {
                    self.tau = (self.tau + min) * (1. - 2. * EPS);
                    self.kind -= 11;
                } else {
                    self.tau *= 0.25;
                    self.kind -= 12;
                }
            } else if min.is_nan() && self.tau != 0. {
                self.tau = 0.;
            } else {
                self.tau = 0.;
                self.sweep(z, p, true);
                break;
            }
        }
        // keep the part of each shift that gets rounded out of the running sum
        if self.tau < self.sigma {
            self.error += self.tau;
            let t = self.sigma + self.error;
            self.error -= t - self.sigma;
            self.sigma = t;
        } else {
            let t = self.sigma + self.tau;
            self.error += self.sigma - (t - self.tau);
            self.sigma = t;
        }
    }

    fn sweep(&mut self, z: &mut [Entry], p: usize, safe: bool) {
        let n = z.len();
        let threshold = EPS * (self.sigma + self.tau);
        if self.tau < threshold * 0.5 {
            self.tau = 0.;
        }
        let mut emin = z[1].q[p];
        let mut d = z[0].q[p] - self.tau;
        let mut min = d;
        for i in 0..n - 1 {
            let next = z[i + 1].q[p];
            let v = &mut z[i];
            let sum = d + v.e[p];
            v.q[1 - p] = sum;
            if i >= n - 3 {
                self.last[n - 1 - i] = d;
                self.min[n - 1 - i] = min;
            }
            if safe {
                (d, v.e[1 - p]) = unshifted(d, v.e[p], next);
                if sum == 0. {
                    min = d;
                    emin = 0.;
                }
            } else if i < n - 3 {
                let r = next / sum;
                v.e[1 - p] = v.e[p] * r;
                d = d.mul_add(r, -self.tau);
                if self.tau == 0. && d < threshold {
                    d = 0.;
                }
            } else {
                // the last two steps divide before multiplying and feed the next shift estimate
                v.e[1 - p] = next * (v.e[p] / sum);
                d = next.mul_add(d / sum, -self.tau);
            }
            if i < n - 3 {
                emin = emin.min(v.e[1 - p]);
            }
            min = min.min(d);
        }
        self.last[0] = d;
        self.min[0] = min;
        z[n - 1].q[1 - p] = d;
        z[n - 1].e[1 - p] = emin;
    }

    // dlasq4 chooses a shift from the trailing pivots and how many roots just converged
    fn shift(&mut self, z: &[Entry], p: usize, removed: usize) -> Option<f64> {
        const THIRD: f64 = 0.333;
        let [min, m1, m2] = self.min;
        let [d, d1, d2] = self.last;
        let n = z.len();
        let a = z[n - 1];
        let b = z[n - 2];
        let c = z[n - 3];
        if min <= 0. {
            self.kind = -1;
            return Some(-min);
        }
        let ratio = |v: Entry, k: usize| (v.e[k] <= v.q[k]).then(|| v.e[k] / v.q[k]);
        let gap = |i: usize| z[i + 1].q[p].sqrt() * z[i].e[p].sqrt();
        let shift = match removed {
            0 if min == d && m1 == d1 => {
                let (b1, b2) = (gap(n - 2), gap(n - 3));
                let a2 = b.q[p] + b.e[p];
                let gap2 = m2 - a2 - m2 * 0.25;
                let gap1 = if gap2 > b2 {
                    (-b2 / gap2).mul_add(b2, a2 - d)
                } else {
                    a2 - d - (b1 + b2)
                };
                if gap1 > b1 {
                    self.kind = -2;
                    (-b1 / gap1).mul_add(b1, d).max(0.5 * min)
                } else {
                    self.kind = -3;
                    let mut s = (d - b1).max(0.);
                    if a2 > b1 + b2 {
                        s = s.min(a2 - (b1 + b2));
                    }
                    s.max(THIRD * min)
                }
            }
            0 if min == d || min == d1 || min == d2 => {
                self.kind = -4;
                let (mut sum, count) = if min == d {
                    (0., n - 1)
                } else if min == d1 {
                    if b.e[1 - p] > a.q[1 - p] {
                        return None;
                    }
                    (b.e[1 - p] / a.q[1 - p], n - 2)
                } else {
                    self.kind = -5;
                    if c.e[1 - p] > b.q[1 - p] || b.e[1 - p] > a.q[1 - p] {
                        return None;
                    }
                    (
                        (c.e[1 - p] / b.q[1 - p]) * (1. + b.e[1 - p] / a.q[1 - p]),
                        n - 3,
                    )
                };
                if count > 0 {
                    let mut product = if self.kind == -5 {
                        z[count - 1].e[p] / z[count - 1].q[p]
                    } else {
                        ratio(z[count - 1], p)?
                    };
                    sum += product;
                    for &v in z[..count - 1].iter().rev() {
                        if product == 0. {
                            break;
                        }
                        let old = product;
                        product *= ratio(v, p)?;
                        sum += product;
                        if 100. * product.max(old) < sum || sum > 0.563 {
                            break;
                        }
                    }
                    sum *= 1.05;
                }
                if sum < 0.563 {
                    min * (1. - sum.sqrt()) / (1. + sum)
                } else {
                    0.25 * min
                }
            }
            0 => {
                self.g = match self.kind {
                    -6 => THIRD.mul_add(1. - self.g, self.g),
                    -18 => 0.25 * THIRD,
                    _ => 0.25,
                };
                self.kind = -6;
                self.g * min
            }
            1 | 2
                if (removed == 1 && m1 == d1 && m2 == d2)
                    || (removed == 2 && m2 == d2 && 2. * b.e[p] < b.q[p]) =>
            {
                self.kind = if removed == 1 { -7 } else { -10 };
                let mut product = ratio(b, p)?;
                let mut sum = product;
                if product != 0. {
                    for &v in z[..n - 2].iter().rev() {
                        let old = product;
                        product *= ratio(v, p)?;
                        sum += product;
                        if 100.
                            * (if removed == 1 {
                                old.max(product)
                            } else {
                                product
                            })
                            < sum
                        {
                            break;
                        }
                    }
                }
                let r = (1.05 * sum).sqrt();
                let a2 = self.min[removed] / r.mul_add(r, 1.);
                let delta = if removed == 1 {
                    0.5 * m2 - a2
                } else {
                    (-c.q[p].sqrt()).mul_add(c.e[p].sqrt(), b.q[p] + c.e[p]) - a2
                };
                let s = if delta > r * a2 {
                    a2 * (-1.01 * a2 * (r / delta)).mul_add(r, 1.)
                } else {
                    if removed == 1 {
                        self.kind = -8;
                    }
                    a2 * (-1.01_f64).mul_add(r, 1.)
                };
                s.max(THIRD * self.min[removed])
            }
            1 => {
                self.kind = -9;
                if m1 == d1 { 0.5 * m1 } else { 0.25 * m1 }
            }
            2 => {
                self.kind = -11;
                0.25 * m2
            }
            _ => {
                self.kind = -12;
                0.
            }
        };
        Some(shift)
    }
}
