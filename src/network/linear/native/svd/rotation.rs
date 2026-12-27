use super::{Dense, EPS};

#[derive(Clone, Copy)]
pub(super) struct Rotation {
    pub c: f64,
    pub s: f64,
}

pub(super) const IDENTITY: Rotation = Rotation { c: 1., s: 0. };

// dlartg gives r the sign of f, except when f is zero
pub(super) fn givens(f: f64, g: f64) -> (Rotation, f64) {
    if g == 0. {
        return (IDENTITY, f);
    }
    if f == 0. {
        return (
            Rotation {
                c: 0.,
                s: g.signum(),
            },
            g.abs(),
        );
    }
    let small = f64::MIN_POSITIVE.sqrt();
    let large = (0.5 / f64::MIN_POSITIVE).sqrt();
    let scale = if f.abs() > small && f.abs() < large && g.abs() > small && g.abs() < large {
        1.
    } else {
        f.abs()
            .max(g.abs())
            .clamp(f64::MIN_POSITIVE, 1. / f64::MIN_POSITIVE)
    };
    let (x, y) = (f / scale, g / scale);
    let r = x.mul_add(x, y * y).sqrt().copysign(f);
    (Rotation { c: x / r, s: y / r }, r * scale)
}

impl Rotation {
    pub(super) fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.c.mul_add(x, self.s * y),
            self.c.mul_add(y, -self.s * x),
        )
    }

    // dlasr and drot add the same two terms in opposite order
    pub(super) fn columns(self, v: &mut Dense, a: usize, b: usize, series: bool) {
        if self.c == 1. && self.s == 0. {
            return;
        }
        for i in 0..v.nrows() {
            let (x, y) = (v[(i, a)], v[(i, b)]);
            v[(i, a)] = if series {
                self.s.mul_add(y, self.c * x)
            } else {
                self.c.mul_add(x, self.s * y)
            };
            v[(i, b)] = self.c.mul_add(y, -self.s * x);
        }
    }
}

// dlas2 only needs the smaller singular value for the next shift
pub(super) fn smaller(f: f64, g: f64, h: f64) -> f64 {
    let (lo, hi) = (f.abs().min(h.abs()), f.abs().max(h.abs()));
    let g = g.abs();
    if lo == 0. {
        return 0.;
    }
    let s = 1. + lo / hi;
    let t = (hi - lo) / hi;
    if g < hi {
        let u = g / hi;
        lo * (2. / (u.mul_add(u, s * s).sqrt() + u.mul_add(u, t * t).sqrt()))
    } else {
        let u = hi / g;
        if u == 0. {
            return lo * hi / g;
        }
        let (a, b) = (s * u, t * u);
        let c = 1. / (a.mul_add(a, 1.).sqrt() + b.mul_add(b, 1.).sqrt());
        2. * (lo * c * u)
    }
}

// dlasv2 keeps the signs until the end of the qr sweep
pub(super) fn pair(f: f64, g: f64, h: f64) -> (f64, f64, Rotation) {
    let swap = h.abs() > f.abs();
    let (a, b) = if swap { (h, f) } else { (f, h) };
    let (fa, ga, ha) = (a.abs(), g.abs(), b.abs());
    let (big, small, l, r) = if ga == 0. {
        (fa, ha, IDENTITY, IDENTITY)
    } else if ga > fa && fa / ga < EPS {
        let small = if ha > 1. {
            fa / (ga / ha)
        } else {
            (fa / ga) * ha
        };
        (
            ga,
            small,
            Rotation { c: 1., s: b / g },
            Rotation { c: a / g, s: 1. },
        )
    } else {
        let delta = fa - ha;
        let diff = if delta == fa { 1. } else { delta / fa };
        let m = g / a;
        let t = 2. - diff;
        let mm = m * m;
        let s = t.mul_add(t, mm).sqrt();
        let dist = if diff == 0. {
            m.abs()
        } else {
            diff.mul_add(diff, mm).sqrt()
        };
        let scale = 0.5 * (s + dist);
        let u = if mm != 0. {
            (m / (s + t) + m / (dist + diff)) * (1. + scale)
        } else if diff == 0. {
            2_f64.copysign(a) * g.signum()
        } else {
            g / delta.copysign(a) + m / t
        };
        let norm = u.mul_add(u, 4.).sqrt();
        let r = Rotation {
            c: 2. / norm,
            s: u / norm,
        };
        let l = Rotation {
            c: r.s.mul_add(m, r.c) / scale,
            s: (b / a) * r.s / scale,
        };
        (fa * scale, ha / scale, l, r)
    };
    let (l, r) = if swap {
        (Rotation { c: r.s, s: r.c }, Rotation { c: l.s, s: l.c })
    } else {
        (l, r)
    };
    let sign = if ga > fa {
        r.s.signum() * l.c.signum() * g.signum()
    } else if swap {
        r.s.signum() * l.s.signum() * h.signum()
    } else {
        r.c.signum() * l.c.signum() * f.signum()
    };
    (
        big.copysign(sign),
        small.copysign(sign * f.signum() * h.signum()),
        r,
    )
}
