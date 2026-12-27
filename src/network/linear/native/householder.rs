// the reference blas scales the two tails separately before summing squares
const fn power(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn norm(x: &[f64]) -> f64 {
    const UP: f64 = power(537);
    const DOWN: f64 = power(-538);
    let (mut small, mut mid, mut large) = (0., 0., 0.);
    for value in x {
        let a = value.abs();
        if a > power(486) {
            let y = a * DOWN;
            large = y.mul_add(y, large);
        } else if a < power(-511) {
            if large == 0. {
                let y = a * UP;
                small = y.mul_add(y, small);
            }
        } else {
            mid = a.mul_add(a, mid);
        }
    }
    if large > 0. {
        return (mid * DOWN).mul_add(DOWN, large).sqrt() / DOWN;
    }
    if small == 0. {
        return mid.sqrt();
    }
    if mid == 0. {
        return small.sqrt() / UP;
    }
    let (s, m) = (small.sqrt() / UP, mid.sqrt());
    let big = s.max(m);
    let r = s.min(m) / big;
    (big * big * r.mul_add(r, 1.)).sqrt()
}

// dlapy2 rounds the division before squaring, unlike hypot
pub(super) fn length(x: f64, y: f64) -> f64 {
    let (x, y) = (x.abs(), y.abs());
    let (big, small) = (x.max(y), x.min(y));
    if small == 0. || big.is_infinite() {
        return big;
    }
    let r = small / big;
    big * r.mul_add(r, 1.).sqrt()
}

// dlarfg stores the new diagonal in the first slot, the leading one in the reflector is implicit
pub(super) fn reflector(x: &mut [f64]) -> f64 {
    let Some((alpha, tail)) = x.split_first_mut() else {
        return 0.;
    };
    let size = norm(tail);
    if size == 0. {
        return 0.;
    }
    const SAFE: f64 = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);
    let mut beta = -length(*alpha, size).copysign(*alpha);
    let mut scaled = 0;
    while beta.abs() < SAFE && scaled < 20 {
        for v in tail.iter_mut() {
            *v *= 1. / SAFE;
        }
        beta *= 1. / SAFE;
        *alpha *= 1. / SAFE;
        scaled += 1;
    }
    if scaled != 0 {
        beta = -length(*alpha, norm(tail)).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let scale = 1. / (*alpha - beta);
    for v in tail {
        *v *= scale;
    }
    for _ in 0..scaled {
        beta *= SAFE;
    }
    *alpha = beta;
    tau
}
