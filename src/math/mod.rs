// the exp table rounds down, so its middle entry is one step below sqrt(2)
#[allow(clippy::approx_constant)]
mod tables;

use std::f64::consts::{LN_2, LOG2_E};

pub(crate) trait Fma {
    fn fma(self, factor: f64, addend: f64) -> f64;
}

impl Fma for f64 {
    // on msvc without hardware fma the runtime can round the product before the sum
    #[inline]
    fn fma(self, factor: f64, addend: f64) -> f64 {
        #[cfg(target_env = "msvc")]
        {
            libm::fma(self, factor, addend)
        }
        #[cfg(not(target_env = "msvc"))]
        {
            self.mul_add(factor, addend)
        }
    }
}

// the nonzero finite powers of ten run from 1e-323 to 1e308
pub(crate) fn pow10(power: i32) -> f64 {
    tables::POW10[(power + 323) as usize]
}

const FRACTION: u64 = (1 << 52) - 1;
const ONE: u64 = 1023 << 52;
const HEAD: u64 = !((1 << 27) - 1);

// a single ulp in a link function can change every iteration after it, use the same reduction on all cpus
pub(crate) fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x >= 709.7827128933841 {
        return f64::INFINITY;
    }
    if x <= -745.25 {
        return 0.;
    }

    // split x into steps of ln(2) / 128, keeping the rounding error in the remainder
    let step = 128. * LOG2_E;
    let scaled = x * step;
    let bin = scaled.floor();
    let tail = x.fma(2.6054750388391722e-15, x.fma(step, -scaled));
    let fraction = scaled - bin;
    let (base, offset) = tables::EXP[(bin as i64 & 127) as usize];
    let r = fraction + (offset + tail);
    let a = r.fma(fraction + 990.1681116930791, 344055.6218268417);
    let b = r.fma(fraction - 68.92659198669341, 404678.88273443305);
    let adjustment = r * 3.889343406648989e-14 * a * b;
    let exponent = bin as i64 >> 7;
    if exponent >= -1022 {
        let value = adjustment.fma(base, base);
        return f64::from_bits(value.to_bits().wrapping_add_signed(exponent << 52));
    }
    // round once at the precision of the subnormal result
    let small = f64::from_bits(base.to_bits().wrapping_add_signed((exponent + 1022) << 52));
    let sum = 1. + small;
    let error = small - (sum - 1.);
    (sum + small.fma(adjustment, error) - 1.) * f64::MIN_POSITIVE
}

struct Bin {
    m: f64,
    i: usize,
    exponent: i32,
}

impl Bin {
    fn new(mut x: f64) -> Self {
        let mut offset = 0;
        if x < f64::MIN_POSITIVE {
            x *= (1_u64 << 54) as f64;
            offset = -54;
        }
        let raw = x.to_bits();
        let m = raw & FRACTION;
        // the upper half of the table already includes one factor of two
        let i = ((m + (1 << 44)) >> 45) as usize;
        Self {
            i,
            m: f64::from_bits(m | ONE),
            exponent: (raw >> 52) as i32 - 1023 + offset + i32::from(i >= 64),
        }
    }

    fn split(&self, reciprocal: f64) -> (f64, f64) {
        // near one the leading terms cancel, so keep the low part of the product
        let product = self.m * reciprocal;
        let z = product - 1.;
        let hi = f64::from_bits(z.to_bits() & HEAD);
        (hi, self.m.fma(reciprocal, -product) + (z - hi))
    }

    // keep both parts of log2(x) until the count has been applied, the rounded log loses too much on small tails
    fn log_for_power(&self) -> (f64, f64) {
        let (inv, center, low) = tables::POW_LOG[self.i];
        let product = self.m * inv;
        let z = product - 1.;
        let residual = self.m.fma(inv, -product);
        let z2 = z * z;
        let poly = [
            0.20610422759182717,
            -0.24044917394549947,
            0.28853900813029126,
            -0.3606737602222378,
        ]
        .into_iter()
        .fold(-0.1803191988725072_f64, |a, b| a.fma(z, b));
        let tail = z2 * z2 * poly;

        // the first three terms need the rounding errors from each multiply and add
        let (mut main, mut error) = (0.48089834696298794_f64, 5.047426419465401e-18_f64);
        for (a, b) in [
            (-0.5 * LOG2_E, -1.0182433171565255e-17),
            (LOG2_E, 2.0355203337837736e-17),
            (0., 0.),
        ] {
            let sum = main.fma(z, a);
            error = main.fma(z, -(sum - a)) + main.fma(residual, error.fma(z, b));
            main = sum;
        }
        let k = self.exponent as f64;
        let head = f64::from_bits((k + center + main + tail).to_bits() & !1);
        (head, low + (k - head + center + main + tail) + error)
    }

    fn natural(&self, error: f64) -> f64 {
        let (inv, hi, lo) = tables::LN[self.i];
        let z = self.m.fma(inv, -1.);
        let extra = if error == 0. {
            0.
        } else {
            let scale = (1023 - self.exponent + i32::from(self.i >= 64)).max(0) as u64;
            error * inv * f64::from_bits(scale << 52)
        };
        let r = z + extra;
        let tail = remainder(z, r, -0.18519546837240045, 0.14286095752552966);
        if self.exponent == 0 {
            let (a, b) = self.split(inv);
            return (a + hi) + (b + extra + lo + tail);
        }
        let k = self.exponent as f64;
        let upper = k.fma(0.6931471526622772, hi);
        let lower = k.fma(2.7897668087737545e-8, lo);
        upper + (r + (lower + tail))
    }
}

// the two quadratics are shared by the natural and base two log polynomials
fn remainder(z: f64, r: f64, intercept: f64, slope: f64) -> f64 {
    let a = z.fma(slope, intercept);
    let b = r.fma(z + 1.3773968685260196, 1.6167920880961428);
    let c = r.fma(z - 1.247722084649018, 1.6698808086292567);
    r * r * a * b * c
}

pub(crate) fn ln(x: f64) -> f64 {
    if x > 0. && x.is_finite() {
        Bin::new(x).natural(0.)
    } else {
        x.ln()
    }
}

pub(crate) fn ln_1p(x: f64) -> f64 {
    if x <= -1. || !x.is_finite() {
        return x.ln_1p();
    }
    if x.abs() <= 1. / (1 << 27) as f64 {
        return (-0.5 * x).fma(x, x);
    }
    let sum = 1. + x;
    Bin::new(sum).natural(x - (sum - 1.))
}

pub(crate) fn log2(x: f64) -> f64 {
    if x <= 0. || !x.is_finite() {
        return x.log2();
    }
    let bin = Bin::new(x);
    let (inv, base) = tables::LOG2[bin.i];
    let z = bin.m.fma(inv, -1.);
    let tail = remainder(z, z, -0.267180583815971, 0.20610479495873046);
    if bin.exponent != 0 {
        let hi = f64::from_bits(base.to_bits() & HEAD);
        return (bin.exponent as f64 + hi) + z.fma(LOG2_E, base - hi + tail);
    }
    let (a, b) = bin.split(inv);
    let leading = a * 1.4426950216293335;
    let sum = base + leading;
    let delta = leading - (sum - base);
    let low = b.fma(1.4426950216293335, z * 1.9259629911266175e-8);
    sum + (low + delta + tail)
}

// only nonnegative integer counts and probabilities between zero and one reach this path
pub(crate) fn probability_power(x: f64, n: f64) -> f64 {
    debug_assert!((0.0..=1.0).contains(&x) && n >= 0. && n.fract() == 0.);
    if n == 0. || x == 1. {
        return 1.;
    }
    if x == 0. {
        return 0.;
    }
    let (head, rest) = Bin::new(x).log_for_power();
    let scale = n * 128.;
    let scaled = head * scale;
    if scaled < -1075. * 128. {
        return 0.;
    }

    // pow uses the nearest table value while exp always rounds the base down
    let carry = scale.fma(rest, scale.fma(head, -scaled));
    let bin = scaled.floor();
    let fraction = scaled - bin;
    let (base, offset) = tables::POW_EXP[(bin as i64 & 127) as usize];
    let arg = (carry - offset) + fraction;
    let c = 3.889343398302362e-14_f64
        .fma(fraction, 3.5830246306243085e-11)
        .fma(fraction, 2.64664214717475e-8);
    let h = arg * c.fma(arg, 1.4662262387636996e-5).fma(arg, LN_2 / 128.);
    let y = base.fma(h, base);
    let exponent = bin as i64 >> 7;
    if exponent >= -1022 {
        return f64::from_bits(y.to_bits().wrapping_add_signed(exponent << 52));
    }
    // keep the intermediate normal and let the last multiply round the subnormal
    f64::from_bits(y.to_bits().wrapping_add_signed((exponent + 53) << 52)) / (1_u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_product_and_sum_round_only_once() {
        let x = std::hint::black_box(1.3492610375989473_f64);
        assert_eq!(
            x.fma(-1.8615986524716674, -1.665973888995539),
            -4.1777564184222635
        );
    }

    #[test]
    fn the_reference_rounding_is_the_same_on_intel_and_arm() {
        // these inputs differ by one ulp between the two macos math libraries
        assert_eq!(exp(1.9889414712380238), 7.307794156433341);
        assert_eq!(exp(-14.41043157094721), 5.516061338702622e-7);
        assert_eq!(exp(0.6156691498426868), 1.850894711175845);
        assert_eq!(ln(0.5247321766239973), -0.6448672863198875);
        assert_eq!(log2(0.36831680143754875), -1.440980885003059);
        assert_eq!(ln_1p(0.7784759911347493), 0.5757568128127231);
    }

    #[test]
    fn exponent_limits_and_values_next_to_one() {
        assert_eq!(probability_power(0., 0.), 1.);
        assert_eq!(probability_power(0.5, 1074.), f64::from_bits(1));
        assert_eq!(probability_power(0.5, 1075.), 0.);
        assert_eq!(exp(0.), 1.);
        assert_eq!(exp(710.), f64::INFINITY);
        assert_eq!(exp(-745.), f64::from_bits(1));
        assert_eq!(exp(-746.), 0.);
        assert_eq!(ln(1.), 0.);
        assert_eq!(ln(0.), f64::NEG_INFINITY);
        assert_eq!(ln(1. + f64::EPSILON), f64::EPSILON.next_down());
        assert_eq!(log2(f64::from_bits(1)), -1074.);
        assert_eq!(log2(f64::MIN_POSITIVE), -1022.);
        assert_eq!(ln_1p(-1.), f64::NEG_INFINITY);
        assert_eq!(ln_1p(-0.).to_bits(), (-0_f64).to_bits());
        assert_eq!(ln_1p(1e-28), 1e-28);
        assert!(ln(-1.).is_nan());
        assert!(ln_1p(-2.).is_nan());
        assert!(exp(f64::NAN).is_nan());
    }
}
