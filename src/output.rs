use std::fmt::{self, Display, Write as _};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::math::pow10;
use anyhow::{Context, Result};
use arrayvec::ArrayString;

pub fn publish(dir: &Path, output: &Path) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let dest = output.join(entry.file_name());
        fs::rename(entry.path(), &dest).with_context(|| format!("saving {}", dest.display()))?;
    }
    Ok(())
}

pub fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let mut out = BufWriter::with_capacity(
        65536,
        File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    write(&mut out)
        .and_then(|()| Ok(out.flush()?))
        .with_context(|| format!("writing {}", path.display()))
}

// the c++ tables use defaultfloat, six significant digits including signed zero
pub struct Num(pub f64);

impl Display for Num {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let x = self.0;
        // inf over inf in the original classifier gives nan, the sign bit depends on the cpu
        if x.is_nan() {
            return f.write_str("nan");
        }
        if x.is_sign_negative() {
            f.write_str("-")?;
        }
        if x.is_infinite() {
            return f.write_str("inf");
        }
        if x == 0. {
            return f.write_str("0");
        }

        // decide between fixed and scientific after rounding, e.g. 999999.9 becomes 1e+06
        let mut buf = ArrayString::<16>::new();
        write!(buf, "{:.5e}", x.abs())?;
        let (mantissa, exponent) = buf.split_once('e').unwrap();
        let e: i32 = exponent.parse().unwrap();
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        if !(-4..6).contains(&e) {
            return write!(f, "{mantissa}e{e:+03}");
        }
        if e == 0 {
            return f.write_str(mantissa);
        }
        let mut digits = ArrayString::<6>::new();
        digits.push_str(&mantissa[..1]);
        if mantissa.len() > 1 {
            digits.push_str(&mantissa[2..]);
        }
        if e < 0 {
            f.write_str("0.")?;
            f.write_str(&"000"[..(-1 - e) as usize])?;
            return f.write_str(&digits);
        }
        let pos = (e + 1) as usize;
        if digits.len() <= pos {
            f.write_str(&digits)?;
            f.write_str(&"00000"[..pos - digits.len()])
        } else {
            f.write_str(&digits[..pos])?;
            f.write_str(".")?;
            f.write_str(&digits[pos..])
        }
    }
}

// write.table chooses the shorter of fixed and exponential for each individual cell
pub struct RNum(pub f64);

impl Display for RNum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let x = self.0;
        if x == 0. {
            return f.write_str("0");
        }
        if x.is_nan() {
            return f.write_str("NA");
        }
        if !x.is_finite() {
            return f.write_str(if x > 0. { "Inf" } else { "-Inf" });
        }
        let r = x.abs();
        let mut power = r.log10().floor() as i32;
        let shift = 14 - power;
        let mut scaled = if (0..=22).contains(&shift) {
            r * pow10(shift)
        } else if shift >= 308 {
            r * 1e303 / pow10(303 - shift)
        } else {
            r / pow10(-shift)
        };
        if scaled < 1e14 {
            scaled *= 10.;
            power -= 1;
        }
        let mut rounded = scaled.round_ties_even() as u64;
        let mut digits = 15;
        while digits > 0 && rounded.is_multiple_of(10) {
            digits -= 1;
            rounded /= 10;
        }
        if digits == 0 {
            digits = 1;
            power += 1;
        }
        let mut left = power + 1;
        if (1..=22).contains(&power) && r < pow10(power) - 0.5 / pow10((15 - power).max(0)) {
            left -= 1;
        }
        let right = (digits - left).max(0);
        let fixed = left.max(1) + right + i32::from(right > 0);
        let scientific = digits + i32::from(digits > 1) + 4 + i32::from(power.abs() >= 100);
        if fixed <= scientific {
            write!(f, "{:.*}", right as usize, x)
        } else {
            let mut buf = ArrayString::<32>::new();
            write!(buf, "{:.*e}", (digits - 1) as usize, x)?;
            let (mantissa, exp) = buf.split_once('e').unwrap();
            write!(f, "{mantissa}e{:+03}", exp.parse::<i32>().unwrap())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaultfloat_at_rounding_boundaries() {
        for (x, expected) in [
            (0., "0"),
            (-0., "-0"),
            (2.34000001, "2.34"),
            (999999.5, "1e+06"),
            (1e5, "100000"),
            (-1.234567e-5, "-1.23457e-05"),
            (0.00009999999, "0.0001"),
            (9.876543e-275, "9.87654e-275"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
            (-f64::NAN, "nan"),
        ] {
            assert_eq!(Num(x).to_string(), expected);
        }
    }

    #[test]
    fn r_selects_width_per_value() {
        for (x, expected) in [
            (0.0001, "1e-04"),
            (-0., "0"),
            (1e-150, "1e-150"),
            (9.007765046553406e-149, "9.00776504655341e-149"),
            (9.999999999999995e36, "1e+37"),
            (1.000000000000005e37, "1.00000000000001e+37"),
            (-0.00001234567, "-1.234567e-05"),
            (1.234_567_891_234_568, "1.23456789123457"),
            (0.000123456789123456, "0.000123456789123456"),
        ] {
            assert_eq!(RNum(x).to_string(), expected);
        }
    }
}
