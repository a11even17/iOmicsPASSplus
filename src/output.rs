use std::fmt::{self, Display, Write as _};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use arrayvec::ArrayString;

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
        if x.is_sign_negative() {
            f.write_str("-")?;
        }
        if x.is_nan() {
            return f.write_str("nan");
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
        ] {
            assert_eq!(Num(x).to_string(), expected);
        }
    }
}
