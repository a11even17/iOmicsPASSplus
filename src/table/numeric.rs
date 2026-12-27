use crate::math::Fma;

// read.delim goes through r_strtod5, rounding the digits as it reads them can change a singular fit
pub(crate) fn parse(s: &str) -> Option<f64> {
    let (negative, bytes) = sign(s.trim().as_bytes());
    let value = match bytes {
        [b'0', b'x' | b'X', rest @ ..] => hexadecimal(rest)?,
        [b'i' | b'I' | b'n' | b'N', ..] => return s.trim().parse().ok(),
        _ => decimal(bytes)?,
    };
    Some(if negative { -value } else { value })
}

fn sign(bytes: &[u8]) -> (bool, &[u8]) {
    match bytes {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, bytes),
    }
}

fn exponent(bytes: &[u8]) -> Option<i64> {
    let (negative, digits) = sign(bytes);
    if digits.is_empty() {
        return None;
    }
    let mut value = 0;
    for &digit in digits {
        if !digit.is_ascii_digit() {
            return None;
        }
        if value < 9999 {
            value = value * 10 + i64::from(digit - b'0');
        }
    }
    Some(if negative { -value } else { value })
}

fn decimal(bytes: &[u8]) -> Option<f64> {
    let mut value = 0_f64;
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        value = value.fma(10., (bytes[i] - b'0') as f64);
        i += 1;
    }
    let mut digits = i as i64;
    let mut exp = 0;
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            value = value.fma(10., (bytes[i] - b'0') as f64);
            i += 1;
        }
        digits += (i - start) as i64;
        exp -= (i - start) as i64;
    }
    if digits == 0 {
        return None;
    }
    if i < bytes.len() {
        if !matches!(bytes[i], b'e' | b'E') {
            return None;
        }
        exp += exponent(&bytes[i + 1..])?;
    }
    if value == 0. || exp == 0 {
        return Some(value);
    }
    // keep the small values alive without building an infinite divisor
    if exp + digits < -300 {
        for _ in 0..digits {
            value /= 10.;
        }
        exp += digits;
    }
    let factor = power(10., exp.unsigned_abs(), exp < -307);
    Some(if (-307..0).contains(&exp) {
        value / factor
    } else {
        value * factor
    })
}

fn hexadecimal(bytes: &[u8]) -> Option<f64> {
    let mut value = 0_f64;
    let mut fraction = None;
    let mut exp = 0;
    let mut digits = 0;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'.' if fraction.is_none() => {
                fraction = Some(0);
                continue;
            }
            b'p' | b'P' => {
                exp = exponent(&bytes[i + 1..])?;
                break;
            }
            _ => value = value.fma(16., (b as char).to_digit(16)? as f64),
        }
        digits += 1;
        if let Some(bits) = &mut fraction {
            *bits += 4;
        }
    }
    if digits == 0 {
        return None;
    }
    if value == 0. {
        return Some(value);
    }
    if let Some(bits) = fraction {
        if exp - bits < -122 {
            value /= power(2., bits as u64, false);
        } else {
            exp -= bits;
        }
    }
    let factor = power(2., exp.unsigned_abs(), false);
    Some(if exp < 0 {
        value / factor
    } else {
        value * factor
    })
}

fn power(mut base: f64, mut n: u64, inverse: bool) -> f64 {
    let mut factor = 1.;
    while n != 0 {
        if n & 1 != 0 {
            if inverse {
                factor /= base;
            } else {
                factor *= base;
            }
        }
        n >>= 1;
        base *= base;
    }
    factor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_precision_fields_follow_read_delim() {
        for (field, expected) in [
            ("2.35049827510949668", 2.350498275109497_f64),
            ("-1.4599819303165957", -1.4599819303165955),
            ("9.209162705416363", 9.209162705416365),
            ("1e204", 1.0000000000000004e204),
            ("1E-307", 9.999999999999993e-308),
            ("4.9406564584124654e-324", f64::from_bits(1)),
            ("0e6666", 0.),
            ("-0.0", -0.),
            (" .15 ", 0.15),
            ("0x01.5", 1.3125),
            ("-0X1.FFFp+1", -3.99951171875),
            ("0x1.22p-110", 8.726870060504663e-34),
        ] {
            assert_eq!(
                parse(field).unwrap().to_bits(),
                expected.to_bits(),
                "{field}"
            );
        }
    }

    #[test]
    fn malformed_numeric_fields_are_rejected() {
        for s in [
            "", "-", "+", "e-1", "1.5e", ".e9", "5e+", "1e2e3", "1.1.2", "0x", "0xfp-", "Infinit",
            "2.3abc", "NA",
        ] {
            assert!(parse(s).is_none(), "{s}");
        }
    }
}
