use crate::math::{self, Fma, probability_power};

// r's phyper(k - 1, K, N - K, n, lower.tail = FALSE), discovery uses boost instead
pub(super) fn upper(total: usize, members: usize, draws: usize, hits: usize) -> f64 {
    if draws > total || members > total {
        return f64::NAN;
    }
    if hits <= draws.saturating_sub(total - members) {
        return 1.;
    }
    if hits > draws.min(members) {
        return 0.;
    }

    let (total, n) = (total as f64, draws as f64);
    let (mut a, mut b) = (members as f64, total - members as f64);
    let mut x = (hits - 1) as f64;
    let swap = x * total > n * a;
    if swap {
        std::mem::swap(&mut a, &mut b);
        x = n - x - 1.;
    }

    // start at the boundary mass and sum ratios towards the smaller tail
    let (p, q) = (n / total, (total - n) / total);
    let mass = binomial(x, a, p, q) * binomial(n - x, b, p, q) / binomial(n, total, p, q);
    if mass == 0. {
        return if swap { 0. } else { 1. };
    }
    let (mut sum, mut term) = (0., 1.);
    while x > 0. && term >= f64::EPSILON * sum {
        term *= x * (b - n + x) / (n + 1. - x) / (a + 1. - x);
        sum += term;
        x -= 1.;
    }
    if swap {
        mass * (1. + sum)
    } else {
        (-mass).fma(1. + sum, 0.5) + 0.5
    }
}

fn binomial(x: f64, n: f64, p: f64, q: f64) -> f64 {
    if x == 0. {
        return if p > q {
            probability_power(q, n)
        } else {
            pow1p(-p, n)
        };
    }
    if x == n {
        return if p > q {
            pow1p(-q, n)
        } else {
            probability_power(p, n)
        };
    }
    let log_mass =
        stirling(n) - stirling(x) - stirling(n - x) - deviance(x, n * p) - deviance(n - x, n * q);
    let scale = 1.8378770664093456 + math::ln(x) + math::ln_1p(-x / n);
    math::exp(log_mass - 0.5 * scale)
}

fn pow1p(x: f64, n: f64) -> f64 {
    match n as usize {
        0 => 1.,
        1 => x + 1.,
        2 => x.fma(x + 2., 1.),
        3 => x.fma(x.fma(x + 3., 3.), 1.),
        4 => x.fma(x.fma(x.fma(x + 4., 6.), 4.), 1.),
        _ if (1. + x) - 1. == x => probability_power(1. + x, n),
        _ => math::exp(n * math::ln_1p(x)),
    }
}

fn deviance(x: f64, mean: f64) -> f64 {
    let d = x - mean;
    if d.abs() < 0.1 * (x + mean) {
        let v = d / (x + mean);
        let mut sum = d * 0.5 * v;
        let mut term = x * v;
        for j in 1..1000 {
            term *= v * v;
            let next = sum + term / f64::from(2 * j + 1);
            if next == sum {
                break;
            }
            sum = next;
        }
        return 2. * sum;
    }
    let log = math::ln(x / mean);
    if x > mean {
        x.fma(log - 1., mean)
    } else {
        x.fma(log, mean) - x
    }
}

// only integer counts reach stirlerr here
fn stirling(n: f64) -> f64 {
    const SMALL: [f64; 16] = [
        0.,
        0.08106146679532726,
        0.0413406959554093,
        0.02767792568499834,
        0.020790672103765093,
        0.016644691189821193,
        0.013876128823070748,
        0.01189670994589177,
        0.010411265261972096,
        0.009255462182712733,
        0.00833056343336287,
        0.007573675487951841,
        0.00694284010720953,
        0.006408994188004207,
        0.0059513701127588475,
        0.005554733551962801,
    ];
    const S: [f64; 7] = [
        1. / 12.,
        1. / 360.,
        1. / 1260.,
        1. / 1680.,
        1. / 1188.,
        691. / 360360.,
        1. / 156.,
    ];
    let last = match n as usize {
        0..=15 => return SMALL[n as usize],
        16..=23 => 6,
        24..=27 => 5,
        28..=86 => 4,
        87..=205 => 3,
        206..=6180 => 2,
        6181..=15_700_000 => 1,
        _ => 0,
    };
    S[..last]
        .iter()
        .rev()
        .fold(S[last], |acc, s| s - acc / (n * n))
        / n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_masses_match_r_on_both_sides_of_the_mean() {
        assert_eq!(upper(64, 9, 3, 1), 0.3703197004608295);
        assert_eq!(upper(128, 61, 96, 61), 9.076677406433294e-12);
        assert_eq!(upper(160, 10, 14, 10), 4.401840284003195e-13);
        assert_eq!(upper(8192, 5978, 1897, 1897), 8.436981130850255e-304);
    }

    #[test]
    fn inclusive_upper_tail() {
        assert_eq!(upper(10, 5, 6, 1), 1.);
        assert_eq!(upper(10, 5, 6, 6), 0.);
        assert_eq!(upper(10, 0, 0, 0), 1.);
        assert!(upper(10, 5, 11, 0).is_nan());
        for (total, members, draws, hits, expected) in [
            (94, 14, 15, 1, 0.928606381831277),
            (640, 29, 25, 5, 0.0037683144668052638),
            (46_000, 200, 50, 10, 1.698869876303018e-14),
            (1387, 680, 706, 336, 0.8732625131007326),
            (14, 12, 6, 6, 0.30769230769230754),
        ] {
            assert_eq!(upper(total, members, draws, hits), expected);
        }
    }
}
