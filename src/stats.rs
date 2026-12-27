// the discovery code uses a numeric sentinel, including in its mean and sd helpers
pub const NA: f64 = 1e6;

pub fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.;
    let mut count = 0;
    for x in values {
        if x != NA {
            sum += x;
            count += 1;
        }
    }
    sum / count as f64
}

pub fn median(values: &mut [f64]) -> f64 {
    let mid = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (left, &mut right, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    if even {
        (left.iter().copied().fold(f64::NEG_INFINITY, f64::max) + right) / 2.
    } else {
        right
    }
}

pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    // each mean uses the whole row, only the products use complete pairs
    let mu_a = mean(a.iter().copied());
    let mu_b = mean(b.iter().copied());
    let (mut xy, mut xx, mut yy) = (0., 0., 0.);
    for (&x, &y) in a.iter().zip(b) {
        if x != NA && y != NA {
            let (dx, dy) = (x - mu_a, y - mu_b);
            xy = dx.mul_add(dy, xy);
            xx += dx * dx;
            yy += dy * dy;
        }
    }
    xy / (xx * yy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_row_means_for_incomplete_pairs() {
        let r = correlation(&[1., 2., NA, 12.], &[2., 1., 12., NA]);
        assert_eq!(r, 24. / 25.);
        assert!(correlation(&[1., 1.], &[1., 2.]).is_nan());
    }

    #[test]
    fn center_of_odd_and_even_samples() {
        assert_eq!(median(&mut [9., 4., 7.]), 7.);
        assert_eq!(median(&mut [7., 2., 2., 3.]), 2.5);
    }
}
