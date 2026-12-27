use crate::math::Fma;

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

pub struct Observations<'a> {
    values: &'a [f64],
    center: f64,
}

impl<'a> Observations<'a> {
    pub fn new(values: &'a [f64]) -> Self {
        // each mean uses the whole row, only the products depend on the other endpoint
        Self {
            values,
            center: mean(values.iter().copied()),
        }
    }

    pub fn correlation(&self, other: &Self) -> f64 {
        let (mut xy, mut xx, mut yy) = (0., 0., 0.);
        for (&x, &y) in self.values.iter().zip(other.values) {
            if x != NA && y != NA {
                let (dx, dy) = (x - self.center, y - other.center);
                xy = dx.fma(dy, xy);
                xx += dx * dx;
                yy += dy * dy;
            }
        }
        xy / (xx * yy).sqrt()
    }
}

// r compares the distances to both decimal neighbors before breaking ties
pub fn round(value: f64, scale: f64) -> f64 {
    let x = value.abs();
    let scaled = x * scale;
    let down = scaled.floor() / scale;
    let up = scaled.ceil() / scale;
    let result = if up - x < x - down || (up - x == x - down && scaled.floor() % 2. == 1.) {
        up
    } else {
        down
    };
    result.copysign(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_row_means_for_incomplete_pairs() {
        let r = Observations::new(&[1., 2., NA, 12.])
            .correlation(&Observations::new(&[2., 1., 12., NA]));
        assert_eq!(r, 24. / 25.);
        assert!(
            Observations::new(&[1., 1.])
                .correlation(&Observations::new(&[1., 2.]))
                .is_nan()
        );
    }

    #[test]
    fn center_of_odd_and_even_samples() {
        assert_eq!(median(&mut [9., 4., 7.]), 7.);
        assert_eq!(median(&mut [7., 2., 2., 3.]), 2.5);
    }
}
