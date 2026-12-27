use super::spline::{BASIS, FACTOR, LAST_INTERVAL};
use crate::math::Fma;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Correction {
    None,
    #[value(name = "BH")]
    Bh,
    Bonferroni,
    Qvalue,
}

// the caller supplies the valid tests for one direction at a time
pub(super) fn adjust(p: &[f64], method: Correction) -> (Vec<f64>, bool) {
    if method == Correction::None || p.len() < 2 {
        return (p.to_vec(), false);
    }
    let count = p.len() as f64;
    if method == Correction::Bonferroni {
        return (p.iter().map(|x| (x * count).min(1.)).collect(), false);
    }

    let mut order: Vec<_> = (0..p.len()).collect();
    order.sort_unstable_by(|&a, &b| p[a].total_cmp(&p[b]));
    let pi0 = if method == Correction::Qvalue {
        estimate_pi0(p, &order)
    } else {
        None
    };
    let mut out = vec![0.; p.len()];
    let mut best = 1_f64;
    for (rank, &i) in order.iter().enumerate().rev() {
        let rank = (rank + 1) as f64;
        // qvalue multiplies before the division, p.adjust divides first
        let candidate = match pi0 {
            Some(_) => p[i] * count / rank,
            None => count / rank * p[i],
        };
        best = best.min(candidate);
        out[i] = pi0.unwrap_or(1.) * best;
    }
    (out, method == Correction::Qvalue && pi0.is_none())
}

fn estimate_pi0(p: &[f64], order: &[usize]) -> Option<f64> {
    // qvalue's tabulate drops trailing empty bins, so the smoother then fails and the app uses bh
    if p[order[0]] < 0. || !(0.95..=1.).contains(&p[*order.last()?]) {
        return None;
    }
    let mut rhs = [0.; 21];
    for (i, row) in BASIS.iter().enumerate() {
        let lambda = (0.05 + i as f64 * 0.05).min(0.95);
        let count = p.len() - order.partition_point(|&j| p[j] < lambda);
        let estimate = count as f64 / (p.len() as f64 * (1. - lambda));
        for (j, &weight) in row.iter().enumerate() {
            rhs[i + j] = estimate.fma(weight, rhs[i + j]);
        }
    }

    // only the last spline coefficient contributes at the right endpoint
    for (i, row) in FACTOR.iter().enumerate() {
        let width = i.min(3);
        let dot = row[3 - width..3]
            .iter()
            .zip(&rhs[i - width..i])
            .fold(0., |s, (&a, &b)| a.fma(b, s));
        rhs[i] = (rhs[i] - dot) / row[3];
    }
    let mut last = rhs[20] / FACTOR[20][3];
    for _ in 0..3 {
        last = last * LAST_INTERVAL / LAST_INTERVAL;
    }
    (last > 0.).then(|| last.min(1.))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qvalue_falls_back_to_bh_when_the_last_bin_is_empty() {
        let p = [0.11, 0.03, 0.12, 0.03];
        let (q, fallback) = adjust(&p, Correction::Qvalue);
        assert!(fallback);
        assert_eq!(q, [0.12, 0.06, 0.12, 0.06]);
        assert_eq!(adjust(&p, Correction::Bh).0, q);
        assert_eq!(
            adjust(&p, Correction::Bonferroni).0,
            [0.44, 0.12, 0.48, 0.12]
        );
    }

    #[test]
    fn qvalue_uses_the_spline_at_the_last_lambda() {
        let mut p: Vec<_> = (0..49).map(|i| f64::from(i) * (0.6 / 48.)).collect();
        p[48] = 0.6;
        p.push(1.);
        let (q, fallback) = adjust(&p, Correction::Qvalue);
        assert!(!fallback);
        assert_eq!(q[1], 0.04461387436531346);
        assert_eq!(q[49], 0.14276439796900306);
    }
}
