//! The chance that evidence came about another way (RC5, 2026-12-30): what holds a digest's
//! verdict (`digest.rs`) to one rule, decided only where the hypothesis it refutes makes
//! evidence like the trace's less than `P_REFUTE` of the time. Counted exactly for small sets,
//! where a chance is large and an approximation wrong, and by the normal, Poisson, and
//! saddle-point approximations named at each from there on.

pub(crate) fn ln_fact(n: u64) -> f64 {
    if n < 256 {
        return (2..=n).map(|i| (i as f64).ln()).sum();
    }
    let x = n as f64;
    x * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI * x).ln() + 1.0 / (12.0 * x)
}

/// The chance that a standard normal falls below `z` (Abramowitz and Stegun 7.1.26, to 1e-7).
pub(crate) fn normal_below(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let tail = 0.5 * poly * (-x * x).exp();
    if z < 0.0 { tail } else { 1.0 - tail }
}

/// The fewest paths whose touches' spread is judged by its normal approximation.
pub(crate) const MANY_PATHS: usize = 30;

/// The rate of a Poisson count whose mean is `m`, above 1, once a 0 is out of the question.
pub(crate) fn rate_of(m: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, m);
    for _ in 0..80 {
        let l = 0.5 * (lo + hi);
        if l / -f64::exp_m1(-l) < m { lo = l } else { hi = l }
    }
    0.5 * (lo + hi)
}

/// The logarithm of the chance that `k` draws with replacement from `d` paths touch every one:
/// draw by draw below `MANY_PATHS`, by the saddle point of the counts' generating function above.
pub(crate) fn ln_touch_all(k: u64, d: usize) -> f64 {
    if k < d as u64 {
        return f64::NEG_INFINITY;
    }
    if d < MANY_PATHS {
        let mut hit = vec![0.0f64; d + 1]; // the chance of each number of paths touched
        hit[0] = 1.0;
        for _ in 0..k.min(100 * d as u64) {
            for j in (1..=d).rev() {
                hit[j] = hit[j] * j as f64 / d as f64 + hit[j - 1] * (d - j + 1) as f64 / d as f64;
            }
            hit[0] = 0.0;
        }
        return hit[d].ln();
    }
    let (kf, df) = (k as f64, d as f64);
    let m = kf / df;
    if k == d as u64 {
        return ln_fact(k) - kf * df.ln();
    }
    if m > 40.0 {
        return 0.0;
    }
    let l = rate_of(m);
    let v = m * (1.0 + l - m);
    (ln_fact(k) - kf * df.ln() + df * l.exp_m1().ln() - kf * l.ln() - 0.5 * (2.0 * std::f64::consts::PI * df * v).max(1.0).ln()).min(0.0)
}

/// The chance that a draw with replacement which touches these `d` paths makes passes of these
/// lengths, each without a repeat (the ways to order each pass's paths over the ways to touch
/// all `d` in as many draws): given the paths, the same whatever corpus they were drawn from.
/// One path is touched the same way by either, so a draw is then one from two paths or more.
pub(crate) fn p_passes(lens: &[usize], d: usize) -> f64 {
    let k: u64 = lens.iter().map(|&l| l as u64).sum();
    if d < 2 {
        return 0.5f64.powf(k.saturating_sub(1) as f64);
    }
    let ways: f64 = lens.iter().map(|&l| ln_fact(d as u64) - ln_fact((d - l.min(d)) as u64)).sum();
    (ways - k as f64 * (d as f64).ln() - ln_touch_all(k, d)).exp().min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chance_of_passes_is_that_of_every_draw() {
        // of the 4^6 draws of six from four paths that touch all four, those of two passes of three
        let mut n = [0u32; 2];
        for x in 0..4096usize {
            let v: Vec<usize> = (0..6).map(|i| x >> (2 * i) & 3).collect();
            let distinct = |v: &[usize]| v.iter().collect::<std::collections::HashSet<_>>().len();
            if distinct(&v) == 4 {
                n[0] += 1;
                n[1] += u32::from(distinct(&v[..3]) == 3 && distinct(&v[3..]) == 3);
            }
        }
        // the bound counts every order of each pass, whichever paths the two hold together
        assert!(p_passes(&[3, 3], 4) >= n[1] as f64 / n[0] as f64 && p_passes(&[3, 3], 4) < 0.4, "{} {n:?}", p_passes(&[3, 3], 4));
        assert!((p_passes(&[2, 2], 2) - 4.0 / 14.0).abs() < 1e-9);
        assert_eq!(p_passes(&[1, 1, 1], 1), 0.25);
        // the exact and the approximate agree where they meet
        for k in [36u64, 58, 87] {
            let exact = {
                let d = 29;
                ln_touch_all(k, d)
            };
            let (kf, df) = (k as f64, 29.0f64);
            let l = rate_of(kf / df);
            let v = kf / df * (1.0 + l - kf / df);
            let near = ln_fact(k) - kf * df.ln() + df * l.exp_m1().ln() - kf * l.ln() - 0.5 * (2.0 * std::f64::consts::PI * df * v).ln();
            assert!((exact - near).abs() < 0.05, "{k}: {exact} {near}");
        }
        assert!(p_passes(&[96, 96], 100) < 1e-6 && p_passes(&[100_000; 2], 100_000) < 1e-300);
    }
}
