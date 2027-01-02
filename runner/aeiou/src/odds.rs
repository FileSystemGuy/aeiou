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

/// The chance of `r` events or fewer where a Poisson count's mean is `m`.
pub(crate) fn p_as_few(r: u64, m: f64) -> f64 {
    if m <= 0.0 { 1.0 } else { (0..=r).map(|i| (i as f64 * m.ln() - m - ln_fact(i)).exp()).sum::<f64>().min(1.0) }
}

/// The most touches whose ascents and turns are counted exactly.
const EXACT: usize = 64;

/// The chance of a count no likelier than this one, by its distribution.
fn two_sided(p: &[f64], at: usize) -> f64 {
    p.iter().filter(|&&x| x <= p[at] * (1.0 + 1e-9)).sum()
}

/// The same by the normal curve, `half` a step in from it.
fn two_sided_normal(x: f64, mean: f64, var: f64) -> f64 {
    if var <= 0.0 { 1.0 } else { (2.0 * normal_below(-((x - mean).abs() - 0.5).max(0.0) / var.sqrt())).min(1.0) }
}

fn sum_of(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// The chances of 0 to m-1 ascents in a shuffle of m (the Eulerian numbers).
fn ascents(m: usize) -> Vec<f64> {
    let mut p = vec![1.0f64];
    for n in 2..=m {
        let at = |k: usize| p.get(k).copied().unwrap_or(0.0);
        p = (0..n).map(|k| ((k + 1) as f64 * at(k) + if k > 0 { (n - k) as f64 * at(k - 1) } else { 0.0 }) / n as f64).collect();
    }
    p
}

/// The chances of 0 to m-2 turns, a touch above both its neighbours or below both, in a
/// shuffle of m (André's numbers of alternating runs, one more than the turns).
fn turns(m: usize) -> Vec<f64> {
    let mut p = vec![1.0f64]; // of 2
    for n in 3..=m {
        let at = |r: i64| if r >= 0 { p.get(r as usize).copied().unwrap_or(0.0) } else { 0.0 };
        // runs r+1: (r+1) R(n-1, r+1) + 2 R(n-1, r) + (n-r-1) R(n-1, r-1)
        p = (0..n as i64 - 1).map(|r| ((r + 1) as f64 * at(r) + 2.0 * at(r - 1) + (n as i64 - r - 1) as f64 * at(r - 2)) / n as f64).collect();
    }
    p
}

/// The least chance, under a shuffle of each of these passes, of the pairs that ascend, of the
/// turns, and of the commonest step, up or down, taken as often: a scan either way, scans in
/// turn, blocks, and a walk from both ends each make one of them small. A pass is a list of
/// ranks, no two the same, in one piece or cut where a step is not to be counted (RC13); its steps
/// are counted among its own.
pub(crate) fn p_shuffled(passes: &[Vec<Vec<i64>>]) -> f64 {
    let (mut up, mut turned, mut steps) = (0usize, 0usize, std::collections::HashMap::<i64, u64>::new());
    // the pieces' lengths; each pass's, and the part of its steps that is counted
    let (mut lens, mut whole) = (vec![], vec![]);
    for pieces in passes {
        let p = pieces.concat();
        let mut own: Vec<usize> = (0..p.len()).collect();
        own.sort_unstable_by_key(|&i| p[i]);
        let mut rank = vec![0i64; p.len()];
        for (r, &i) in own.iter().enumerate() {
            rank[i] = r as i64;
        }
        let (mut rest, mut counted) = (&rank[..], 0);
        for piece in pieces {
            let (own, next) = rest.split_at(piece.len());
            rest = next;
            if own.len() < 2 {
                continue;
            }
            let deltas: Vec<i64> = own.windows(2).map(|w| w[1] - w[0]).collect();
            up += deltas.iter().filter(|&&s| s > 0).count();
            turned += deltas.windows(2).filter(|w| (w[0] > 0) != (w[1] > 0)).count();
            counted += deltas.len();
            for s in deltas {
                *steps.entry(s).or_insert(0) += 1;
            }
            lens.push(own.len());
        }
        if counted > 0 {
            whole.push((p.len(), counted as f64 / (p.len() - 1) as f64));
        }
    }
    if lens.is_empty() {
        return 1.0;
    }
    let (p_up, p_turn) = if lens.iter().sum::<usize>() <= EXACT {
        let of = |f: fn(usize) -> Vec<f64>| lens.iter().fold(vec![1.0], |a, &m| sum_of(&a, &f(m)));
        (two_sided(&of(ascents), up), two_sided(&of(turns), turned))
    } else {
        let sum = |f: fn(f64) -> f64| lens.iter().map(|&m| f(m as f64)).sum::<f64>();
        let long = |f: fn(f64) -> f64| lens.iter().filter(|&&m| m > 2).map(|&m| f(m as f64)).sum::<f64>();
        (
            two_sided_normal(up as f64, sum(|m| (m - 1.0) / 2.0), sum(|m| (m + 1.0) / 12.0)),
            two_sided_normal(turned as f64, long(|m| 2.0 * (m - 2.0) / 3.0), long(|m| if m < 4.0 { 2.0 / 9.0 } else { (16.0 * m - 29.0) / 90.0 })),
        )
    };
    // a step of s is one of m-|s| pairs of ranks, each side by side with chance 1/m: about a
    // Poisson count, and the chance that any step's reaches the commonest's is under their sum
    let c = steps.values().copied().max().unwrap_or(0);
    let p_step = if c < 3 {
        1.0
    } else {
        whole.sort_unstable_by_key(|w| w.0);
        let most = whole.last().unwrap().0;
        // the passes longer than s: how many, and the sum of 1/m over them, each by its counted part
        let (mut n, mut inv, mut i) = (whole.iter().map(|w| w.1).sum::<f64>(), whole.iter().map(|w| w.1 / w.0 as f64).sum::<f64>(), 0);
        let mut sum = 0.0;
        for s in 1..most {
            while whole[i].0 <= s {
                (n, inv, i) = (n - whole[i].1, inv - whole[i].1 / whole[i].0 as f64, i + 1);
            }
            sum += 2.0 * poisson_from(n - s as f64 * inv, c);
            if sum >= 1.0 {
                break;
            }
        }
        sum.min(1.0)
    };
    p_up.min(p_turn).min(p_step)
}

/// The chance of a Poisson count of `c` or more (a bound of it, close where it is small).
fn poisson_from(rate: f64, c: u64) -> f64 {
    let next = rate / (c + 1) as f64;
    if rate <= 0.0 {
        0.0
    } else if next >= 1.0 {
        1.0
    } else {
        ((c as f64 * rate.ln() - rate - ln_fact(c)).exp() / (1.0 - next)).min(1.0)
    }
}

/// The skew an even look is weighed against: a tenth of the offsets taking half of the reads,
/// each of them read `HOT` times the mean, and the rest `COLD`.
const HOT: f64 = 5.0;
const COLD: f64 = 0.5 / 0.9;

/// The reads an offset takes, as values and their chances: a Poisson count of `rate`, times
/// `weight`, its 0 left out; past 100 a normal's, on a grid.
fn counts_at(rate: f64, weight: f64, out: &mut Vec<(f64, f64)>) {
    if rate > 100.0 {
        let sd = rate.sqrt();
        out.extend((-60..=60).map(|i| {
            let z = i as f64 / 10.0;
            (rate + z * sd, weight * 0.1 * (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt())
        }));
        return;
    }
    let mut p = weight * (-rate).exp();
    for c in 1..=(rate + 12.0 * rate.sqrt() + 20.0) as usize {
        p *= rate / c as f64;
        out.push((c as f64, p));
    }
}

/// Of `d` offsets whose counts fall so, the mean and the variance of the reads the most read
/// `top` of them take, all the reads given: the mean over the top part of the counts, and each
/// offset's part in it beyond what its own count tells.
fn top_reads(mut counts: Vec<(f64, f64)>, d: f64, top: f64) -> (f64, f64) {
    counts.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let all: f64 = counts.iter().map(|c| c.1).sum();
    let part = top / d;
    let (mut left, mut sum, mut least) = (part, 0.0, 0.0);
    for &(x, p) in &counts {
        let p = (p / all).min(left);
        sum += x * p;
        left -= p;
        least = x;
        if left <= 0.0 {
            break;
        }
    }
    let mean = |f: &dyn Fn(f64) -> f64| counts.iter().map(|&(x, p)| f(x) * p / all).sum::<f64>();
    let (mx, my) = (mean(&|x| x), mean(&|x| (x - least).max(0.0)));
    let (vx, vy) = (mean(&|x| (x - mx).powi(2)), mean(&|x| ((x - least).max(0.0) - my).powi(2)));
    let xy = mean(&|x| (x - mx) * ((x - least).max(0.0) - my));
    (d * sum, d * (vy - if vx > 1e-12 { xy * xy / vx } else { 0.0 }).max(0.0))
}

/// The mean and the variance of the reads the most read `top` of `d` offsets take, of `n` spread
/// evenly over them: each offset's count a Poisson one, 1 or more, of mean n/d.
pub(crate) fn top_if_even(n: u64, d: u64, top: u64) -> (f64, f64) {
    if n <= d {
        return (top as f64, 0.0);
    }
    let m = n as f64 / d as f64;
    let mut c = vec![];
    counts_at(if m > 40.0 { m } else { rate_of(m) }, 1.0, &mut c);
    top_reads(c, d as f64, top as f64)
}

/// The same were the reads skewed (`HOT`), over the offsets a skewed spread would have met.
pub(crate) fn top_if_skewed(n: u64, d: u64, top: u64) -> (f64, f64) {
    if n <= d {
        return (top as f64, 0.0);
    }
    let m = n as f64 / d as f64;
    let at = |rate: f64| {
        let mut c = vec![];
        counts_at(HOT * rate, 0.1, &mut c);
        counts_at(COLD * rate, 0.9, &mut c);
        c
    };
    // the rate whose counts, those of 0 left out, have this mean
    let (mut lo, mut hi) = (0.0, m);
    for _ in 0..50 {
        let r = 0.5 * (lo + hi);
        let seen = 0.1 * -f64::exp_m1(-HOT * r) + 0.9 * -f64::exp_m1(-COLD * r);
        if r / seen < m { lo = r } else { hi = r }
    }
    top_reads(at(0.5 * (lo + hi)), d as f64, top as f64)
}

/// The mean and the variance of how many offsets `n` reads so skewed meet, of `of` there are.
pub(crate) fn met_if_skewed(n: u64, of: f64) -> (f64, f64) {
    let r = n as f64 / of;
    let (hot, cold) = (-f64::exp_m1(-HOT * r), -f64::exp_m1(-COLD * r));
    (of * (0.1 * hot + 0.9 * cold), of * (0.1 * hot * (1.0 - hot) + 0.9 * cold * (1.0 - cold)))
}

/// The chance that paths touched again, `again` touches of each in all, agree each with itself
/// in a value drawn at every touch, the values as common as `seen` has them.
pub(crate) fn p_agree(seen: &[u64], again: &[u64]) -> f64 {
    let all = seen.iter().sum::<u64>() as f64;
    let mut of = std::collections::HashMap::new();
    let mut ln = 0.0;
    for &c in again {
        ln += *of.entry(c).or_insert_with(|| seen.iter().map(|&s| (s as f64 / all).powf(c as f64)).sum::<f64>().ln());
    }
    ln.exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every order of a few, counted out.
    fn orders(n: usize) -> Vec<Vec<i64>> {
        if n == 0 {
            return vec![vec![]];
        }
        orders(n - 1).into_iter().flat_map(|p| (0..n).map(move |i| {
            let mut q = p.clone();
            q.insert(i, n as i64 - 1);
            q
        })).collect()
    }

    #[test]
    fn the_counts_of_a_shuffle_are_those_of_every_order() {
        for n in 2..=7 {
            let all = orders(n);
            let of = |f: &dyn Fn(&[i64]) -> usize, len: usize| {
                let mut c = vec![0.0; len];
                all.iter().for_each(|p| c[f(p)] += 1.0 / all.len() as f64);
                c
            };
            let up = of(&|p| p.windows(2).filter(|w| w[1] > w[0]).count(), n);
            let turn = of(&|p| p.windows(3).filter(|w| (w[1] > w[0]) != (w[2] > w[1])).count(), n - 1);
            assert!(up.iter().zip(ascents(n)).all(|(a, b)| (a - b).abs() < 1e-12) && ascents(n).len() == n, "{n}: {up:?}");
            assert!(turn.iter().zip(turns(n)).all(|(a, b)| (a - b).abs() < 1e-12) && turns(n).len() == n - 1, "{n}: {turn:?}");
        }
    }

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

    #[test]
    fn repeats_that_agree() {
        assert!((p_agree(&[8, 8], &[2]) - 0.5).abs() < 1e-12);
        assert!((p_agree(&[8, 8], &[2, 3]) - 0.125).abs() < 1e-12);
        assert!((p_agree(&[1; 16], &[2]) - 0.0625).abs() < 1e-12);
    }
}
