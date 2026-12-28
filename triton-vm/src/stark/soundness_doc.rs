// FRI is deprecated, and this file is about FRI.
#![allow(deprecated)]

//! Checks that the constants and computed bounds in the specification's
//! chapter on soundness agree with the code.
//!
//! The chapter contains two tables delimited by HTML comments. The first lists
//! the protocol constants that the soundness analysis depends on; this test
//! compares each against its source in the code. The second lists the
//! resulting soundness errors; this test recomputes them from the formulas of
//! the chapter and compares the results up to the precision printed there.

use std::collections::HashMap;
use std::path::Path;

use air::table_column::HashAuxColumn;
use strum::IntoEnumIterator;
use twenty_first::tip5;

use super::*;
use crate::table::master_table::MasterAuxTable;

const SPEC_PATH: &str = "../specification/src/soundness.md";
const FRI_SPEC_PATH: &str = "../specification/src/fri-soundness.md";
const CONSTANTS_MARKERS: [&str; 2] = [
    "<!-- soundness-constants start -->",
    "<!-- soundness-constants stop -->",
];
const RESULTS_MARKERS: [&str; 2] = [
    "<!-- soundness-results start -->",
    "<!-- soundness-results stop -->",
];
const FRI_RESULTS_MARKERS: [&str; 2] = [
    "<!-- fri-soundness-results start -->",
    "<!-- fri-soundness-results stop -->",
];
const STIR_SPEC_PATH: &str = "../specification/src/stir-soundness.md";
const STIR_RESULTS_MARKERS: [&str; 2] = [
    "<!-- stir-soundness-results start -->",
    "<!-- stir-soundness-results stop -->",
];

/// The trace lengths (as log₂) for which the chapter lists results, in the
/// order of the columns of the results table: worst case, then average case.
const LOG2_TRACE_LENGTHS: [u32; 2] = [MAX_LOG2_PADDED_HEIGHT, 21];

/// A row of a markdown table: the key in the first cell (in backticks), and
/// the numeric cells, each with the number of decimal places it is written
/// with.
type Row = Vec<(f64, usize)>;

fn read_table(spec: &str, [start, stop]: [&str; 2]) -> HashMap<String, Row> {
    let start = spec.find(start).expect("start marker must exist") + start.len();
    let stop = spec.find(stop).expect("stop marker must exist");

    let mut rows = HashMap::new();
    for line in spec[start..stop].lines() {
        let cells = line.split('|').map(str::trim).collect_vec();
        let Some(key) = cells.get(1) else { continue };
        let Some(key) = key.strip_prefix('`').and_then(|k| k.strip_suffix('`')) else {
            continue;
        };
        let values = cells[2..]
            .iter()
            .filter_map(|cell| {
                let value = cell.parse::<f64>().ok()?;
                let decimals = cell.split_once('.').map_or(0, |(_, frac)| frac.len());
                Some((value, decimals))
            })
            .collect();
        rows.insert(key.to_string(), values);
    }
    rows
}

fn binary_entropy(x: f64) -> f64 {
    -x * x.log2() - (1.0 - x) * (1.0 - x).log2()
}

/// The `Q`-ary entropy function `H_Q(x)`, with `log2_q` = log₂(Q).
fn q_ary_entropy(x: f64, log2_q: f64) -> f64 {
    // log₂(Q − 1) = log₂(Q) for the fields in question, up to f64 precision.
    (x * log2_q + binary_entropy(x)) / log2_q
}

/// The Elias radius `r` defined by `rate = 1 − H_Q(r)`, by bisection.
fn elias_radius(rate: f64, log2_q: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0 - rate);
    for _ in 0..200 {
        let mid = (lo + hi) / 2.0;
        if 1.0 - q_ary_entropy(mid, log2_q) > rate {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// All quantities of the chapter's results table, for one regime and one
/// trace length. Errors are given as log₂.
#[derive(Debug, Clone, Copy)]
struct Bounds {
    log2_eta: f64,
    log2_list_size: f64,
    eps_challenges: f64,
    eps_quotient_weights: f64,
    eps_ood_point: f64,
    eps_deep_weights: f64,
    eps_folding: f64,
    eps_queries: f64,
    eps_last_round: f64,
    /// The sum of the errors of all folding rounds, as log₂.
    eps_folding_sum: f64,
    /// The failure probability of the extractor, as log₂.
    eps_extractor: f64,
    num_folding_rounds: f64,
}

impl Bounds {
    fn errors(&self) -> [f64; 7] {
        [
            self.eps_challenges,
            self.eps_quotient_weights,
            self.eps_ood_point,
            self.eps_deep_weights,
            self.eps_folding,
            self.eps_queries,
            self.eps_last_round,
        ]
    }

    /// The round-by-round soundness error, as log₂.
    fn eps_rbr(&self) -> f64 {
        self.errors().into_iter().fold(f64::MIN, f64::max)
    }

    /// The (knowledge) soundness error of the IOP, the sum of the per-round
    /// errors with one folding error per folding round, as log₂.
    fn eps_iop(&self) -> f64 {
        let others = [
            self.eps_folding_sum,
            self.eps_extractor,
            self.eps_challenges,
            self.eps_quotient_weights,
            self.eps_ood_point,
            self.eps_deep_weights,
            self.eps_queries,
            self.eps_last_round,
        ];
        others.into_iter().map(f64::exp2).sum::<f64>().log2()
    }
}

/// The conjectured bound on the number of exceptional challenges per line,
/// for code length m, rate ρ, and slack η: the form of the S-two whitepaper,
/// Appendix A.5, which is m · c₁ · 2^(c₂ H₂(ρ)/η) with c₁ = 1.
#[derive(Debug, Clone, Copy)]
struct Form {
    c2: f64,
}

impl Form {
    fn exceptional(self, m: f64, eta: f64, rate: f64) -> f64 {
        m * (self.c2 * binary_entropy(rate) / eta).exp2()
    }

    /// The same count for a parametrized curve of degree `d`, not a line. The
    /// whitepaper states no curve case, so the degree enters as the factor d
    /// that BCIKS20, Theorem 1.5 proves.
    fn exceptional_curve(self, d: f64, m: f64, eta: f64, rate: f64) -> f64 {
        d * self.exceptional(m, eta, rate)
    }
}

/// Round up to two decimals.
fn ceil2(x: f64) -> f64 {
    (x * 100.0).ceil() / 100.0
}

/// The FRI verifier the bounds are computed for.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum FriVariant {
    /// The checks described in section “FRI” of `soundness.md`.
    Described,

    /// The checks of the implemented verifier, analyzed in `fri-soundness.md`:
    /// the tested code has `2^R − 2` more coefficients, and every folding
    /// round tests a line on the domain D_1 of length |D|/2.
    Implemented,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum Regime {
    Proven,
    Conjectured,
}

/// The protocol parameters the bounds depend on.
#[derive(Debug, Clone, Copy)]
struct Params {
    log2_field: f64,
    num_queries: f64,
    num_segments: f64,
    trace_len: f64,
    /// ρ|D|
    randomized_trace_len: f64,
    /// |D|
    fri_domain_len: f64,
    last_fri_domain_len: f64,
    num_folding_rounds: f64,
    /// The maximum over all table-linking arguments of the number of terms
    /// plus the degree of the defect polynomial, divided by the trace length.
    max_link_terms_per_row: f64,
    /// Univariate batching: the number of AIR constraints the powers of one
    /// indeterminate batch in round 2, so the degree of that curve plus one.
    num_constraints: f64,
    /// Univariate batching: the sum of the degrees of the curves along which
    /// round 4 batches, one per indeterminate.
    deep_curve_degrees: f64,
    /// The form of the conjecture, with its constants.
    form: Form,
    fri_variant: FriVariant,
}

impl Params {
    fn log2_ext_field(&self) -> f64 {
        3.0 * self.log2_field
    }

    /// The number of coefficients of the code the low-degree test tests:
    /// ρ|D| for the described FRI, and ρ|D| + 2^R − 2 for the implemented one.
    fn code_dim(&self) -> f64 {
        match self.fri_variant {
            FriVariant::Described => self.randomized_trace_len,
            FriVariant::Implemented => {
                self.randomized_trace_len + 2_f64.powf(self.num_folding_rounds) - 2.0
            }
        }
    }

    /// The chapter's error terms for a given slack η and list size ℓ,
    /// exceptional count B(m, k) for code length m and k coefficients,
    /// exceptional count `deep_curve` for the curve of round 4, and
    /// agreement A.
    fn bounds(
        &self,
        eta: f64,
        list_size: f64,
        exceptional: impl Fn(f64, f64) -> f64,
        deep_curve: f64,
        agreement: f64,
    ) -> Bounds {
        let log2_e = self.log2_ext_field();
        let n = self.fri_domain_len;
        let k = self.num_segments;
        let l = list_size;
        let qe_degree = self.trace_len + k * self.code_dim() + k - 1.0;
        let ood_exclusions = self.trace_len + (2.0 + 2.0 * k) * n;

        // In the described FRI, folding round r tests a line on the domain D_r
        // of length |D|/2^r. In the implemented FRI, every folding round tests
        // a line on D_1.
        // a line on D_1 whose words agree with polynomials of fewer than
        // k_r = ρ|D_1| + 2^(R−1) − 2^(r−1) coefficients.
        let rate = self.randomized_trace_len / n;
        let fold_errors = (1..=self.num_folding_rounds as i32)
            .map(|r| match self.fri_variant {
                FriVariant::Described => {
                    let m = n / 2_f64.powi(r);
                    exceptional(m, rate * m)
                }
                FriVariant::Implemented => {
                    let k = rate * n / 2.0 + 2_f64.powf(self.num_folding_rounds - 1.0)
                        - 2_f64.powi(r - 1);
                    exceptional(n / 2.0, k)
                }
            })
            .collect_vec();
        let fold_sum = fold_errors.iter().sum::<f64>();
        let fold_max = fold_errors.iter().copied().fold(f64::MIN, f64::max);

        Bounds {
            log2_eta: eta.log2(),
            log2_list_size: l.log2(),
            eps_challenges: (l * self.max_link_terms_per_row * self.trace_len).log2() - log2_e,
            eps_quotient_weights: (l * (self.num_constraints - 1.0)).log2() - log2_e,
            eps_ood_point: (l * qe_degree + ood_exclusions).log2() - log2_e,
            // The false witness probability is B/(|E| − 1) for exceptional
            // count B; the − 1 is invisible at f64 precision.
            eps_deep_weights: deep_curve.log2() - log2_e,
            eps_folding: fold_max.log2() - log2_e,
            eps_queries: self.num_queries * (agreement / n).log2(),
            eps_last_round: (self.last_fri_domain_len - 1.0).log2() - log2_e,
            eps_folding_sum: fold_sum.log2() - log2_e,
            eps_extractor: (l * n).log2() - log2_e,
            num_folding_rounds: self.num_folding_rounds,
        }
    }

    /// Dao–Kominers–Thaler, Theorem 5.12, plus the Johnson bound.
    fn proven(&self, eta: f64) -> Option<Bounds> {
        let n = self.fri_domain_len;
        let rho_minus = (self.code_dim() - 1.0) / n;
        let agreement = ((rho_minus.sqrt() + eta) * n).ceil();
        let rate = self.code_dim() / n;
        let exceptional = |m: f64, k: f64| {
            // The described FRI neglects the rounding of the radius on D_r and
            // uses η on every domain. The implemented FRI uses the slack of
            // the agreement fraction A/|D| over the code with k coefficients.
            let (rho_minus, eta) = match self.fri_variant {
                FriVariant::Described => ((rate * m - 1.0) / m, eta),
                FriVariant::Implemented => {
                    let rho_minus = (k - 1.0) / m;
                    (rho_minus, agreement / n - rho_minus.sqrt())
                }
            };
            let theta = (rho_minus.sqrt() / (2.0 * eta)).ceil().max(3.0) + 0.5;
            8.0 / 3.0 * m * theta.powi(3) / rho_minus
        };

        // list size for polynomials of degree at most the code's dimension
        let list_denominator = agreement * agreement - n * self.code_dim();
        if list_denominator <= 0.0 {
            return None;
        }
        let list_size = n * (agreement - self.code_dim()) / list_denominator;
        // Dao–Kominers–Thaler state only the case of a line. The factor d is
        // the one BCIKS20, Theorem 1.5 proves for its own bound.
        let deep_curve = self.deep_curve_degrees * exceptional(n, self.code_dim());
        Some(self.bounds(eta, list_size, exceptional, deep_curve, agreement))
    }

    /// The conjecture of section “Conjectured Regime” of `soundness.md`.
    fn conjectured(&self, eta: f64) -> Option<Bounds> {
        let rate = self.code_dim() / self.fri_domain_len;
        let eta_elias = 1.0 - rate - elias_radius(rate, self.log2_field);
        if eta < eta_elias {
            return None;
        }
        let n = self.fri_domain_len;
        // A code with k coefficients at the same radius 1 − ρ − η has rate
        // k/m and slack η + ρ − k/m.
        let exceptional = |m: f64, k: f64| self.form.exceptional(m, eta + rate - k / m, k / m);
        let list_size = exceptional(n, rate * n) / n;
        let agreement = (rate + eta) * self.fri_domain_len;
        let deep_curve = self
            .form
            .exceptional_curve(self.deep_curve_degrees, n, eta, rate);
        Some(self.bounds(eta, list_size, exceptional, deep_curve, agreement))
    }

    /// Minimize the soundness error of the IOP over η ∈ {2^(−j/50)}.
    fn optimal(&self, regime: Regime) -> Bounds {
        (50..1500)
            .map(|j| (-f64::from(j) / 50.0).exp2())
            .filter_map(|eta| match regime {
                Regime::Proven => self.proven(eta),
                Regime::Conjectured => self.conjectured(eta),
            })
            .reduce(|best, b| {
                if b.eps_iop() < best.eps_iop() {
                    b
                } else {
                    best
                }
            })
            .unwrap()
    }
}

/// The parameters of a STIR instance that the chapter on STIR soundness uses.
#[derive(Debug, Clone)]
struct StirParams {
    /// The folding factor k.
    folding_factor: f64,
    /// |L_0| = |D|
    initial_domain_len: f64,
    /// d_0 = ρ|D|, the number of coefficients the initial word is tested for.
    initial_degree: f64,
    /// (t_{i−1}, s_i) for the full rounds i = 1, …, M.
    rounds: Vec<(f64, f64)>,
    /// t_M
    final_queries: f64,
    /// For each rate ρ of a code of the protocol, the minimal slack
    /// 1 − ρ − r_E(ρ) that the conjectured regime allows.
    min_slack: Vec<(f64, f64)>,
}

/// The terms of the chapter on STIR soundness, for one regime and one trace
/// length, as log₂.
#[derive(Debug, Clone, Copy)]
struct StirBounds {
    outer: Bounds,
    eps_first_fold: f64,
    eps_out: f64,
    eps_shift: f64,
    eps_shift_queries: f64,
    eps_degree_correction: f64,
    eps_shift_fold: f64,
    eps_first_queries: f64,
    eps_final: f64,
    eps_rbr: f64,
    eps_iop: f64,
    num_rounds: f64,
    log2_eta_rounds: f64,
}

impl StirParams {
    fn new(
        folding_factor: f64,
        initial_domain_len: f64,
        initial_degree: f64,
        rounds: Vec<(f64, f64)>,
        final_queries: f64,
        log2_field: f64,
    ) -> Self {
        // the rate of the code of v_i and f_i, for every round i
        let rates = (0..=rounds.len() as i32)
            .map(|i| initial_degree / initial_domain_len * (2.0 / folding_factor).powi(i))
            .collect_vec();
        let min_slack = rates
            .into_iter()
            .map(|rate| (rate, 1.0 - rate - elias_radius(rate, log2_field)))
            .collect();
        Self {
            folding_factor,
            initial_domain_len,
            initial_degree,
            rounds,
            final_queries,
            min_slack,
        }
    }

    fn min_slack(&self, rate: f64) -> f64 {
        self.min_slack
            .iter()
            .find(|(r, _)| (r - rate).abs() <= 1e-12 * rate)
            .map(|&(_, slack)| slack)
            .expect("rate must be one of the protocol's rates")
    }

    /// The error `err⋆(d, ρ, δ, m)` of [STIR, Theorem 4.1], over 𝔼, as a
    /// probability.
    fn err_star_proven(log2_ext_field: f64, d: f64, rate: f64, delta: f64, m: f64) -> f64 {
        let q = log2_ext_field.exp2();
        if delta <= (1.0 - rate) / 2.0 {
            (m - 1.0) * d / (rate * q)
        } else {
            let gap = (1.0 - rate.sqrt() - delta).min(rate.sqrt() / 20.0);
            (m - 1.0) * d * d / (q * (2.0 * gap).powi(7))
        }
    }

    /// The terms of the chapter for slack η, given the outer bounds at η and
    /// the radius δ_0 of the initial word, and slack η'_i of every full round
    /// i = 1, …, M, as `eta_rounds[i - 1]`. If `log` is given, it receives
    /// one line with the terms of each full round and one with the totals.
    #[expect(
        clippy::too_many_arguments,
        reason = "the optional log of the per-round terms is the eighth"
    )]
    fn bounds(
        &self,
        params: &Params,
        regime: Regime,
        outer: Bounds,
        eta: f64,
        eta_rounds: &[f64],
        theorem_4_1: bool,
        mut log: Option<&mut Vec<String>>,
    ) -> Option<StirBounds> {
        let log2_e = params.log2_ext_field();
        let q = log2_e.exp2();
        let k = self.folding_factor;
        let n0 = self.initial_domain_len;
        let d0 = self.initial_degree;
        let rate = d0 / n0;
        let delta0 = match regime {
            Regime::Proven => {
                let rho_minus = (d0 - 1.0) / n0;
                1.0 - ((rho_minus.sqrt() + eta) * n0).ceil() / n0
            }
            Regime::Conjectured => 1.0 - rate - eta,
        };

        // The exceptional count for lines of the code of length m with c
        // coefficients at radius δ.
        let line_count = |m: f64, c: f64, delta: f64| -> Option<f64> {
            match regime {
                Regime::Proven => {
                    let rho_minus = (c - 1.0) / m;
                    let eta_code = (1.0 - delta) - rho_minus.sqrt();
                    if eta_code <= 0.0 {
                        return None;
                    }
                    let theta = (rho_minus.sqrt() / (2.0 * eta_code)).ceil().max(3.0) + 0.5;
                    Some(8.0 / 3.0 * m * theta.powi(3) / rho_minus)
                }
                Regime::Conjectured => {
                    let code_rate = c / m;
                    let eta_code = 1.0 - code_rate - delta;
                    if eta_code < self.min_slack(code_rate) {
                        return None;
                    }
                    Some(params.form.exceptional(m, eta_code, code_rate))
                }
            }
        };
        // `err⋆(d, ρ, δ, m)` for the code of length `len` with `d` coefficients.
        let err_star = |len: f64, d: f64, delta: f64, m: f64| -> Option<f64> {
            if theorem_4_1 && regime == Regime::Proven {
                Some(Self::err_star_proven(log2_e, d, d / len, delta, m))
            } else {
                Some((m - 1.0) * line_count(len, d, delta)? / (q - 1.0))
            }
        };

        // first fold, under the assumption of mutual correlated agreement for
        // curves of degree k − 1
        let first_fold = (k - 1.0) * line_count(n0 / k, d0 / k, delta0)? / (q - 1.0);

        let outer_terms = [
            outer.eps_extractor,
            outer.eps_challenges,
            outer.eps_quotient_weights,
            outer.eps_ood_point,
            outer.eps_deep_weights,
        ];
        let mut per_round = vec![first_fold.log2()];
        per_round.extend(&outer_terms[1..]);
        let mut sum = first_fold;
        let (mut out_max, mut shift_max) = (f64::MIN, f64::MIN);
        let (mut queries_max, mut degcor_max, mut fold_max) = (f64::MIN, f64::MIN, f64::MIN);
        let mut prev_delta = delta0;
        let mut first_queries = None;
        let (mut n, mut d) = (n0, d0);
        for (&(t_prev, s), &eta_rounds) in self.rounds.iter().zip_eq(eta_rounds) {
            let prev_n = n;
            n /= 2.0;
            d /= k;
            let rate_i = d / n;
            let (delta, list_size) = match regime {
                Regime::Proven => {
                    let delta = 1.0 - rate_i.sqrt() - eta_rounds;
                    (delta, 1.0 / (2.0 * eta_rounds * rate_i.sqrt()))
                }
                Regime::Conjectured => {
                    if eta_rounds < self.min_slack(rate_i) {
                        return None;
                    }
                    let list = params.form.exceptional(n, eta_rounds, rate_i) / n;
                    (1.0 - rate_i - eta_rounds, list)
                }
            };
            if delta <= 0.0 || delta >= 1.0 - rate_i - 1.0 / n {
                return None;
            }

            let collision = list_size * (list_size - 1.0) / 2.0 * (d / (q - n)).powf(s);
            let bad_sample = (s * (n + prev_n / k) + s * s) / q;
            let out = collision + bad_sample;

            let queries = (1.0 - prev_delta).powf(t_prev);
            first_queries.get_or_insert(queries.log2());
            let degree_correction = err_star(n, d, delta, t_prev + s + 1.0)?;
            let fold = err_star(n / k, d / k, delta, k)?;
            let shift = queries + degree_correction + fold;

            queries_max = queries_max.max(queries.log2());
            degcor_max = degcor_max.max(degree_correction.log2());
            fold_max = fold_max.max(fold.log2());
            out_max = out_max.max(out.log2());
            shift_max = shift_max.max(shift.log2());
            if let Some(log) = log.as_deref_mut() {
                log.push(format!(
                    "round {}: log2 η' = {:.2}, out = {:.2}, shift = {:.2} + {:.2} + {:.2} \
                     (queries + degree correction + fold), out + shift = {:.2}",
                    (per_round.len() - 3) / 2,
                    eta_rounds.log2(),
                    out.log2(),
                    queries.log2(),
                    degree_correction.log2(),
                    fold.log2(),
                    (out + shift).log2(),
                ));
            }
            per_round.extend([out.log2(), shift.log2()]);
            sum += out + shift;
            prev_delta = delta;
        }
        let final_queries = (1.0 - prev_delta).powf(self.final_queries);
        per_round.push(final_queries.log2());
        sum += final_queries;

        let outer_sum = outer_terms.into_iter().map(f64::exp2).sum::<f64>();
        if let Some(log) = log {
            log.push(format!(
                "first fold = {:.2}, final = {:.2}, outer = {outer_terms:.2?}, \
                 sum of rounds 1 to M = {:.2}, eps_iop = {:.2}",
                first_fold.log2(),
                final_queries.log2(),
                (sum - first_fold - final_queries).log2(),
                (sum + outer_sum).log2(),
            ));
        }

        Some(StirBounds {
            outer,
            eps_first_fold: first_fold.log2(),
            eps_out: out_max,
            eps_shift: shift_max,
            eps_shift_queries: queries_max,
            eps_degree_correction: degcor_max,
            eps_shift_fold: fold_max,
            eps_first_queries: first_queries.unwrap_or(f64::MIN),
            eps_final: final_queries.log2(),
            eps_rbr: per_round.into_iter().fold(f64::MIN, f64::max),
            eps_iop: (sum + outer_sum).log2(),
            num_rounds: self.rounds.len() as f64,
            log2_eta_rounds: eta_rounds.first().map_or(f64::NAN, |eta| eta.log2()),
        })
    }

    /// Minimize the knowledge error of the IOP over η, η'_1, …, η'_M ∈
    /// {2^(−j/50)}, for j a multiple of 5.
    ///
    /// For fixed η, the knowledge error is a sum with one part per full round
    /// i that depends on η'_i alone: the out-of-domain and folding terms of
    /// round i, and the query term at radius δ_i of the next round. So η'_i is
    /// optimized for each round in turn, from the best common value of all
    /// rounds, which keeps every round's constraints satisfied.
    fn optimal(&self, params: &Params, regime: Regime, theorem_4_1: bool) -> StirBounds {
        self.optimal_logged(params, regime, theorem_4_1).0
    }

    /// [`Self::optimal`], with a log of the search for the chosen η: for each
    /// round, the candidates η'_i whose computed log₂ ε_IOP is within 10⁻¹²
    /// of the smallest, printed in full, then the terms of every round.
    fn optimal_logged(
        &self,
        params: &Params,
        regime: Regime,
        theorem_4_1: bool,
    ) -> (StirBounds, Vec<String>) {
        let grid = || (50..1500).step_by(5).map(|j| (-f64::from(j) / 50.0).exp2());
        let best = |candidates: Vec<(f64, StirBounds)>| {
            candidates.into_iter().reduce(|best, c| {
                if c.1.eps_iop < best.1.eps_iop {
                    c
                } else {
                    best
                }
            })
        };
        let num_rounds = self.rounds.len();
        grid()
            .filter_map(|eta| {
                let outer = match regime {
                    Regime::Proven => params.proven(eta)?,
                    Regime::Conjectured => params.conjectured(eta)?,
                };
                let bounds = |eta_rounds: &[f64]| {
                    self.bounds(params, regime, outer, eta, eta_rounds, theorem_4_1, None)
                };
                let common = grid()
                    .filter_map(|e| Some((e, bounds(&vec![e; num_rounds])?)))
                    .collect_vec();
                let (common, mut result) = best(common)?;
                let mut log = vec![format!(
                    "log2 η = {:.2}, common log2 η' = {:.2}",
                    eta.log2(),
                    common.log2()
                )];
                let mut eta_rounds = vec![common; num_rounds];
                for i in 0..num_rounds {
                    let candidates = grid()
                        .filter_map(|e| {
                            let mut trial = eta_rounds.clone();
                            trial[i] = e;
                            Some((e, bounds(&trial)?))
                        })
                        .collect_vec();
                    let Some((e, b)) = best(candidates.clone()) else {
                        continue;
                    };
                    let near = candidates
                        .iter()
                        .filter(|(_, c)| c.eps_iop - b.eps_iop <= 1e-12)
                        .map(|(e, c)| format!("{:.2}: {:?}", e.log2(), c.eps_iop))
                        .join(", ");
                    log.push(format!(
                        "round {}: chose log2 η' = {:.2}; log2 η' and computed log2 ε_IOP: {near}",
                        i + 1,
                        e.log2()
                    ));
                    eta_rounds[i] = e;
                    result = b;
                }
                self.bounds(
                    params,
                    regime,
                    outer,
                    eta,
                    &eta_rounds,
                    theorem_4_1,
                    Some(&mut log),
                );
                Some((result, log))
            })
            .reduce(|best, b| {
                if b.0.eps_iop < best.0.eps_iop {
                    b
                } else {
                    best
                }
            })
            .unwrap()
    }
}

/// The parameters that do not depend on the trace length, from the constants
/// table of the chapter on Soundness. The other fields are 0.
fn base_params(constants: &HashMap<String, Row>) -> Params {
    let c = |key| constant(constants, key);
    // Round 4 batches along three curves, one per indeterminate: γ over the
    // DEEP points, μ over the trace columns, and ν over the k + 1 randomized
    // quotient segments. A curve's degree is its largest exponent: one less
    // than the number of objects for γ and ν, and the largest exponent of a
    // column's weight for μ, as the leaf layout leaves some exponents unused.
    let deep_curve_degrees = (c("num_deep_codeword_components") - 1.0)
        + c("max_column_weight_exponent")
        + c("num_quotient_segments");
    Params {
        log2_field: (BFieldElement::P as f64).log2(),
        num_queries: c("num_queries"),
        num_segments: c("num_quotient_segments"),
        trace_len: 0.0,
        randomized_trace_len: 0.0,
        fri_domain_len: 0.0,
        last_fri_domain_len: 0.0,
        num_folding_rounds: 0.0,
        max_link_terms_per_row: 2.0 * (c("num_cascade_clients") + 1.0),
        num_constraints: c("num_constraints"),
        deep_curve_degrees,
        form: Form { c2: c("c2") },
        fri_variant: FriVariant::Described,
    }
}

/// The STIR instance of `Stark::default()` for traces of length
/// 2^`log2_trace_len`, and the parameters of the chapter on STIR soundness
/// for it, with the length-independent ones from `base`.
fn stir_chapter_params(stark: &Stark, log2_trace_len: u32, base: &Params) -> (StirParams, Params) {
    let stir = stark.stir(1 << log2_trace_len).unwrap();
    let (folding_factor, rounds, final_queries, _) = stir.soundness_parameters();
    let initial_domain_len = stir.initial_domain().len() as f64;
    let expansion_factor = f64::from(1_u32 << stark.log2_ldt_expansion_factor);
    let stir_params = StirParams::new(
        folding_factor as f64,
        initial_domain_len,
        initial_domain_len / expansion_factor,
        rounds
            .into_iter()
            .map(|(t, s)| (t as f64, s as f64))
            .collect(),
        final_queries as f64,
        base.log2_field,
    );
    let randomized_trace_len =
        Stark::randomized_trace_len(1 << log2_trace_len, Stark::num_trace_randomizers(&stir));
    let params = Params {
        num_queries: 0.0,
        num_segments: base.num_segments,
        trace_len: (randomized_trace_len / 2) as f64,
        randomized_trace_len: stir_params.initial_degree,
        fri_domain_len: initial_domain_len,
        last_fri_domain_len: 1.0,
        num_folding_rounds: 0.0,
        fri_variant: FriVariant::Described,
        ..*base
    };
    (stir_params, params)
}

/// Prints the search of `StirParams::optimal` and the terms of every round,
/// at N = 2^28 in the conjectured regime, for the factor 3 + 485 + 4 = 492 of
/// ε_μνγ and for the factor 3 + 481 + 4 = 488 that n_main + n_aux − 1 in place
/// of the curve degree P_aux + L_main − 1 would give. The chapter on STIR
/// soundness quotes this output.
///
/// `cargo test --release -p triton-vm --lib -- stir_search_at_max_length --ignored --nocapture`
#[test]
#[ignore = "prints the data the chapter on STIR soundness quotes"]
fn stir_search_at_max_length() {
    let spec = std::fs::read_to_string(Path::new(SPEC_PATH)).unwrap();
    let constants = read_table(&spec, CONSTANTS_MARKERS);
    let c = |key| constant(&constants, key);
    let base = base_params(&constants);
    let unused_exponents =
        c("max_column_weight_exponent") - (c("num_main_columns") + c("num_aux_columns") - 1.0);
    for deep_curve_degrees in [
        base.deep_curve_degrees,
        base.deep_curve_degrees - unused_exponents,
    ] {
        let base = Params {
            deep_curve_degrees,
            ..base
        };
        let (stir_params, params) =
            stir_chapter_params(&Stark::default(), MAX_LOG2_PADDED_HEIGHT, &base);
        let (_, log) = stir_params.optimal_logged(&params, Regime::Conjectured, false);
        println!("factor {deep_curve_degrees}:");
        for line in log {
            println!("  {line}");
        }
    }
}

fn constant(constants: &HashMap<String, Row>, key: &str) -> f64 {
    let row = constants
        .get(key)
        .unwrap_or_else(|| panic!("constant `{key}` must be listed"));
    assert_eq!(1, row.len(), "constant `{key}` must have exactly one value");
    row[0].0
}

// Don't `#[macro_rules_attr::apply(test)]`:
// `wasm32-unknown-unknown` doesn't support opening files.
#[test]
fn soundness_chapter_agrees_with_code() {
    let spec = std::fs::read_to_string(Path::new(SPEC_PATH)).unwrap();
    let constants = read_table(&spec, CONSTANTS_MARKERS);
    let results = read_table(&spec, RESULTS_MARKERS);
    let c = |key| constant(&constants, key);

    // constants that are taken from the code
    let stark = Stark::default();
    let num_cascade_clients = HashAuxColumn::iter()
        .filter(|col| {
            let name = col.to_string();
            name.starts_with("CascadeState") && name.ends_with("ClientLogDerivative")
        })
        .count();
    let tip5_capacity = tip5::STATE_SIZE - tip5::RATE;
    let max_fri = stark.fri(1 << MAX_LOG2_PADDED_HEIGHT).unwrap();
    let last_fri_domain_len = max_fri.initial_domain().len() >> max_fri.num_rounds();
    let max_stir = stark.stir(1 << MAX_LOG2_PADDED_HEIGHT).unwrap();
    // The chapter on STIR soundness uses that STIR's first round makes as many
    // queries as FRI.
    let stir_first_queries = max_stir.soundness_parameters().1[0].0;
    assert_eq!(max_fri.num_first_round_queries(), stir_first_queries);

    let from_code = [
        ("p", BFieldElement::P as f64),
        ("security_level", stark.security_level as f64),
        ("extension_degree", x_field_element::EXTENSION_DEGREE as f64),
        ("num_queries", max_fri.num_first_round_queries() as f64),
        (
            "fri_expansion_factor",
            (1_usize << stark.log2_ldt_expansion_factor) as f64,
        ),
        (
            "num_trace_randomizers",
            Stark::num_trace_randomizers(&max_fri) as f64,
        ),
        ("num_quotient_segments", NUM_QUOTIENT_SEGMENTS as f64),
        ("air_fan_in", AIR_FAN_IN as f64),
        ("constraint_degree", air::TARGET_DEGREE as f64),
        ("num_constraints", MasterAuxTable::NUM_CONSTRAINTS as f64),
        ("num_cascade_clients", num_cascade_clients as f64),
        ("num_main_columns", MasterMainTable::NUM_COLUMNS as f64),
        ("num_aux_columns", MasterAuxTable::NUM_COLUMNS as f64),
        (
            "max_column_weight_exponent",
            (MAIN_WEIGHT_SHIFT + MAIN_LEAF_WORDS - 1) as f64,
        ),
        (
            "num_deep_codeword_components",
            NUM_DEEP_CODEWORD_COMPONENTS as f64,
        ),
        ("max_log2_padded_height", f64::from(MAX_LOG2_PADDED_HEIGHT)),
        ("last_fri_domain_len", last_fri_domain_len as f64),
        (
            "stir_folding_factor",
            max_stir.soundness_parameters().0 as f64,
        ),
        ("tip5_digest_len", Digest::LEN as f64),
        ("tip5_capacity", tip5_capacity as f64),
    ];
    for (key, value) in from_code {
        assert_eq!(value, c(key), "constant `{key}` disagrees with the code");
    }

    // The quotient-equation degree bound uses that the number of quotient
    // segments equals the constraint degree. The chapter states this.
    assert_eq!(NUM_QUOTIENT_SEGMENTS as isize, air::TARGET_DEGREE);

    // The conjecture's constant, fitted to the published attack: the smallest
    // value, rounded up to two decimals, whose threshold the attack's number of
    // bad challenges does not exceed.
    let attack_radius = c("attack_unsafe_index") / c("attack_domain_len");
    let attack_eta = 1.0 - c("attack_rate") - attack_radius;
    let attack_log2_n = c("attack_domain_len").log2();
    let attack_log2_bad = c("attack_log2_bad_challenges");
    let fitted_c2 =
        ceil2((attack_log2_bad - attack_log2_n) * attack_eta / binary_entropy(c("attack_rate")));
    assert_eq!(fitted_c2, c("c2"), "c₂ must be fitted to the attack");
    let Params {
        log2_field,
        max_link_terms_per_row,
        num_constraints,
        deep_curve_degrees,
        form,
        ..
    } = base_params(&constants);

    let mut computed: HashMap<&str, Vec<f64>> = HashMap::new();
    let mut computed_fri: HashMap<&str, Vec<f64>> = HashMap::new();
    for log2_trace_len in LOG2_TRACE_LENGTHS {
        let fri = stark.fri(1 << log2_trace_len).unwrap();
        let randomized_trace_len =
            Stark::randomized_trace_len(1 << log2_trace_len, Stark::num_trace_randomizers(&fri));
        let params = Params {
            log2_field,
            num_queries: c("num_queries"),
            num_segments: c("num_quotient_segments"),
            trace_len: (randomized_trace_len / 2) as f64,
            randomized_trace_len: randomized_trace_len as f64,
            fri_domain_len: fri.initial_domain().len() as f64,
            last_fri_domain_len: (fri.initial_domain().len() >> fri.num_rounds()) as f64,
            num_folding_rounds: fri.num_rounds() as f64,
            max_link_terms_per_row,
            num_constraints,
            deep_curve_degrees,
            form,
            fri_variant: FriVariant::Described,
        };
        let variants = [
            (FriVariant::Described, &mut computed),
            (FriVariant::Implemented, &mut computed_fri),
        ];
        for (fri_variant, computed) in variants {
            for regime in [Regime::Proven, Regime::Conjectured] {
                let b = Params {
                    fri_variant,
                    ..params
                }
                .optimal(regime);
                let entries = [
                    ("log2_eta", b.log2_eta),
                    ("log2_list_size", b.log2_list_size),
                    ("eps_challenges", b.eps_challenges),
                    ("eps_quotient_weights", b.eps_quotient_weights),
                    ("eps_ood_point", b.eps_ood_point),
                    ("eps_deep_weights", b.eps_deep_weights),
                    ("eps_folding", b.eps_folding),
                    ("eps_folding_sum", b.eps_folding_sum),
                    ("eps_extractor", b.eps_extractor),
                    ("eps_queries", b.eps_queries),
                    ("eps_last_round", b.eps_last_round),
                    ("eps_rbr", b.eps_rbr()),
                    ("eps_iop", b.eps_iop()),
                    ("num_folding_rounds", b.num_folding_rounds),
                ];
                for (key, value) in entries {
                    computed.entry(key).or_default().push(value);
                }
            }
        }
    }

    let mut computed_stir: HashMap<&str, Vec<f64>> = HashMap::new();
    for log2_trace_len in LOG2_TRACE_LENGTHS {
        let (stir_params, params) =
            stir_chapter_params(&stark, log2_trace_len, &base_params(&constants));
        for regime in [Regime::Proven, Regime::Conjectured] {
            let b = stir_params.optimal(&params, regime, false);
            let b_theorem_4_1 = stir_params.optimal(&params, regime, true);
            let entries = [
                ("num_rounds", b.num_rounds),
                ("log2_eta", b.outer.log2_eta),
                ("log2_eta_rounds", b.log2_eta_rounds),
                ("log2_list_size", b.outer.log2_list_size),
                ("eps_challenges", b.outer.eps_challenges),
                ("eps_quotient_weights", b.outer.eps_quotient_weights),
                ("eps_ood_point", b.outer.eps_ood_point),
                ("eps_deep_weights", b.outer.eps_deep_weights),
                ("eps_extractor", b.outer.eps_extractor),
                ("eps_first_fold", b.eps_first_fold),
                ("eps_out", b.eps_out),
                ("eps_first_queries", b.eps_first_queries),
                ("eps_shift", b.eps_shift),
                ("eps_shift_queries", b.eps_shift_queries),
                ("eps_degree_correction", b.eps_degree_correction),
                ("eps_shift_fold", b.eps_shift_fold),
                ("eps_final", b.eps_final),
                ("eps_rbr", b.eps_rbr),
                ("eps_iop", b.eps_iop),
                ("eps_iop_theorem_4_1", b_theorem_4_1.eps_iop),
            ];
            for (key, value) in entries {
                computed_stir.entry(key).or_default().push(value);
            }
        }
    }

    assert_results_agree(&results, &computed);
    let fri_spec = std::fs::read_to_string(Path::new(FRI_SPEC_PATH)).unwrap();
    assert_results_agree(&read_table(&fri_spec, FRI_RESULTS_MARKERS), &computed_fri);
    let stir_spec = std::fs::read_to_string(Path::new(STIR_SPEC_PATH)).unwrap();
    assert_results_agree(
        &read_table(&stir_spec, STIR_RESULTS_MARKERS),
        &computed_stir,
    );
}

fn assert_results_agree(results: &HashMap<String, Row>, computed: &HashMap<&str, Vec<f64>>) {
    let report = computed
        .iter()
        .sorted_by_key(|(k, _)| *k)
        .map(|(k, v)| format!("{k}: {}", v.iter().map(|x| format!("{x:.3}")).join(" | ")))
        .join("\n");
    for (key, values) in computed {
        let row = results
            .get(*key)
            .unwrap_or_else(|| panic!("result `{key}` must be listed\n{report}"));
        assert_eq!(
            values.len(),
            row.len(),
            "result `{key}`: wrong number of columns"
        );
        for (&value, &(doc_value, decimals)) in values.iter().zip(row) {
            let tolerance = 0.5 * 10_f64.powi(-(decimals as i32)) + 1e-9;
            assert!(
                (value - doc_value).abs() <= tolerance,
                "result `{key}`: chapter says {doc_value}, computed {value}\n{report}"
            );
        }
    }
}
