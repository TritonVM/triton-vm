//! Evaluation obligations: statements about committed Reed-Solomon codewords
//! that a program writes with instruction `write_pcs`, and that the proof of
//! the program decides.
//!
//! An [`Obligation`] states that the functions under a Merkle root, on a coset
//! `L` of a subgroup of order a power of 2, are close, on a common set of
//! points, to the evaluations of polynomials of degree less than a bound `d`
//! that take prescribed values at prescribed points. No AIR applies to it.

use arbitrary::Arbitrary;
use get_size2::GetSize;
use itertools::Itertools;
use num_traits::ConstOne;
use num_traits::ConstZero;
use rayon::prelude::*;
use serde::Deserialize;
use serde::Serialize;
use twenty_first::math::traits::ModPowU64;
use twenty_first::prelude::*;

use crate::arithmetic_domain::ArithmeticDomain;
use crate::low_degree_test::stir::Stir;

/// The largest base-2 logarithm of the length of an obligation's domain. The
/// node indices of a Merkle tree over the domain are then less than `2^32`,
/// as the instruction `merkle_step` of the recursive verifier requires.
pub const MAX_LOG2_DOMAIN_LENGTH: u32 = 31;

/// The largest number of obligations of a claim that a proof decides. The
/// recursive verifier keeps the state of each obligation in a table of fixed
/// size.
pub const MAX_NUM_OBLIGATIONS: usize = 1 << 16;

/// A bound on the number of words of every proof item of an obligation: the
/// recursive verifier reads items of fewer words only.
pub const MAX_OBLIGATION_ITEM_LEN: usize = 1 << 22;

/// A bound on the number of words of all proof items of the obligations of a
/// claim together. With the items of a proof without obligations, fewer than
/// 2^20 words for every padded height, it keeps a proof below the 2^26 words
/// that the recursive verifier reads.
pub const MAX_OBLIGATIONS_PROOF_LEN: usize = 1 << 25;

/// A bound on the number of words of the proof items of an obligation of
/// width `c`: rows and authentication structures of `t` queries into a domain
/// of length `2^log2_len`, `s` out-of-domain values, and, for every word on
/// `D` of length `2^log2_ldt_len`, its rows and authentication structures of
/// the `t0` queries of the low-degree test. Every item header has fewer than 6
/// words. The bound adds `9m` words for the `m` points, which the recursive
/// verifier stores, with their barycentric weights, in a region of memory that
/// these bounds keep within its page.
pub fn obligation_proof_len(
    c: usize,
    m: usize,
    t: usize,
    s: usize,
    log2_len: usize,
    t0: usize,
    log2_ldt_len: usize,
) -> usize {
    let rows = 3 * c * (t + t0) + 3 * (s + t0);
    let digests = Digest::LEN * (t * log2_len + 2 * t0 * log2_ldt_len + 1);
    rows + digests + 6 * 6 + 9 * m
}

/// An evaluation obligation.
///
/// It states that the tuple `u = (u_0, …, u_{c-1})` of functions `L → 𝔼`
/// committed under [`root`][root] is close to the evaluations of polynomials
/// `P_0, …, P_{c-1}` of degree less than [`degree_bound`][d] with
/// `P_l(x_i) = v_{i,l}`, where `c` is the [`width`][c], `x_i` the `i`-th of
/// the [`points`][x], and `v_{i,l}` entry `i·c + l` of the [`values`][v].
/// The domain `L` is the coset of the subgroup of order
/// `2^log2_domain_length` with offset [`domain_offset`][o]. Leaf `r` of the
/// Merkle tree is the hash of the row `u(o · ω^r)`, see [`Obligation::leaf`].
///
/// [root]: Self::root
/// [d]: Self::degree_bound
/// [c]: Self::width
/// [x]: Self::points
/// [v]: Self::values
/// [o]: Self::domain_offset
#[derive(
    Debug, Clone, Eq, PartialEq, Hash, Serialize, Deserialize, GetSize, BFieldCodec, Arbitrary,
)]
pub struct Obligation {
    pub root: Digest,
    pub domain_offset: BFieldElement,
    pub log2_domain_length: u32,
    pub degree_bound: u32,
    pub width: u32,
    pub points: Vec<XFieldElement>,
    pub values: Vec<XFieldElement>,
}

impl Obligation {
    /// The domain `L` of the obligation.
    pub fn domain(&self) -> Option<ArithmeticDomain> {
        if self.log2_domain_length > MAX_LOG2_DOMAIN_LENGTH {
            return None;
        }
        let domain = ArithmeticDomain::of_length(1 << self.log2_domain_length).ok()?;
        Some(domain.with_offset(self.domain_offset))
    }

    /// Whether the obligation is well formed: its domain exists and does not
    /// contain 0, the degree bound `d` satisfies `d ≤ |L|/2`, the number `m`
    /// of points satisfies `1 ≤ m ≤ d - 2`, the points are distinct and lie
    /// outside `L`, and there are `c·m` values for a width `c ≥ 1`. With
    /// `m ≤ d - 2`, the code of the quotients is not the code of constants,
    /// for which the soundness bound of the columns' combination is not
    /// defined.
    pub fn is_well_formed(&self) -> bool {
        self.is_well_formed_apart_from_repeated_points() && self.has_distinct_points()
    }

    /// Whether the points are distinct.
    pub fn has_distinct_points(&self) -> bool {
        self.points.iter().all_unique()
    }

    /// Whether the obligation is [well formed](Self::is_well_formed) if its
    /// points are distinct. The verifiers check this first and the
    /// distinctness of the points later, where the recursive verifier computes
    /// the barycentric weights, which takes quadratic time.
    pub fn is_well_formed_apart_from_repeated_points(&self) -> bool {
        let Some(domain) = self.domain() else {
            return false;
        };
        let d = self.degree_bound as usize;
        let m = self.points.len();
        let len = domain.len();
        let offset_power = self.domain_offset.mod_pow(len as u64);
        self.domain_offset != BFieldElement::new(0)
            && d <= len / 2
            && m >= 1
            && m + 2 <= d
            && self.width >= 1
            && self.values.len() == self.width as usize * m
            && self
                .points
                .iter()
                .all(|&x| x.mod_pow_u64(len as u64) != offset_power.lift())
    }

    /// The values `v_{i,l}` of column `l`, for all points `x_i`.
    fn column_values(&self, l: usize) -> Vec<XFieldElement> {
        self.values
            .iter()
            .skip(l)
            .step_by(self.width as usize)
            .copied()
            .collect()
    }

    /// The obligation stream that a list of obligations corresponds to: the
    /// encoding of the list without its first element, the number of
    /// obligations. It is the concatenation of the obligations' encodings,
    /// each preceded by its length, and the empty list gives the empty stream.
    pub fn stream(obligations: &[Self]) -> Vec<BFieldElement> {
        obligations.to_vec().encode()[1..].to_vec()
    }

    /// Split an obligation stream into the obligations it encodes, or `None` if
    /// it encodes none.
    pub fn decode_stream(mut stream: &[BFieldElement]) -> Option<Vec<Self>> {
        let mut obligations = vec![];
        while let Some((len, rest)) = stream.split_first() {
            let len = usize::try_from(len.value()).ok()?;
            let encoding = rest.get(..len)?;
            obligations.push(*Self::decode(encoding).ok()?);
            stream = &rest[len..];
        }
        Some(obligations)
    }

    /// Whether the proof batches the obligation directly into the DEEP word,
    /// without a round of its own: its domain is as long as `ldt_domain`, so
    /// that [relabeling](Self::relabeled) puts it on `ldt_domain`, and the
    /// degree of its quotient is below `degree_bound`, the degree bound of the
    /// DEEP word.
    pub fn is_direct(&self, ldt_domain: ArithmeticDomain, degree_bound: usize) -> bool {
        let quotient_degree_bound = self.degree_bound as usize - self.points.len();
        1_usize.checked_shl(self.log2_domain_length) == Some(ldt_domain.len())
            && quotient_degree_bound <= degree_bound
    }

    /// The same obligation about the same committed codewords, read as
    /// codewords on the coset of the same subgroup with offset `offset`: the
    /// value at index `i` is a value at `offset·ω^i` instead of `o·ω^i`. With
    /// `ρ = offset/o`, the polynomial of a column becomes `P'(X) = P(X/ρ)`, so
    /// its value at `ρ·x` is the value of `P` at `x`, and its distance from the
    /// code is unchanged.
    #[must_use]
    pub fn relabeled(&self, offset: BFieldElement) -> Self {
        let rho = offset / self.domain_offset;
        Self {
            domain_offset: offset,
            points: self.points.iter().map(|&x| rho * x).collect(),
            ..self.clone()
        }
    }

    /// The leaf of the Merkle tree for the row `row`: the hash of the
    /// coefficients of its values, laid out as the leaf of a row of the
    /// auxiliary table, so that `x_absorb_horner3` hashes the leaf and
    /// evaluates `Σ_l τ^l·row[l]` at once; see [`merkle_leaf_layout`].
    ///
    /// [`merkle_leaf_layout`]: crate::table::master_table::merkle_leaf_layout
    pub fn leaf(row: &[XFieldElement]) -> Digest {
        crate::table::master_table::merkle_leaf(
            &row.iter().flat_map(|v| v.coefficients).collect_vec(),
        )
    }
}

/// The commitments of [`ObligationWitness::precommit`].
static PRECOMMITTED: std::sync::Mutex<Vec<(ObligationWitness, Rows, MerkleTree)>> =
    std::sync::Mutex::new(vec![]);

/// Row `i` of the codewords `columns`.
pub(crate) fn row(columns: &[Vec<XFieldElement>], i: usize) -> Vec<XFieldElement> {
    columns.iter().map(|c| c[i]).collect()
}

/// The rows of a committed tuple of words: stored codewords, or polynomials
/// that give a row when it is opened.
#[derive(Debug, Clone)]
pub(crate) enum Rows {
    Codewords(Vec<Vec<XFieldElement>>),
    Polynomials(Vec<Polynomial<'static, XFieldElement>>, ArithmeticDomain),
}

impl Rows {
    /// Row `i`: the values of the words at index `i` of their domain.
    pub(crate) fn row(&self, i: usize) -> Vec<XFieldElement> {
        match self {
            Self::Codewords(columns) => row(columns, i),
            Self::Polynomials(polynomials, domain) => {
                let x = domain.value(u32::try_from(i).unwrap());
                polynomials
                    .iter()
                    .map(|p| p.evaluate::<_, XFieldElement>(x))
                    .collect()
            }
        }
    }
}

/// A batch of obligations' quotients, as prover and verifier both compute it.
///
/// For each obligation `j` about the tuple `u_j`, the quotient
/// `q_j = Σ_l τ^l·(u_{j,l} - Ans_{j,l}) / Z_j` has degree less than `d_j - m_j`
/// if the obligation holds. Degree correction with randomness `ψ` raises the
/// bound to a common bound. The batch is the sum of the corrected quotients,
/// weighted with `θ, θ², …`.
#[derive(Debug, Clone)]
pub(crate) struct QuotientBatch {
    obligations: Vec<QuotientMember>,
    theta: XFieldElement,
    psi: XFieldElement,
    tau: XFieldElement,
    degree_bound: usize,
}

#[derive(Debug, Clone)]
struct QuotientMember {
    answers: Vec<Polynomial<'static, XFieldElement>>,
    zerofier: Polynomial<'static, XFieldElement>,
    num_correction_terms: u64,
}

impl QuotientBatch {
    pub(crate) fn new<'a>(
        obligations: impl IntoIterator<Item = &'a Obligation>,
        [theta, psi, tau]: [XFieldElement; 3],
        degree_bound: usize,
    ) -> Self {
        let obligations = obligations
            .into_iter()
            .map(|o| {
                let quotient_degree_bound = o.degree_bound as usize - o.points.len();
                QuotientMember {
                    answers: (0..o.width as usize)
                        .map(|l| Polynomial::lagrange_interpolate(&o.points, &o.column_values(l)))
                        .collect(),
                    zerofier: Polynomial::zerofier(&o.points),
                    num_correction_terms: (degree_bound - quotient_degree_bound) as u64,
                }
            })
            .collect();
        Self {
            obligations,
            theta,
            psi,
            tau,
            degree_bound,
        }
    }

    /// The widths of the batch's obligations, in their order.
    pub(crate) fn widths(&self) -> impl Iterator<Item = usize> + '_ {
        self.obligations.iter().map(|o| o.answers.len())
    }

    /// The polynomial of the batch, given the polynomials `P_{j,l}` of the
    /// obligations, column by column, in the order of the obligations.
    pub(crate) fn polynomial<'a>(
        &self,
        polynomials: impl IntoIterator<Item = &'a Vec<Polynomial<'static, XFieldElement>>>,
    ) -> Polynomial<'static, XFieldElement> {
        let mut weight = XFieldElement::ONE;
        let mut sum = Polynomial::new(vec![]);
        for (member, columns) in self.obligations.iter().zip(polynomials) {
            weight *= self.theta;
            let mut combination = Polynomial::new(vec![]);
            let mut tau_power = XFieldElement::ONE;
            for (answer, polynomial) in member.answers.iter().zip_eq(columns) {
                combination += (polynomial.clone() - answer.clone()).scalar_mul(tau_power);
                tau_power *= self.tau;
            }
            let (quotient, _) = combination.divide(&member.zerofier);
            let num_points = usize::try_from(member.num_correction_terms).unwrap();
            sum += Stir::degree_correct(&quotient, self.psi, num_points).scalar_mul(weight);
        }
        sum
    }

    /// The value of the batch at `x`, given the rows `u_j(x)` of the
    /// obligations, concatenated in the order of the obligations.
    pub(crate) fn value(
        &self,
        x: BFieldElement,
        function_values: &[XFieldElement],
    ) -> XFieldElement {
        debug_assert!(self.degree_bound > 0);
        let x = x.lift();
        let psi_x = self.psi * x;
        let mut weight = XFieldElement::ONE;
        let mut sum = XFieldElement::ZERO;
        let mut function_values = function_values.iter();
        for obligation in &self.obligations {
            weight *= self.theta;
            let mut combination = XFieldElement::ZERO;
            let mut tau_power = XFieldElement::ONE;
            for (answer, &u) in obligation.answers.iter().zip(&mut function_values) {
                combination += tau_power * (u - answer.evaluate_in_same_field(x));
                tau_power *= self.tau;
            }
            let quotient = combination / obligation.zerofier.evaluate_in_same_field(x);
            // Without correction terms, the sum is 1, and needs no inversion.
            let geometric_sum = if obligation.num_correction_terms == 0 {
                XFieldElement::ONE
            } else if psi_x == XFieldElement::ONE {
                XFieldElement::from(obligation.num_correction_terms + 1)
            } else {
                (XFieldElement::ONE - psi_x.mod_pow_u64(obligation.num_correction_terms + 1))
                    / (XFieldElement::ONE - psi_x)
            };
            sum += weight * geometric_sum * quotient;
        }
        sum
    }
}

/// What the prover needs for an [`Obligation`], in the
/// [`NonDeterminism`](crate::vm::NonDeterminism) of the program that writes
/// it: the coefficients of its polynomials, one list per column, its domain,
/// and its points.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize, Arbitrary)]
pub struct ObligationWitness {
    pub coefficients: Vec<Vec<XFieldElement>>,
    pub domain_offset: BFieldElement,
    pub log2_domain_length: u32,
    pub points: Vec<XFieldElement>,
}

impl ObligationWitness {
    /// The polynomials of the witness, one per column.
    pub fn polynomials(&self) -> Vec<Polynomial<'static, XFieldElement>> {
        self.coefficients
            .iter()
            .map(|c| Polynomial::new(c.clone()))
            .collect()
    }

    /// The domain of the witness, or `None` if it does not exist.
    pub fn domain(&self) -> Option<ArithmeticDomain> {
        if self.log2_domain_length > MAX_LOG2_DOMAIN_LENGTH {
            return None;
        }
        let domain = ArithmeticDomain::of_length(1 << self.log2_domain_length).ok()?;
        Some(domain.with_offset(self.domain_offset))
    }

    /// The codewords of the witness on its domain, one per column.
    pub fn codewords(&self) -> Option<Vec<Vec<XFieldElement>>> {
        let domain = self.domain()?;
        Some(
            self.polynomials()
                .iter()
                .map(|p| domain.par_evaluate(p))
                .collect(),
        )
    }

    /// The Merkle tree over the rows of the codewords `columns`, all of length
    /// `len`.
    pub fn merkle_tree(columns: &[Vec<XFieldElement>], len: usize) -> Option<MerkleTree> {
        let leaves: Vec<_> = (0..len)
            .into_par_iter()
            .map(|i| Obligation::leaf(&row(columns, i)))
            .collect();
        MerkleTree::par_new(&leaves).ok()
    }

    /// The Merkle tree over the rows of the codewords of `polynomials` on
    /// `domain`, without storing the codewords: `domain` is the union of the
    /// cosets `o·ω^r·⟨ω^R⟩`, `r < R`, each as long as the smallest power of
    /// two that is at least the number of coefficients, and the leaf of index
    /// `r + R·k` is the hash of row `k` on coset `r`. `None` if there are fewer
    /// cosets than threads, where evaluating coset by coset would forgo the
    /// parallelism of one evaluation on `domain`.
    // ponytail: the leaves are collected per coset and then interleaved; one
    // more copy of the leaves, 40 bytes per row, against storing the rows.
    fn merkle_tree_by_cosets(
        polynomials: &[Polynomial<'static, XFieldElement>],
        domain: ArithmeticDomain,
    ) -> Option<MerkleTree> {
        let num_coefficients = polynomials.iter().map(|p| p.coefficients().len()).max()?;
        let coset_len = num_coefficients.max(1).next_power_of_two();
        if coset_len > domain.len() {
            return None;
        }
        let num_cosets = domain.len() / coset_len;
        if num_cosets < rayon::current_num_threads() {
            return None;
        }
        let leaves_by_coset = (0..num_cosets)
            .into_par_iter()
            .map(|r| {
                let offset = domain.offset() * domain.generator().mod_pow(r as u64);
                let coset = ArithmeticDomain::of_length(coset_len)
                    .ok()?
                    .with_offset(offset);
                let columns = polynomials.iter().map(|p| coset.evaluate(p)).collect_vec();
                Some(
                    (0..coset_len)
                        .map(|k| Obligation::leaf(&row(&columns, k)))
                        .collect_vec(),
                )
            })
            .collect::<Option<Vec<_>>>()?;
        let leaves = (0..domain.len())
            .into_par_iter()
            .map(|i| leaves_by_coset[i % num_cosets][i / num_cosets])
            .collect::<Vec<_>>();
        drop(leaves_by_coset);
        MerkleTree::par_new(&leaves).ok()
    }

    /// The rows of the codewords and their Merkle tree.
    fn rows_and_tree(&self) -> Option<(Rows, MerkleTree)> {
        let domain = self.domain()?;
        let polynomials = self.polynomials();
        match Self::merkle_tree_by_cosets(&polynomials, domain) {
            Some(tree) => Some((Rows::Polynomials(polynomials, domain), tree)),
            None => {
                let codewords = self.codewords()?;
                let tree = Self::merkle_tree(&codewords, domain.len())?;
                Some((Rows::Codewords(codewords), tree))
            }
        }
    }

    /// Commit to the codewords of this witness before proving. The prover
    /// then takes this commitment, once, for an obligation whose witness has
    /// the same coefficients and domain, instead of computing it. This is for
    /// a witness that is a constant of the program, such as the fixed tuple of
    /// a PLONK proof, whose commitment can be computed once for all proofs.
    /// Returns `false` if the witness has no domain.
    // ponytail: a process-wide store, which the caller fills before proving;
    // pass the commitments to the prover if several provers share a process.
    pub fn precommit(&self) -> bool {
        let Some((rows, tree)) = self.rows_and_tree() else {
            return false;
        };
        PRECOMMITTED
            .lock()
            .unwrap()
            .push((self.clone(), rows, tree));
        true
    }

    /// The commitment of [`precommit`](Self::precommit) for this witness's
    /// coefficients and domain, removed from the store.
    fn take_precommitted(&self) -> Option<(Rows, MerkleTree)> {
        let mut store = PRECOMMITTED.lock().unwrap();
        let index = store.iter().position(|(w, _, _)| {
            w.coefficients == self.coefficients
                && w.domain_offset == self.domain_offset
                && w.log2_domain_length == self.log2_domain_length
        })?;
        let (_, rows, tree) = store.swap_remove(index);
        Some((rows, tree))
    }

    /// The obligation that the witness discharges, with degree bound
    /// `degree_bound`.
    pub fn obligation(&self, degree_bound: u32) -> Option<Obligation> {
        Some(self.commit_to(self.rows_and_tree()?, degree_bound)?.0)
    }

    /// The obligation that the witness discharges, with degree bound
    /// `degree_bound`, together with the rows of its codewords and their
    /// Merkle tree. The rows are its polynomials if
    /// [the tree can be built coset by coset](Self::merkle_tree_by_cosets),
    /// and its codewords otherwise.
    pub(crate) fn commit(&self, degree_bound: u32) -> Option<(Obligation, Rows, MerkleTree)> {
        let commitment = match self.take_precommitted() {
            Some(commitment) => commitment,
            None => self.rows_and_tree()?,
        };
        self.commit_to(commitment, degree_bound)
    }

    /// The obligation of the rows and tree `commitment` of this witness, with
    /// both.
    fn commit_to(
        &self,
        (rows, merkle_tree): (Rows, MerkleTree),
        degree_bound: u32,
    ) -> Option<(Obligation, Rows, MerkleTree)> {
        let polynomials = self.polynomials();
        let root = merkle_tree.root();
        let values = self
            .points
            .iter()
            .flat_map(|&x| polynomials.iter().map(move |p| p.evaluate(x)))
            .collect();
        let obligation = Obligation {
            root,
            domain_offset: self.domain_offset,
            log2_domain_length: self.log2_domain_length,
            degree_bound,
            width: u32::try_from(polynomials.len()).ok()?,
            points: self.points.clone(),
            values,
        };
        Some((obligation, rows, merkle_tree))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;

    use isa::program::Program;
    use itertools::Itertools;
    use rand::RngExt;

    use super::*;
    use crate::error::ProvingError;
    use crate::prelude::*;
    use crate::tests::proptest;
    use crate::tests::test;

    #[macro_rules_attr::apply(test)]
    fn merkle_tree_by_cosets_is_the_tree_of_the_codewords() {
        let mut rng = rand::rng();
        let witness = ObligationWitness {
            coefficients: (0..3)
                .map(|_| (0..5).map(|_| rng.random()).collect())
                .collect(),
            domain_offset: BFieldElement::generator(),
            log2_domain_length: 12,
            points: vec![],
        };
        let domain = witness.domain().unwrap();
        let polynomials = witness.polynomials();
        let tree = ObligationWitness::merkle_tree_by_cosets(&polynomials, domain).unwrap();
        let codewords = witness.codewords().unwrap();
        let expected = ObligationWitness::merkle_tree(&codewords, domain.len()).unwrap();
        assert_eq!(expected.root(), tree.root());
        let rows = Rows::Polynomials(polynomials, domain);
        for i in [0, 1, 7, 8, 4095] {
            assert_eq!(row(&codewords, i), rows.row(i));
        }
    }

    #[macro_rules_attr::apply(test)]
    fn obligation_with_a_repeated_point_is_malformed() {
        let x = xfe!([3, 1, 4]);
        let obligation = |points: Vec<_>| Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 4,
            degree_bound: 8,
            width: 1,
            values: vec![xfe!(1); points.len()],
            points,
        };
        assert!(obligation(vec![x]).is_well_formed());
        assert!(!obligation(vec![x, x]).is_well_formed());
    }

    #[macro_rules_attr::apply(test)]
    fn obligation_needs_width_times_points_values() {
        let obligation = |width, num_values| Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 4,
            degree_bound: 8,
            width,
            points: vec![xfe!([3, 1, 4]), xfe!([1, 5, 9])],
            values: vec![xfe!(1); num_values],
        };
        assert!(obligation(3, 6).is_well_formed());
        let constants = Obligation {
            degree_bound: 3,
            ..obligation(3, 6)
        };
        assert!(!constants.is_well_formed());
        assert!(!obligation(3, 5).is_well_formed());
        assert!(!obligation(0, 0).is_well_formed());
    }

    #[macro_rules_attr::apply(proptest)]
    fn stream_decodes_to_the_obligations(
        #[strategy(vec(arb(), 0..4))] obligations: Vec<Obligation>,
    ) {
        let stream = Obligation::stream(&obligations);
        prop_assert_eq!(Some(obligations), Obligation::decode_stream(&stream));
    }

    /// A program that copies its public input to the obligation stream.
    fn copy_input_to_obligations(len: usize) -> Program {
        let code = "read_io 1 write_pcs 1 ".repeat(len) + "halt";
        Program::from_code(&code).unwrap()
    }

    /// The witnesses, with their obligations, of `num_obligations` random
    /// direct obligations for the program that copies a stream of the
    /// matching length.
    fn direct_obligations(
        stark: Stark,
        num_obligations: usize,
        num_points: usize,
    ) -> (Program, Vec<ObligationWitness>, Vec<Obligation>) {
        let dummy = Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 0,
            degree_bound: 0,
            width: 2,
            points: vec![xfe!(0); num_points],
            values: vec![xfe!(0); 2 * num_points],
        };
        let stream_len = Obligation::stream(&vec![dummy; num_obligations]).len();
        let program = copy_input_to_obligations(stream_len);
        let (witnesses, obligations) =
            direct_obligations_for(&program, stream_len, stark, num_obligations, num_points, 0);
        (program, witnesses, obligations)
    }

    /// The witnesses, with their obligations, of `num_obligations` random
    /// direct obligations for `program`, which copies its input of length
    /// `stream_len` to the obligation stream, in a proof of padded height at
    /// least `min_padded_height`.
    fn direct_obligations_for(
        program: &Program,
        stream_len: usize,
        stark: Stark,
        num_obligations: usize,
        num_points: usize,
        min_padded_height: usize,
    ) -> (Vec<ObligationWitness>, Vec<Obligation>) {
        let input = PublicInput::new(vec![bfe!(0); stream_len]);
        let (aet, _) = VM::trace_execution(program.clone(), input, [].into()).unwrap();
        let ldt = stark
            .ldt(aet.padded_height().max(min_padded_height))
            .unwrap();
        let domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(&*ldt);

        let mut rng = rand::rng();
        let witnesses = (0..num_obligations)
            .map(|_| ObligationWitness {
                coefficients: (0..2)
                    .map(|_| (0..degree_bound).map(|_| rng.random()).collect())
                    .collect(),
                // another offset than that of `D`: relabeling puts it on `D`
                domain_offset: bfe!(3),
                log2_domain_length: domain.len().ilog2(),
                points: (0..num_points).map(|_| rng.random()).collect(),
            })
            .collect_vec();
        let obligations = witnesses
            .iter()
            .map(|w| w.obligation(degree_bound as u32).unwrap())
            .collect();
        (witnesses, obligations)
    }

    #[macro_rules_attr::apply(test)]
    fn direct_obligations_are_proven_and_verified() {
        let stark = Stark::default();
        let (program, witnesses, obligations) = direct_obligations(stark, 2, 3);
        let input = Obligation::stream(&obligations);
        let claim = Claim::about_program(&program).with_input(input);
        let non_determinism = NonDeterminism::default().with_obligations(witnesses);
        let (_, claim, proof) =
            crate::prove_program(program, claim.input.clone().into(), non_determinism).unwrap();
        assert_eq!(obligations, claim.obligations);
        stark.verify(&claim, &proof).unwrap();

        let mut wrong_claim = claim.clone();
        wrong_claim.obligations[1].values[5] += xfe!(1);
        assert!(stark.verify(&wrong_claim, &proof).is_err());
    }

    /// A witness of a random polynomial of degree less than `degree_bound`
    /// on the coset of length `2^log2_len` with the offset of `D`, which lies
    /// inside `D` until relabeling moves it.
    fn witness_inside_ldt_domain(
        log2_len: u32,
        degree_bound: usize,
        width: usize,
        num_points: usize,
    ) -> ObligationWitness {
        let mut rng = rand::rng();
        ObligationWitness {
            coefficients: (0..width)
                .map(|_| (0..degree_bound).map(|_| rng.random()).collect())
                .collect(),
            domain_offset: BFieldElement::generator(),
            log2_domain_length: log2_len,
            points: (0..num_points).map(|_| rng.random()).collect(),
        }
    }

    #[macro_rules_attr::apply(test)]
    fn obligations_with_and_without_a_round_are_proven_and_verified() {
        let stark = Stark::default();
        let rounds = [(1 << 9, 3, 4), (300, 1, 1)].map(|(degree_bound, width, num_points)| {
            let witness = witness_inside_ldt_domain(12, degree_bound, width, num_points);
            let obligation = witness.obligation(degree_bound as u32).unwrap();
            (witness, obligation)
        });

        // the shape of the stream, and with it the padded height, does not
        // depend on the values
        let mut dummies = vec![
            rounds[0].1.clone(),
            rounds[0].1.clone(),
            rounds[1].1.clone(),
        ];
        dummies[0].points.truncate(2);
        dummies[0].width = 2;
        dummies[0].values.truncate(4);
        let stream_len = Obligation::stream(&dummies).len();
        let program = copy_input_to_obligations(stream_len);
        let (mut witnesses, mut obligations) =
            direct_obligations_for(&program, stream_len, stark, 1, 2, 0);
        for (witness, obligation) in rounds {
            witnesses.push(witness);
            obligations.push(obligation);
        }
        let input = PublicInput::new(Obligation::stream(&obligations));
        let non_determinism = NonDeterminism::default().with_obligations(witnesses);
        let (_, claim, proof) = crate::prove_program(program, input, non_determinism).unwrap();
        assert_eq!(obligations, claim.obligations);
        stark.verify(&claim, &proof).unwrap();

        let mut wrong_claim = claim.clone();
        wrong_claim.obligations[1].values[10] += xfe!(1);
        assert!(stark.verify(&wrong_claim, &proof).is_err());

        let mut wrong_claim = claim;
        wrong_claim.obligations[2].values[0] += xfe!(1);
        assert!(stark.verify(&wrong_claim, &proof).is_err());
    }

    #[macro_rules_attr::apply(test)]
    fn obligations_of_a_larger_padded_height_need_a_minimum_padded_height() {
        let stark = Stark::default();
        let (program, _, obligations) = direct_obligations(stark, 1, 1);
        let stream_len = Obligation::stream(&obligations).len();
        let input = PublicInput::new(vec![bfe!(0); stream_len]);
        let (aet, _) = VM::trace_execution(program.clone(), input, [].into()).unwrap();
        let min_padded_height = 4 * aet.padded_height();
        let (witnesses, obligations) =
            direct_obligations_for(&program, stream_len, stark, 1, 1, min_padded_height);

        let input = PublicInput::new(Obligation::stream(&obligations));
        let non_determinism = NonDeterminism::default().with_obligations(witnesses);
        let (aet, output) =
            VM::trace_execution(program.clone(), input.clone(), non_determinism).unwrap();
        let claim = Claim::about_program(&program)
            .with_input(input)
            .with_output(output)
            .with_obligations(obligations);

        let err = stark.prove(&claim, &aet).unwrap_err();
        assert!(matches!(err, ProvingError::UnsupportedObligation(0)));

        let proof = Prover::new(stark)
            .set_min_padded_height(min_padded_height)
            .prove(&claim, &aet)
            .unwrap();
        assert_eq!(min_padded_height, proof.padded_height().unwrap());
        stark.verify(&claim, &proof).unwrap();
    }

    #[macro_rules_attr::apply(test)]
    fn witness_that_does_not_match_the_obligation_is_refused() {
        let stark = Stark::default();
        let (program, mut witnesses, obligations) = direct_obligations(stark, 1, 1);
        witnesses[0].points[0] += xfe!(1);
        let input = PublicInput::new(Obligation::stream(&obligations));
        let non_determinism = NonDeterminism::default().with_obligations(witnesses);
        let err = crate::prove_program(program, input, non_determinism).unwrap_err();
        assert!(matches!(err, ProvingError::ObligationWitnessMismatch(0)));
    }

    #[macro_rules_attr::apply(proptest)]
    fn truncated_stream_decodes_to_nothing(#[strategy(arb())] obligation: Obligation) {
        let stream = Obligation::stream(&[obligation]);
        prop_assert_eq!(None, Obligation::decode_stream(&stream[..stream.len() - 1]));
    }
}
