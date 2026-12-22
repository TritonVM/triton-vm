//! Evaluation obligations: statements about committed Reed-Solomon codewords
//! that a program writes with instruction `write_pcs`, and that the proof of
//! the program decides.
//!
//! An [`Obligation`] states that the function under a Merkle root, on a coset
//! `L` of a subgroup of order a power of 2, is close to the evaluation of a
//! polynomial of degree less than a bound `d` that takes prescribed values at
//! prescribed points. No AIR applies to it.

use arbitrary::Arbitrary;
use get_size2::GetSize;
use itertools::Itertools;
use num_traits::ConstOne;
use num_traits::ConstZero;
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

/// An evaluation obligation.
///
/// It states that the function `u : L → 𝔼` committed under [`root`][root] is
/// close to the evaluation of a polynomial `P` of degree less than
/// [`degree_bound`][d] with `P(x) = v` for every pair `(x, v)` of
/// [`evaluations`][e]. The domain `L` is the coset of the subgroup of order
/// `2^log2_domain_length` with offset [`domain_offset`][o]. Leaf `r` of the
/// Merkle tree is `u(o · ω^r)` itself: its three coefficients followed by two
/// zeros, see [`Obligation::leaf`].
///
/// [root]: Self::root
/// [d]: Self::degree_bound
/// [e]: Self::evaluations
/// [o]: Self::domain_offset
#[derive(
    Debug, Clone, Eq, PartialEq, Hash, Serialize, Deserialize, GetSize, BFieldCodec, Arbitrary,
)]
pub struct Obligation {
    pub root: Digest,
    pub domain_offset: BFieldElement,
    pub log2_domain_length: u32,
    pub degree_bound: u32,
    pub evaluations: Vec<(XFieldElement, XFieldElement)>,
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
    /// of evaluations satisfies `1 ≤ m < d`, and the points are distinct and
    /// lie outside `L`.
    pub fn is_well_formed(&self) -> bool {
        let Some(domain) = self.domain() else {
            return false;
        };
        let d = self.degree_bound as usize;
        let len = domain.len();
        let offset_power = self.domain_offset.mod_pow(len as u64);
        self.domain_offset != BFieldElement::new(0)
            && d <= len / 2
            && !self.evaluations.is_empty()
            && self.evaluations.len() < d
            && self
                .evaluations
                .iter()
                .all(|&(x, _)| x.mod_pow_u64(len as u64) != offset_power.lift())
            && self.evaluations.iter().map(|&(x, _)| x).all_unique()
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
    /// without a STIR round of its own: its domain is `ldt_domain` and the
    /// degree of its quotient is below `degree_bound`, the degree bound of the
    /// DEEP word.
    pub fn is_direct(&self, ldt_domain: ArithmeticDomain, degree_bound: usize) -> bool {
        let quotient_degree_bound = self.degree_bound as usize - self.evaluations.len();
        self.domain() == Some(ldt_domain) && quotient_degree_bound <= degree_bound
    }

    /// The leaf of the Merkle tree for the value `value`: the value itself,
    /// padded with zeros. The map is injective, so the root binds the values
    /// as well as hashed leaves would, and verifying an opening touches no
    /// sponge.
    pub fn leaf(value: XFieldElement) -> Digest {
        let [c0, c1, c2] = value.coefficients;
        Digest::new([c0, c1, c2, BFieldElement::new(0), BFieldElement::new(0)])
    }
}

/// A batch of obligations' quotients, as prover and verifier both compute it.
///
/// For each obligation `j` about the function `u_j`, the quotient
/// `q_j = (u_j - Ans_j) / Z_j` has degree less than `d_j - m_j` if the
/// obligation holds. Degree correction with randomness `ψ` raises the bound
/// to a common bound. The batch is the sum of the corrected quotients,
/// weighted with `θ, θ², …`.
#[derive(Debug, Clone)]
pub(crate) struct QuotientBatch {
    obligations: Vec<QuotientMember>,
    theta: XFieldElement,
    psi: XFieldElement,
    degree_bound: usize,
}

#[derive(Debug, Clone)]
struct QuotientMember {
    answer: Polynomial<'static, XFieldElement>,
    zerofier: Polynomial<'static, XFieldElement>,
    num_correction_terms: u64,
}

impl QuotientBatch {
    pub(crate) fn new<'a>(
        obligations: impl IntoIterator<Item = &'a Obligation>,
        theta: XFieldElement,
        psi: XFieldElement,
        degree_bound: usize,
    ) -> Self {
        let obligations = obligations
            .into_iter()
            .map(|o| {
                let quotient_degree_bound = o.degree_bound as usize - o.evaluations.len();
                QuotientMember {
                    answer: Polynomial::lagrange_interpolate_zipped(&o.evaluations),
                    zerofier: Polynomial::zerofier(
                        &o.evaluations.iter().map(|&(x, _)| x).collect::<Vec<_>>(),
                    ),
                    num_correction_terms: (degree_bound - quotient_degree_bound) as u64,
                }
            })
            .collect();
        Self {
            obligations,
            theta,
            psi,
            degree_bound,
        }
    }

    /// The polynomial of the batch, given the polynomials `P_j` of the
    /// obligations, in their order.
    pub(crate) fn polynomial<'a>(
        &self,
        polynomials: impl IntoIterator<Item = &'a Polynomial<'static, XFieldElement>>,
    ) -> Polynomial<'static, XFieldElement> {
        let mut weight = XFieldElement::ONE;
        let mut sum = Polynomial::new(vec![]);
        for (member, polynomial) in self.obligations.iter().zip(polynomials) {
            weight *= self.theta;
            let (quotient, _) =
                (polynomial.clone() - member.answer.clone()).divide(&member.zerofier);
            let num_points = usize::try_from(member.num_correction_terms).unwrap();
            let corrected = Stir::degree_correct(&quotient, self.psi, num_points);
            sum += corrected.scalar_mul(weight);
        }
        sum
    }

    /// The value of the batch at `x`, given the values `u_j(x)` of the
    /// obligations' functions, in the order of the obligations.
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
        for (obligation, &u) in self.obligations.iter().zip(function_values) {
            weight *= self.theta;
            let quotient = (u - obligation.answer.evaluate_in_same_field(x))
                / obligation.zerofier.evaluate_in_same_field(x);
            let geometric_sum = if psi_x == XFieldElement::ONE {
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
/// it: the coefficients of its polynomial, its domain, and its points.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize, Arbitrary)]
pub struct ObligationWitness {
    pub coefficients: Vec<XFieldElement>,
    pub domain_offset: BFieldElement,
    pub log2_domain_length: u32,
    pub points: Vec<XFieldElement>,
}

impl ObligationWitness {
    /// The polynomial of the witness.
    pub fn polynomial(&self) -> Polynomial<'static, XFieldElement> {
        Polynomial::new(self.coefficients.clone())
    }

    /// The domain of the witness, or `None` if it does not exist.
    pub fn domain(&self) -> Option<ArithmeticDomain> {
        if self.log2_domain_length > MAX_LOG2_DOMAIN_LENGTH {
            return None;
        }
        let domain = ArithmeticDomain::of_length(1 << self.log2_domain_length).ok()?;
        Some(domain.with_offset(self.domain_offset))
    }

    /// The codeword of the witness on its domain.
    pub fn codeword(&self) -> Option<Vec<XFieldElement>> {
        Some(self.domain()?.par_evaluate(&self.polynomial()))
    }

    /// The Merkle tree over the codeword.
    pub fn merkle_tree(codeword: &[XFieldElement]) -> Option<MerkleTree> {
        let leaves: Vec<_> = codeword.iter().map(|&v| Obligation::leaf(v)).collect();
        MerkleTree::par_new(&leaves).ok()
    }

    /// The obligation that the witness discharges, with degree bound
    /// `degree_bound`.
    pub fn obligation(&self, degree_bound: u32) -> Option<Obligation> {
        Some(self.commit(degree_bound)?.0)
    }

    /// The obligation that the witness discharges, with degree bound
    /// `degree_bound`, together with the codeword and its Merkle tree.
    pub fn commit(
        &self,
        degree_bound: u32,
    ) -> Option<(Obligation, Vec<XFieldElement>, MerkleTree)> {
        let codeword = self.codeword()?;
        let merkle_tree = Self::merkle_tree(&codeword)?;
        let root = merkle_tree.root();
        let polynomial = self.polynomial();
        let evaluations = self
            .points
            .iter()
            .map(|&x| (x, polynomial.evaluate(x)))
            .collect();
        let obligation = Obligation {
            root,
            domain_offset: self.domain_offset,
            log2_domain_length: self.log2_domain_length,
            degree_bound,
            evaluations,
        };
        Some((obligation, codeword, merkle_tree))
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
    fn obligation_with_a_repeated_point_is_malformed() {
        let x = xfe!([3, 1, 4]);
        let obligation = |evaluations| Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 4,
            degree_bound: 8,
            evaluations,
        };
        assert!(obligation(vec![(x, xfe!(1))]).is_well_formed());
        assert!(!obligation(vec![(x, xfe!(1)), (x, xfe!(1))]).is_well_formed());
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
            evaluations: vec![(xfe!(0), xfe!(0)); num_points],
        };
        let stream_len = Obligation::stream(&vec![dummy; num_obligations]).len();
        let program = copy_input_to_obligations(stream_len);
        let (witnesses, obligations) =
            direct_obligations_for(&program, stream_len, stark, num_obligations, num_points);
        (program, witnesses, obligations)
    }

    /// The witnesses, with their obligations, of `num_obligations` random
    /// direct obligations for `program`, which copies its input of length
    /// `stream_len` to the obligation stream.
    fn direct_obligations_for(
        program: &Program,
        stream_len: usize,
        stark: Stark,
        num_obligations: usize,
        num_points: usize,
    ) -> (Vec<ObligationWitness>, Vec<Obligation>) {
        let input = PublicInput::new(vec![bfe!(0); stream_len]);
        let (aet, _) = VM::trace_execution(program.clone(), input, [].into()).unwrap();
        let ldt = stark.ldt(aet.padded_height()).unwrap();
        let domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(&*ldt);

        let mut rng = rand::rng();
        let witnesses = (0..num_obligations)
            .map(|_| ObligationWitness {
                coefficients: (0..degree_bound).map(|_| rng.random()).collect(),
                domain_offset: domain.offset(),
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
        wrong_claim.obligations[1].evaluations[2].1 += xfe!(1);
        assert!(stark.verify(&wrong_claim, &proof).is_err());
    }

    /// A witness of a random polynomial of degree less than `degree_bound`
    /// on the subgroup of length `2^log2_len`.
    fn witness_on_subgroup(
        log2_len: u32,
        degree_bound: usize,
        num_points: usize,
    ) -> ObligationWitness {
        let mut rng = rand::rng();
        ObligationWitness {
            coefficients: (0..degree_bound).map(|_| rng.random()).collect(),
            domain_offset: bfe!(1),
            log2_domain_length: log2_len,
            points: (0..num_points).map(|_| rng.random()).collect(),
        }
    }

    #[macro_rules_attr::apply(test)]
    fn obligations_with_and_without_a_round_are_proven_and_verified() {
        let stark = Stark::default();
        let rounds = [(1 << 9, 4), (300, 1)].map(|(degree_bound, num_points)| {
            let witness = witness_on_subgroup(12, degree_bound, num_points);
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
        dummies[0].evaluations.truncate(2);
        let stream_len = Obligation::stream(&dummies).len();
        let program = copy_input_to_obligations(stream_len);
        let (mut witnesses, mut obligations) =
            direct_obligations_for(&program, stream_len, stark, 1, 2);
        for (witness, obligation) in rounds {
            witnesses.push(witness);
            obligations.push(obligation);
        }
        let input = PublicInput::new(Obligation::stream(&obligations));
        let non_determinism = NonDeterminism::default().with_obligations(witnesses);
        let (_, claim, proof) = crate::prove_program(program, input, non_determinism).unwrap();
        assert_eq!(obligations, claim.obligations);
        stark.verify(&claim, &proof).unwrap();

        let mut wrong_claim = claim;
        wrong_claim.obligations[2].evaluations[0].1 += xfe!(1);
        assert!(stark.verify(&wrong_claim, &proof).is_err());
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
