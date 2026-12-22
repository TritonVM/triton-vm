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
use serde::Deserialize;
use serde::Serialize;
use twenty_first::math::traits::ModPowU64;
use twenty_first::prelude::*;

use crate::arithmetic_domain::ArithmeticDomain;

/// The largest base-2 logarithm of the length of an obligation's domain.
pub const MAX_LOG2_DOMAIN_LENGTH: u32 = 32;

/// An evaluation obligation.
///
/// It states that the function `u : L → 𝔼` committed under [`root`][root] is
/// close to the evaluation of a polynomial `P` of degree less than
/// [`degree_bound`][d] with `P(x) = v` for every pair `(x, v)` of
/// [`evaluations`][e]. The domain `L` is the coset of the subgroup of order
/// `2^log2_domain_length` with offset [`domain_offset`][o]. Leaf `r` of the
/// Merkle tree is the [`Tip5`] hash of the coefficients of `u(o · ω^r)`.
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
    /// contain 0, the degree bound `d` satisfies `folding_factor ≤ d ≤ |L|/2`,
    /// there is at least one evaluation, and no point lies in `L`.
    pub fn is_well_formed(&self, folding_factor: usize) -> bool {
        let Some(domain) = self.domain() else {
            return false;
        };
        let d = self.degree_bound as usize;
        let len = domain.len();
        let offset_power = self.domain_offset.mod_pow(len as u64);
        self.domain_offset != BFieldElement::new(0)
            && folding_factor <= d
            && d <= len / 2
            && !self.evaluations.is_empty()
            && self
                .evaluations
                .iter()
                .all(|&(x, _)| x.mod_pow_u64(len as u64) != offset_power.lift())
    }

    /// The obligation stream that a list of obligations corresponds to: the
    /// concatenation of their encodings. The empty list gives the empty
    /// stream.
    pub fn stream(obligations: &[Self]) -> Vec<BFieldElement> {
        obligations.iter().flat_map(|o| o.encode()).collect()
    }

    /// Split an obligation stream into the obligations it encodes, or `None` if
    /// it encodes none. An encoding of an obligation is never a prefix of
    /// another one, so the shortest prefix that decodes is the first
    /// obligation.
    pub fn decode_stream(mut stream: &[BFieldElement]) -> Option<Vec<Self>> {
        // ponytail: tries every prefix length, quadratic in the stream length;
        // read the length field directly if streams ever get long
        let mut obligations = vec![];
        while !stream.is_empty() {
            let (len, obligation) = (1..=stream.len())
                .find_map(|len| Some((len, *Self::decode(&stream[..len]).ok()?)))?;
            obligations.push(obligation);
            stream = &stream[len..];
        }
        Some(obligations)
    }

    /// The leaf of the Merkle tree for the value `value`.
    pub fn leaf(value: XFieldElement) -> Digest {
        Tip5::hash_varlen(&value.coefficients)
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
        let codeword = self.codeword()?;
        let root = Self::merkle_tree(&codeword)?.root();
        let polynomial = self.polynomial();
        let evaluations = self
            .points
            .iter()
            .map(|&x| (x, polynomial.evaluate(x)))
            .collect();
        Some(Obligation {
            root,
            domain_offset: self.domain_offset,
            log2_domain_length: self.log2_domain_length,
            degree_bound,
            evaluations,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;

    use super::*;
    use crate::tests::proptest;

    #[macro_rules_attr::apply(proptest)]
    fn stream_decodes_to_the_obligations(
        #[strategy(vec(arb(), 0..4))] obligations: Vec<Obligation>,
    ) {
        let stream = Obligation::stream(&obligations);
        prop_assert_eq!(Some(obligations), Obligation::decode_stream(&stream));
    }

    #[macro_rules_attr::apply(proptest)]
    fn truncated_stream_decodes_to_nothing(#[strategy(arb())] obligation: Obligation) {
        let stream = Obligation::stream(&[obligation]);
        prop_assert_eq!(None, Obligation::decode_stream(&stream[..stream.len() - 1]));
    }
}
