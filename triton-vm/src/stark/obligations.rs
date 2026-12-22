//! The obligation rounds: how a proof decides the evaluation obligations of
//! its claim.
//!
//! An obligation is *direct* if its domain is the domain `D` of the low-degree
//! test and its quotient's degree bound fits under the degree bound `d_y` of
//! the DEEP word (see [`Obligation::is_direct`]). The direct obligations are
//! batched into one word `h_D` on `D`. Each other obligation forms a group of
//! its own, with one round of STIR: its quotient is the word `f` on its
//! domain `L`, the prover commits to the evaluation `g`
//! on `D` of the folded polynomial, and the verifier checks `g` against `f`
//! at out-of-domain points and at queried points of `L^k`. The group's word
//! `h_G` on `D` is the degree-corrected quotient of `g`. The low-degree test
//! then decides `y' = y + Σ_b ξ^(b+1)·h_b` instead of the DEEP word `y`.

use itertools::Itertools;
use num_traits::ConstOne;
use rayon::prelude::*;
use twenty_first::prelude::*;

use crate::arithmetic_domain::ArithmeticDomain;
use crate::error::ProvingError;
use crate::error::VerificationError;
use crate::low_degree_test::LowDegreeTest;
use crate::low_degree_test::stir::Stir;
use crate::low_degree_test::stir::StirParameters;
use crate::obligation::Obligation;
use crate::obligation::ObligationWitness;
use crate::obligation::QuotientBatch;
use crate::proof_item::ProofItem;
use crate::proof_stream::ProofStream;
use crate::stark::LdtChoice;
use crate::stark::Stark;

/// A group of obligations that are not direct. Each such obligation forms a
/// group of its own, with one fold round.
// ponytail: one member per group; group the obligations of a domain if
// several obligations on one domain become common.
#[derive(Debug, Clone)]
pub(super) struct FoldedGroup {
    /// The domain `L` of the group.
    domain: ArithmeticDomain,

    /// The indices of the group's obligations in the claim.
    members: Vec<usize>,

    /// The degree bound `B` of the combination of the members' quotients: the
    /// largest of their degree bounds, rounded up to a multiple of the folding
    /// factor `k`. Folding by `k` then maps exactly the polynomials of degree
    /// less than `B` to those of degree less than `B/k`.
    quotient_degree_bound: usize,

    /// The number of queried points of `L^k`.
    num_queries: usize,

    /// The number of out-of-domain points of the folded polynomial.
    num_ood_points: usize,
}

/// How the proof decides the claim's obligations; prover and verifier derive
/// it identically.
#[derive(Debug, Clone)]
pub(super) struct ObligationPlan {
    ldt_domain: ArithmeticDomain,
    degree_bound: usize,
    folding_factor: usize,
    direct: Vec<usize>,
    groups: Vec<FoldedGroup>,
}

impl FoldedGroup {
    /// The degree bound of the folded polynomial `g`.
    fn folded_degree_bound(&self, folding_factor: usize) -> usize {
        self.quotient_degree_bound / folding_factor
    }

    /// The length of `L^k`.
    fn folded_domain_len(&self, folding_factor: usize) -> usize {
        self.domain.len() / folding_factor
    }

    /// The indices into `L` of the `k` points whose `k`-th power is the point
    /// with index `query` of `L^k`.
    fn coset_indices(&self, queries: &[usize], folding_factor: usize) -> Vec<usize> {
        let stride = self.folded_domain_len(folding_factor);
        queries
            .iter()
            .flat_map(|&q| (0..folding_factor).map(move |i| q + i * stride))
            .collect()
    }

    /// The point of `L^k` with index `query`.
    fn folded_point(&self, query: usize, folding_factor: usize) -> BFieldElement {
        self.domain
            .value(u32::try_from(query).unwrap())
            .mod_pow(folding_factor as u64)
    }
}

impl ObligationPlan {
    /// Classify the obligations and derive the parameters of every folded
    /// group. Fails with the index of an obligation the proof cannot decide:
    /// one that is not well formed, or one of a group whose `L^k` meets `D`,
    /// whose folded degree bound exceeds that of the DEEP word, or whose
    /// folded degree bound leaves no room for the quotient by its
    /// out-of-domain points and queries.
    pub(super) fn new(
        stark: &Stark,
        obligations: &[Obligation],
        ldt: &dyn LowDegreeTest,
    ) -> Result<Self, PlanError> {
        let ldt_domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(ldt);
        let folding_factor = 1 << stark.log2_stir_folding_factor;
        let stir_parameters = stark.obligation_stir_parameters();

        // The bound of the chapter Obligation Soundness holds for STIR only.
        #[allow(deprecated)]
        if matches!(stark.ldt_choice, Some(LdtChoice::Fri)) && !obligations.is_empty() {
            return Err(PlanError::Unsupported(0));
        }

        let mut direct = vec![];
        let mut groups: Vec<FoldedGroup> = vec![];
        for (j, obligation) in obligations.iter().enumerate() {
            if !obligation.is_well_formed(folding_factor) {
                return Err(PlanError::Malformed(j));
            }
            if obligation.is_direct(ldt_domain, degree_bound) {
                direct.push(j);
                continue;
            }
            let domain = obligation.domain().ok_or(PlanError::Malformed(j))?;
            let quotient_degree_bound =
                obligation.degree_bound as usize - obligation.evaluations.len();
            groups.push(FoldedGroup {
                domain,
                members: vec![j],
                quotient_degree_bound,
                num_queries: 0,
                num_ood_points: 0,
            });
        }

        for group in &mut groups {
            group.quotient_degree_bound =
                group.quotient_degree_bound.next_multiple_of(folding_factor);
            let unsupported = PlanError::Unsupported(group.members[0]);
            if !Self::folded_domain_is_disjoint(group.domain, ldt_domain, folding_factor) {
                return Err(unsupported);
            }
            // With `B/k ≤ d_y`, the folded word is a codeword of a subcode of
            // the code of the DEEP word, so that the radius and the list size
            // of that code apply to it.
            let folded_degree_bound = group.folded_degree_bound(folding_factor);
            if folded_degree_bound > degree_bound {
                return Err(unsupported);
            }
            let log2_expansion = (group.domain.len() / group.quotient_degree_bound).ilog2();
            let log2_folded_expansion = (ldt_domain.len() / folded_degree_bound).ilog2();
            group.num_queries = stir_parameters
                .num_in_domain_queries(log2_expansion as usize)
                .map_err(|_| unsupported)?;
            group.num_ood_points = stir_parameters
                .num_ood_queries(
                    folded_degree_bound.next_power_of_two().ilog2(),
                    log2_folded_expansion as usize,
                )
                .map_err(|_| unsupported)?;
            // The quotient set has at most `num_quotient_points` points; its
            // quotient's degree bound must stay positive.
            let num_quotient_points = group.num_queries + group.num_ood_points;
            if group.num_queries > group.folded_domain_len(folding_factor)
                || num_quotient_points >= folded_degree_bound
            {
                return Err(unsupported);
            }
        }

        Ok(Self {
            ldt_domain,
            degree_bound,
            folding_factor,
            direct,
            groups,
        })
    }

    /// Whether `L^k` and `D` are disjoint. Both are cosets of subgroups of
    /// order a power of 2, one of which contains the other, so they meet if
    /// and only if the quotient of their offsets lies in the larger subgroup.
    fn folded_domain_is_disjoint(
        domain: ArithmeticDomain,
        ldt_domain: ArithmeticDomain,
        folding_factor: usize,
    ) -> bool {
        let Ok(folded_domain) = domain.pow(folding_factor) else {
            return false;
        };
        let larger_len = folded_domain.len().max(ldt_domain.len()) as u64;
        let offset_quotient = folded_domain.offset() / ldt_domain.offset();
        offset_quotient.mod_pow(larger_len) != BFieldElement::ONE
    }
}

/// Why the proof cannot decide an obligation, with its index in the claim.
#[derive(Debug, Copy, Clone)]
pub(super) enum PlanError {
    Malformed(usize),
    Unsupported(usize),
}

impl From<PlanError> for ProvingError {
    fn from(err: PlanError) -> Self {
        match err {
            PlanError::Malformed(j) => ProvingError::MalformedObligation(j),
            PlanError::Unsupported(j) => ProvingError::UnsupportedObligation(j),
        }
    }
}

impl From<PlanError> for VerificationError {
    fn from(err: PlanError) -> Self {
        match err {
            PlanError::Malformed(j) => VerificationError::MalformedObligation(j),
            PlanError::Unsupported(j) => VerificationError::UnsupportedObligation(j),
        }
    }
}

/// A committed word on `D` that the proof opens at the first-round indices
/// of the low-degree test: the function of a direct obligation, or the
/// folded word `g` of a group.
pub(super) type Opening = (Vec<XFieldElement>, MerkleTree);

/// The witness codeword and its Merkle tree of every obligation.
pub(super) type Commitment = (
    Vec<XFieldElement>,
    MerkleTree,
    Polynomial<'static, XFieldElement>,
);

impl ObligationPlan {
    /// The obligation rounds of the prover. Adds `Σ_b ξ^(b+1)·h_b` to
    /// `combination_codeword` and returns the words to open after the
    /// low-degree test, in the order in which the verifier reads them.
    pub(super) fn prove(
        &self,
        obligations: &[Obligation],
        commitments: &[Commitment],
        proof_stream: &mut ProofStream,
        combination_codeword: &mut [XFieldElement],
    ) -> Result<Vec<Opening>, ProvingError> {
        let k = self.folding_factor;
        let mut words: Vec<Vec<XFieldElement>> = vec![];
        let mut openings = vec![];

        if !self.direct.is_empty() {
            let [theta, psi] = proof_stream.sample_scalars(2).try_into().unwrap();
            let members = self.direct.iter().map(|&j| &obligations[j]);
            let batch = QuotientBatch::new(members, theta, psi, self.degree_bound);
            let codewords = self.direct.iter().map(|&j| &commitments[j].0).collect_vec();
            words.push(self.word_on_ldt_domain(&batch, &codewords));
            for &j in &self.direct {
                let (codeword, tree, _) = &commitments[j];
                openings.push((codeword.clone(), tree.clone()));
            }
        }

        for group in &self.groups {
            let [theta, psi, folding_randomness] =
                proof_stream.sample_scalars(3).try_into().unwrap();
            let members = group.members.iter().map(|&j| &obligations[j]);
            let batch = QuotientBatch::new(members, theta, psi, group.quotient_degree_bound);
            let polynomials = group.members.iter().map(|&j| &commitments[j].2);
            let combination = batch.polynomial(polynomials);
            let folded = Stir::fold_polynomial(&combination, k, folding_randomness);
            let folded_codeword = self.ldt_domain.par_evaluate(&folded);
            let folded_tree = ObligationWitness::merkle_tree(&folded_codeword)
                .expect("the domain of the low-degree test has a valid length");
            proof_stream.enqueue(ProofItem::MerkleRoot(folded_tree.root()));

            let ood_points = proof_stream.sample_scalars(group.num_ood_points);
            let ood_values = ood_points
                .iter()
                .map(|&x| folded.evaluate_in_same_field(x))
                .collect_vec();
            proof_stream.enqueue(ProofItem::StirOutOfDomainValues(ood_values.clone()));

            let queries = Self::sample_queries(proof_stream, group, k);
            let coset_indices = group.coset_indices(&queries, k);
            for &j in &group.members {
                let (codeword, tree, _) = &commitments[j];
                let values = coset_indices.iter().map(|&i| codeword[i]).collect();
                proof_stream.enqueue(ProofItem::ObligationValues(values));
                let authentication_structure = tree.authentication_structure(&coset_indices)?;
                proof_stream.enqueue(ProofItem::AuthenticationStructure(authentication_structure));
            }

            let degree_correction_randomness = proof_stream.sample_scalars(1)[0];
            let query_points = queries
                .iter()
                .map(|&q| group.folded_point(q, k).lift())
                .collect_vec();
            let query_values = query_points
                .iter()
                .map(|&x| folded.evaluate_in_same_field(x))
                .collect_vec();
            let quotient_batch = self.folded_word_batch(
                group,
                folded_tree.root(),
                ood_points.into_iter().chain(query_points),
                ood_values.into_iter().chain(query_values),
                degree_correction_randomness,
            );
            words.push(self.word_on_ldt_domain(&quotient_batch, &[&folded_codeword]));
            openings.push((folded_codeword, folded_tree));
        }

        let xi = proof_stream.sample_scalars(1)[0];
        let weights = std::iter::successors(Some(xi), |w| Some(*w * xi))
            .take(words.len())
            .collect_vec();
        combination_codeword
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, y)| {
                for (word, &weight) in words.iter().zip(&weights) {
                    *y += weight * word[i];
                }
            });

        Ok(openings)
    }

    /// The word `x ↦ batch.value(x, (c(x))_c)` on `D`.
    fn word_on_ldt_domain(
        &self,
        batch: &QuotientBatch,
        codewords: &[&Vec<XFieldElement>],
    ) -> Vec<XFieldElement> {
        self.ldt_domain
            .values()
            .into_par_iter()
            .enumerate()
            .map(|(i, x)| {
                let values = codewords.iter().map(|c| c[i]).collect_vec();
                batch.value(x, &values)
            })
            .collect()
    }

    /// The batch of one quotient: that of the folded word `g` of `group` by
    /// the points `points` with values `values`, degree corrected to the
    /// degree bound of the DEEP word.
    fn folded_word_batch(
        &self,
        group: &FoldedGroup,
        root: Digest,
        points: impl IntoIterator<Item = XFieldElement>,
        values: impl IntoIterator<Item = XFieldElement>,
        degree_correction_randomness: XFieldElement,
    ) -> QuotientBatch {
        let folded_word = Obligation {
            root,
            domain_offset: self.ldt_domain.offset(),
            log2_domain_length: self.ldt_domain.len().ilog2(),
            degree_bound: u32::try_from(group.folded_degree_bound(self.folding_factor)).unwrap(),
            evaluations: points.into_iter().zip_eq(values).collect(),
        };
        QuotientBatch::new(
            [&folded_word],
            XFieldElement::ONE,
            degree_correction_randomness,
            self.degree_bound,
        )
    }

    /// The distinct queried indices into `L^k`, in order of first occurrence.
    fn sample_queries(
        proof_stream: &mut ProofStream,
        group: &FoldedGroup,
        folding_factor: usize,
    ) -> Vec<usize> {
        let upper_bound = group.folded_domain_len(folding_factor);
        proof_stream
            .sample_indices(upper_bound, group.num_queries)
            .into_iter()
            .unique()
            .collect()
    }
}

/// What the verifier knows after the obligation rounds: how to compute
/// `Σ_b ξ^(b+1)·h_b` at a point of `D` from the openings of the committed
/// words there.
#[derive(Debug, Clone)]
pub struct ObligationCheck {
    /// For each word `h_b`: its batch, the roots of the words it is computed
    /// from, and its weight `ξ^(b+1)`.
    words: Vec<(QuotientBatch, Vec<Digest>, XFieldElement)>,

    /// The openings that the fold rounds authenticated, in order.
    fold_openings: Vec<MerkleTreeInclusionProof>,

    /// The height of the Merkle trees of the committed words, all on `D`.
    tree_height: u32,
}

impl Stark {
    /// The number of queries of the fold round of an obligation whose domain
    /// `L` and quotient degree bound `B` satisfy `log2(|L|/B) =
    /// log2_expansion`, or `None` if there is no such number.
    pub fn obligation_num_queries(&self, log2_expansion: usize) -> Option<usize> {
        self.obligation_stir_parameters()
            .num_in_domain_queries(log2_expansion)
            .ok()
    }

    /// The number of out-of-domain points of the fold round of an obligation
    /// whose folded polynomial has degree bound `b` with
    /// `log2_folded_degree = ⌈log2 b⌉` and `log2_folded_expansion =
    /// ⌊log2(|D|/b)⌋`, or `None` if there is no such number.
    pub fn obligation_num_ood_points(
        &self,
        log2_folded_degree: u32,
        log2_folded_expansion: usize,
    ) -> Option<usize> {
        self.obligation_stir_parameters()
            .num_ood_queries(log2_folded_degree, log2_folded_expansion)
            .ok()
    }

    fn obligation_stir_parameters(&self) -> StirParameters {
        StirParameters {
            security_level: self.security_level,
            soundness: self.soundness,
            log2_folding_factor: self.log2_stir_folding_factor,
            log2_initial_expansion_factor: self.log2_ldt_expansion_factor,
            log2_high_degree_bound: 0,
        }
    }

    /// Run the verifier's obligation rounds on `proof_stream`, which must be
    /// right before them, or return `None` if there are no obligations. Lets
    /// tasm-lib find the openings whose authentication paths its verifier
    /// reads nondeterministically.
    pub fn verify_obligation_rounds(
        &self,
        obligations: &[Obligation],
        proof_stream: &mut ProofStream,
        ldt: &dyn LowDegreeTest,
    ) -> Result<Option<ObligationCheck>, VerificationError> {
        if obligations.is_empty() {
            return Ok(None);
        }
        let plan = ObligationPlan::new(self, obligations, ldt)?;
        plan.verify(obligations, proof_stream).map(Some)
    }
}

impl ObligationPlan {
    /// The obligation rounds of the verifier.
    pub(super) fn verify(
        &self,
        obligations: &[Obligation],
        proof_stream: &mut ProofStream,
    ) -> Result<ObligationCheck, VerificationError> {
        let k = self.folding_factor;
        let mut words = vec![];
        let mut fold_openings = vec![];

        if !self.direct.is_empty() {
            let [theta, psi] = proof_stream.sample_scalars(2).try_into().unwrap();
            let members = self.direct.iter().map(|&j| &obligations[j]);
            let batch = QuotientBatch::new(members, theta, psi, self.degree_bound);
            let roots = self.direct.iter().map(|&j| obligations[j].root).collect();
            words.push((batch, roots));
        }

        for group in &self.groups {
            let [theta, psi, folding_randomness] =
                proof_stream.sample_scalars(3).try_into().unwrap();
            let members = group.members.iter().map(|&j| &obligations[j]);
            let batch = QuotientBatch::new(members, theta, psi, group.quotient_degree_bound);
            let folded_root = proof_stream.dequeue()?.try_into_merkle_root()?;

            let ood_points = proof_stream.sample_scalars(group.num_ood_points);
            let ood_values = proof_stream.dequeue()?.try_into_stir_ood_values()?;
            if ood_values.len() != ood_points.len() {
                return Err(VerificationError::IncorrectNumberOfObligationValues);
            }

            let queries = Self::sample_queries(proof_stream, group, k);
            let coset_indices = group.coset_indices(&queries, k);
            let mut member_values = vec![];
            for &j in &group.members {
                let values = proof_stream.dequeue()?.try_into_obligation_values()?;
                if values.len() != coset_indices.len() {
                    return Err(VerificationError::IncorrectNumberOfObligationValues);
                }
                let authentication_structure = proof_stream
                    .dequeue()?
                    .try_into_authentication_structure()?;
                let inclusion_proof = MerkleTreeInclusionProof {
                    tree_height: obligations[j].log2_domain_length,
                    indexed_leafs: coset_indices
                        .iter()
                        .copied()
                        .zip(values.iter().map(|&v| Obligation::leaf(v)))
                        .collect(),
                    authentication_structure,
                };
                if !inclusion_proof.clone().verify(obligations[j].root) {
                    return Err(VerificationError::ObligationAuthenticationFailure);
                }
                fold_openings.push(inclusion_proof);
                member_values.push(values);
            }

            let degree_correction_randomness = proof_stream.sample_scalars(1)[0];
            let query_points = queries
                .iter()
                .map(|&q| group.folded_point(q, k).lift())
                .collect_vec();
            let query_values = queries
                .iter()
                .enumerate()
                .map(|(n, &q)| {
                    let coset_values = (0..k)
                        .map(|i| {
                            let position = n * k + i;
                            let x = group
                                .domain
                                .value(u32::try_from(coset_indices[position]).unwrap());
                            let values = member_values.iter().map(|v| v[position]).collect_vec();
                            batch.value(x, &values)
                        })
                        .collect_vec();
                    let root = group.domain.value(u32::try_from(q).unwrap());
                    Polynomial::fast_coset_interpolate(root, &coset_values)
                        .evaluate_in_same_field(folding_randomness)
                })
                .collect_vec();
            let quotient_batch = self.folded_word_batch(
                group,
                folded_root,
                ood_points.into_iter().chain(query_points),
                ood_values.into_iter().chain(query_values),
                degree_correction_randomness,
            );
            words.push((quotient_batch, vec![folded_root]));
        }

        let xi = proof_stream.sample_scalars(1)[0];
        let words = words
            .into_iter()
            .scan(XFieldElement::ONE, |weight, (batch, roots)| {
                *weight *= xi;
                Some((batch, roots, *weight))
            })
            .collect();
        Ok(ObligationCheck {
            words,
            fold_openings,
            tree_height: self.ldt_domain.len().ilog2(),
        })
    }
}

impl ObligationCheck {
    /// The openings that the fold rounds authenticated, in order.
    pub fn fold_openings(&self) -> &[MerkleTreeInclusionProof] {
        &self.fold_openings
    }

    /// Read the openings of the committed words at the first-round indices
    /// `indices` and authenticate them. Returns, for each index, the values in
    /// the order of [`Self::value`], and the openings in the order in which it
    /// authenticated them.
    pub fn read_openings(
        &self,
        proof_stream: &mut ProofStream,
        indices: &[usize],
    ) -> Result<(Vec<Vec<XFieldElement>>, Vec<MerkleTreeInclusionProof>), VerificationError> {
        let tree_height = self.tree_height;
        let mut columns = vec![];
        let mut openings = vec![];
        for root in self.words.iter().flat_map(|(_, roots, _)| roots) {
            let values = proof_stream.dequeue()?.try_into_obligation_values()?;
            if values.len() != indices.len() {
                return Err(VerificationError::IncorrectNumberOfObligationValues);
            }
            let authentication_structure = proof_stream
                .dequeue()?
                .try_into_authentication_structure()?;
            let inclusion_proof = MerkleTreeInclusionProof {
                tree_height,
                indexed_leafs: indices
                    .iter()
                    .copied()
                    .zip(values.iter().map(|&v| Obligation::leaf(v)))
                    .collect(),
                authentication_structure,
            };
            if !inclusion_proof.clone().verify(*root) {
                return Err(VerificationError::ObligationAuthenticationFailure);
            }
            openings.push(inclusion_proof);
            columns.push(values);
        }
        let rows = (0..indices.len())
            .map(|i| columns.iter().map(|c| c[i]).collect())
            .collect();
        Ok((rows, openings))
    }

    /// `Σ_b ξ^(b+1)·h_b(x)` from the values `opened` of the committed words at
    /// `x`, as [`Self::read_openings`] returns them.
    pub(super) fn value(&self, x: BFieldElement, opened: &[XFieldElement]) -> XFieldElement {
        let mut opened = opened;
        let mut sum = XFieldElement::from(0_u64);
        for (batch, roots, weight) in &self.words {
            let (values, rest) = opened.split_at(roots.len());
            sum += *weight * batch.value(x, values);
            opened = rest;
        }
        sum
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use rand::RngExt;

    use super::*;
    use crate::tests::test;

    /// The word that the obligation rounds add to a zero DEEP word, for one
    /// direct obligation and one folded obligation whose witness polynomial
    /// has `excess` more coefficients than its degree bound allows.
    fn added_word(excess: usize) -> (Vec<XFieldElement>, ArithmeticDomain, usize) {
        let stark = Stark::default();
        let ldt = stark.ldt(1 << 10).unwrap();
        let ldt_domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(&*ldt);
        let mut rng = rand::rng();
        let mut witness =
            |domain: ArithmeticDomain, coefficients: usize, points: usize| ObligationWitness {
                coefficients: (0..coefficients).map(|_| rng.random()).collect(),
                domain_offset: domain.offset(),
                log2_domain_length: domain.len().ilog2(),
                points: (0..points).map(|_| rng.random()).collect(),
            };
        let subgroup = ArithmeticDomain::of_length(1 << 14).unwrap();
        let folded_degree_bound = 1 << 12;
        let witnesses = [
            (witness(ldt_domain, degree_bound, 2), degree_bound),
            (
                witness(subgroup, folded_degree_bound + excess, 3),
                folded_degree_bound,
            ),
        ];
        let mut obligations = vec![];
        let mut commitments = vec![];
        for (witness, bound) in &witnesses {
            let (obligation, codeword, tree) = witness.commit(*bound as u32).unwrap();
            obligations.push(obligation);
            commitments.push((codeword, tree, witness.polynomial()));
        }

        let plan = ObligationPlan::new(&stark, &obligations, &*ldt).unwrap();
        assert_eq!(1, plan.direct.len());
        assert_eq!(1, plan.groups.len());
        let mut word = vec![XFieldElement::from(0_u64); ldt_domain.len()];
        let mut proof_stream = ProofStream::new();
        plan.prove(&obligations, &commitments, &mut proof_stream, &mut word)
            .unwrap();
        (word, ldt_domain, degree_bound)
    }

    #[macro_rules_attr::apply(test)]
    fn degree_bound_of_the_deep_word_is_the_bound_that_stir_tests() {
        let stark = Stark::default();
        let ldt = stark.ldt(1 << 10).unwrap();
        let domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(&*ldt);
        let mut rng = rand::rng();
        for (num_coefficients, accepted) in [(degree_bound, true), (degree_bound + 1, false)] {
            let coefficients = (0..num_coefficients).map(|_| rng.random()).collect();
            let codeword = domain.evaluate(&Polynomial::new(coefficients));
            let mut proof_stream = ProofStream::new();
            ldt.prove(&codeword, &mut proof_stream).unwrap();
            let mut proof_stream = ProofStream::try_from(&proof_stream.into()).unwrap();
            assert_eq!(accepted, ldt.verify(&mut proof_stream).is_ok());
        }
    }

    #[macro_rules_attr::apply(test)]
    fn honest_obligations_add_a_word_of_low_degree() {
        let (word, domain, degree_bound) = added_word(0);
        let degree = domain.interpolate(&word).degree();
        assert!(degree < degree_bound as isize, "{degree} ≥ {degree_bound}");
    }

    #[macro_rules_attr::apply(test)]
    fn folded_obligation_of_too_high_degree_adds_a_word_of_high_degree() {
        let (word, domain, degree_bound) = added_word(1);
        let degree = domain.interpolate(&word).degree();
        assert!(degree >= degree_bound as isize, "{degree} < {degree_bound}");
    }

    /// An obligation whose folded word's quotient has degree bound at most that
    /// of the DEEP word if all queries are distinct, but whose folded word does
    /// not.
    #[macro_rules_attr::apply(test)]
    fn obligation_whose_quotient_may_exceed_the_deep_degree_bound_is_unsupported() {
        let stark = Stark::default();
        let ldt = stark.ldt(1 << 10).unwrap();
        let ldt_domain_len = ldt.initial_domain().len();
        let degree_bound = stark.ldt_degree_bound(&*ldt);
        let ceil_log2 = |n: usize| n.next_power_of_two().ilog2();
        let num_ood_points = |folded: usize| {
            let log2_folded_expansion = ldt_domain_len.ilog2() - ceil_log2(folded);
            stark
                .obligation_num_ood_points(ceil_log2(folded), log2_folded_expansion as usize)
                .unwrap()
        };
        let mut folded = degree_bound + 2;
        while folded != degree_bound + num_ood_points(folded) + 2 {
            folded = degree_bound + num_ood_points(folded) + 2;
        }
        let obligation = Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 24,
            degree_bound: u32::try_from(8 * folded + 1).unwrap(),
            evaluations: vec![(rand::rng().random(), xfe!(0))],
        };
        let num_queries = stark
            .obligation_num_queries((24 - ceil_log2(8 * folded)) as usize)
            .unwrap();
        assert!(folded - (num_queries + num_ood_points(folded)) <= degree_bound);

        let plan = ObligationPlan::new(&stark, &[obligation], &*ldt);
        assert!(matches!(plan, Err(PlanError::Unsupported(0))));
    }

    #[macro_rules_attr::apply(test)]
    #[allow(deprecated)]
    fn obligations_with_fri_are_unsupported() {
        let obligation = Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 4,
            degree_bound: 8,
            evaluations: vec![(xfe!([3, 1, 4]), xfe!(1))],
        };
        let stark = Stark::default().with_ldt_choice(LdtChoice::Fri);
        let ldt = stark.ldt(1 << 10).unwrap();
        let plan = ObligationPlan::new(&stark, &[obligation], &*ldt);
        assert!(matches!(plan, Err(PlanError::Unsupported(0))));
    }
}
