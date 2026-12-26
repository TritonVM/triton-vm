//! The obligation rounds: how a proof decides the evaluation obligations of
//! its claim.
//!
//! An obligation is *direct* if its domain is the domain `D` of the low-degree
//! test and its quotient's degree bound fits under the degree bound `d_y` of
//! the DEEP word (see [`Obligation::is_direct`]). The direct obligations are
//! batched into one word `h_D` on `D`. Each other obligation has a round of
//! its own: the combination of its columns' quotients with the powers of a
//! challenge `τ` is the word `f` on its domain `L`, the prover commits
//! to the evaluation `g` on `D` of the polynomial of `f`, and the verifier
//! checks `g` against the prover's values at out-of-domain points and against
//! `f` at queried points of `L`. The round's word `h_G` on `D` is the degree-corrected quotient of
//! `g`. The low-degree test
//! then decides `y' = y + Σ_b ξ^(b+1)·h_b` instead of the DEEP word `y`.

use itertools::Itertools;
use num_traits::ConstOne;
use num_traits::ConstZero;
use rayon::prelude::*;
use twenty_first::prelude::*;

use crate::arithmetic_domain::ArithmeticDomain;
use crate::error::ProvingError;
use crate::error::VerificationError;
use crate::low_degree_test::LowDegreeTest;
use crate::low_degree_test::stir::StirParameters;
use crate::obligation::MAX_NUM_OBLIGATIONS;
use crate::obligation::MAX_OBLIGATION_ITEM_LEN;
use crate::obligation::MAX_OBLIGATIONS_PROOF_LEN;
use crate::obligation::Obligation;
use crate::obligation::ObligationWitness;
use crate::obligation::QuotientBatch;
use crate::obligation::Rows;
use crate::obligation::obligation_proof_len;
use crate::obligation::row;
use crate::proof_item::ProofItem;
use crate::proof_stream::ProofStream;
use crate::stark::LdtChoice;
use crate::stark::Stark;

/// A group of obligations that are not direct. Each such obligation forms a
/// group of its own, with one obligation round.
// ponytail: one member per group; group the obligations of a domain if
// several obligations on one domain become common.
#[derive(Debug, Clone)]
pub(super) struct RoundGroup {
    /// The domain `L` of the group, relabeled to offset 1, which makes it
    /// disjoint from `D`.
    domain: ArithmeticDomain,

    /// The offset of `L` in the claim: the polynomial of a column on the
    /// relabeled domain is `X ↦ P(o·X)`.
    original_offset: BFieldElement,

    /// The indices of the group's obligations in the claim.
    members: Vec<usize>,

    /// The degree bound `B` of the combination of the members' quotients: the
    /// largest of their degree bounds. It is also the degree bound of `g`.
    quotient_degree_bound: usize,

    /// The number `t` of sampled indices into `L`; the distinct ones are the
    /// queried points.
    num_queries: usize,

    /// The number of out-of-domain points of `g`.
    num_ood_points: usize,
}

/// How the proof decides the claim's obligations; prover and verifier derive
/// it identically.
#[derive(Debug, Clone)]
pub(super) struct ObligationPlan {
    /// The obligations of the claim, each relabeled to the domain on which
    /// the proof decides it: `D` if it is direct, offset 1 otherwise.
    obligations: Vec<Obligation>,
    /// The offset of the domain of each obligation in the claim.
    original_offsets: Vec<BFieldElement>,
    ldt_domain: ArithmeticDomain,
    degree_bound: usize,
    direct: Vec<usize>,
    groups: Vec<RoundGroup>,
}

impl RoundGroup {
    /// The point of `L` with index `query`.
    fn point(&self, query: usize) -> XFieldElement {
        self.domain.value(u32::try_from(query).unwrap()).lift()
    }
}

impl ObligationPlan {
    /// Classify the obligations and derive the parameters of every group.
    /// Fails if the claim has obligations and the low-degree test is FRI (index
    /// 0), if there are more than
    /// [`MAX_NUM_OBLIGATIONS`] obligations (index `MAX_NUM_OBLIGATIONS`), or
    /// with the index of the first obligation the proof cannot decide: one that
    /// is not well formed apart from repeated points, which
    /// [`ObligationPlan::verify`] finds, one whose bound
    /// [`obligation_proof_len`] reaches [`MAX_OBLIGATION_ITEM_LEN`] or takes the
    /// sum of the bounds so far past [`MAX_OBLIGATIONS_PROOF_LEN`], or one of a round whose degree
    /// bound `B` exceeds that of the DEEP word, whose `t` exceeds `|L|`, or
    /// whose `B` leaves no room for the quotient of `g` by its out-of-domain
    /// points and queries, or for which the number of queries or out-of-domain
    /// points is undefined.
    pub(super) fn new(
        stark: &Stark,
        obligations: &[Obligation],
        ldt: &dyn LowDegreeTest,
    ) -> Result<Self, PlanError> {
        let ldt_domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(ldt);

        // The bound of the chapter Obligation Soundness holds for STIR only.
        #[allow(deprecated)]
        if matches!(stark.ldt_choice, Some(LdtChoice::Fri)) && !obligations.is_empty() {
            return Err(PlanError::Unsupported(0));
        }

        if obligations.len() > MAX_NUM_OBLIGATIONS {
            return Err(PlanError::Unsupported(MAX_NUM_OBLIGATIONS));
        }

        // Each obligation is checked completely before the next, in the order
        // of the recursive verifier.
        let mut relabeled = vec![];
        let mut proof_len = 0;
        let mut direct = vec![];
        let mut groups: Vec<RoundGroup> = vec![];
        for (j, obligation) in obligations.iter().enumerate() {
            if !obligation.is_well_formed_apart_from_repeated_points() {
                return Err(PlanError::Malformed(j));
            }
            if obligation.is_direct(ldt_domain, degree_bound) {
                relabeled.push(obligation.relabeled(ldt_domain.offset()));
                direct.push(j);
                Self::fits(j, obligation, 0, 0, ldt, &mut proof_len)?;
                continue;
            }
            relabeled.push(obligation.relabeled(BFieldElement::ONE));
            let domain = relabeled[j].domain().ok_or(PlanError::Malformed(j))?;
            let quotient_degree_bound = obligation.degree_bound as usize - obligation.points.len();
            let mut group = RoundGroup {
                domain,
                original_offset: obligation.domain_offset,
                members: vec![j],
                quotient_degree_bound,
                num_queries: 0,
                num_ood_points: 0,
            };
            let unsupported = PlanError::Unsupported(j);
            // With `B ≤ d_y`, the word `g` is a codeword of a subcode of the
            // code of the DEEP word, so that the radius and the list size of
            // that code apply to it.
            let bound = group.quotient_degree_bound;
            if bound > degree_bound {
                return Err(unsupported);
            }
            let log2_expansion = (group.domain.len() / bound).ilog2();
            let log2_ldt_expansion = (ldt_domain.len() / bound).ilog2();
            group.num_queries = stark
                .obligation_num_queries(log2_expansion as usize)
                .ok_or(unsupported)?;
            group.num_ood_points = stark
                .obligation_num_ood_points(
                    bound.next_power_of_two().ilog2(),
                    log2_ldt_expansion as usize,
                )
                .ok_or(unsupported)?;
            // The quotient set has at most `num_quotient_points` points; its
            // quotient's degree bound must stay positive.
            let num_quotient_points = group.num_queries + group.num_ood_points;
            if group.num_queries > group.domain.len() || num_quotient_points >= bound {
                return Err(unsupported);
            }
            let (t, s) = (group.num_queries, group.num_ood_points);
            Self::fits(j, obligation, t, s, ldt, &mut proof_len)?;
            groups.push(group);
        }

        Ok(Self {
            obligations: relabeled,
            original_offsets: obligations.iter().map(|o| o.domain_offset).collect(),
            ldt_domain,
            degree_bound,
            direct,
            groups,
        })
    }

    /// Fails with the first of `members` whose points repeat.
    fn check_distinct_points(&self, members: &[usize]) -> Result<(), PlanError> {
        match members
            .iter()
            .find(|&&j| !self.obligations[j].has_distinct_points())
        {
            Some(&j) => Err(PlanError::Malformed(j)),
            None => Ok(()),
        }
    }

    /// Add the bound on the words of the proof items of the obligation, with
    /// `t` queries and `s` out-of-domain points, to `proof_len`. Fails if the
    /// bound is at least [`MAX_OBLIGATION_ITEM_LEN`] or the sum exceeds
    /// [`MAX_OBLIGATIONS_PROOF_LEN`].
    fn fits(
        obligation_index: usize,
        obligation: &Obligation,
        t: usize,
        s: usize,
        ldt: &dyn LowDegreeTest,
        proof_len: &mut usize,
    ) -> Result<(), PlanError> {
        let len = obligation_proof_len(
            obligation.width as usize,
            obligation.points.len(),
            t,
            s,
            obligation.log2_domain_length as usize,
            ldt.num_first_round_queries(),
            ldt.initial_domain().len().ilog2() as usize,
        );
        *proof_len += len;
        if len >= MAX_OBLIGATION_ITEM_LEN || *proof_len > MAX_OBLIGATIONS_PROOF_LEN {
            return Err(PlanError::Unsupported(obligation_index));
        }
        Ok(())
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
/// of the low-degree test: the function of a direct obligation, or the word
/// `g` of a group.
pub(super) type Opening = (Rows, MerkleTree);

/// The rows of the witness codewords, their Merkle tree and the polynomials
/// of every obligation, one polynomial per column.
pub(super) type Commitment = (Rows, MerkleTree, Vec<Polynomial<'static, XFieldElement>>);

impl ObligationPlan {
    /// The obligation rounds of the prover. Adds `Σ_b ξ^(b+1)·h_b` to
    /// `combination_codeword` and returns the words to open after the
    /// low-degree test, in the order in which the verifier reads them.
    pub(super) fn prove(
        &self,
        commitments: Vec<Commitment>,
        proof_stream: &mut ProofStream,
        combination_codeword: &mut [XFieldElement],
    ) -> Result<Vec<Opening>, ProvingError> {
        // The codewords and trees of the direct obligations move into the
        // openings, without a copy.
        let mut commitments = commitments.into_iter().map(Some).collect_vec();
        let mut words: Vec<Vec<XFieldElement>> = vec![];
        let mut openings = vec![];

        if !self.direct.is_empty() {
            let challenges = proof_stream.sample_scalars(3).try_into().unwrap();
            self.check_distinct_points(&self.direct)?;
            let members = self.direct.iter().map(|&j| &self.obligations[j]);
            let batch = QuotientBatch::new(members, challenges, self.degree_bound);
            // The polynomial of a column, relabeled to the offset of `D`: the
            // value at index `i` moves from `o·ω^i` to `o_D·ω^i`.
            let polynomials = self
                .direct
                .iter()
                .map(|&j| {
                    let alpha = self.original_offsets[j] / self.ldt_domain.offset();
                    let columns = commitments[j].as_ref().unwrap().2.iter();
                    columns.map(|p| p.scale(alpha)).collect_vec()
                })
                .collect_vec();
            let combination = batch.polynomial(polynomials.iter());
            words.push(self.ldt_domain.par_evaluate(&combination));
            for &j in &self.direct {
                let (rows, tree, _) = commitments[j].take().unwrap();
                openings.push((rows, tree));
            }
        }

        for group in &self.groups {
            let tau = proof_stream.sample_scalars(1)[0];
            self.check_distinct_points(&group.members)?;
            let members = group.members.iter().map(|&j| &self.obligations[j]);
            let challenges = [XFieldElement::ONE, XFieldElement::ZERO, tau];
            let batch = QuotientBatch::new(members, challenges, group.quotient_degree_bound);
            let polynomials = group
                .members
                .iter()
                .map(|&j| {
                    let columns = commitments[j].as_ref().unwrap().2.iter();
                    columns
                        .map(|p| p.scale(group.original_offset))
                        .collect_vec()
                })
                .collect_vec();
            let combination = batch.polynomial(polynomials.iter());
            let codeword = vec![self.ldt_domain.par_evaluate(&combination)];
            let tree = ObligationWitness::merkle_tree(&codeword, self.ldt_domain.len())
                .expect("the domain of the low-degree test has a valid length");
            proof_stream.enqueue(ProofItem::MerkleRoot(tree.root()));

            let ood_points = proof_stream.sample_points_outside_base_field(group.num_ood_points);
            let ood_values = ood_points
                .iter()
                .map(|&x| combination.evaluate_in_same_field(x))
                .collect_vec();
            proof_stream.enqueue(ProofItem::StirOutOfDomainValues(ood_values.clone()));

            let queries = Self::sample_queries(proof_stream, group);
            for &j in &group.members {
                let (member_rows, member_tree, _) = commitments[j].as_ref().unwrap();
                let values = queries.iter().flat_map(|&i| member_rows.row(i)).collect();
                proof_stream.enqueue(ProofItem::ObligationValues(values));
                let authentication_structure = member_tree.authentication_structure(&queries)?;
                proof_stream.enqueue(ProofItem::AuthenticationStructure(authentication_structure));
            }

            let degree_correction_randomness = proof_stream.sample_scalars(1)[0];
            let query_points = queries.iter().map(|&q| group.point(q)).collect_vec();
            let query_values = query_points
                .iter()
                .map(|&x| combination.evaluate_in_same_field(x))
                .collect_vec();
            let quotient_batch = self.round_word_batch(
                group,
                tree.root(),
                ood_points.into_iter().chain(query_points),
                ood_values.into_iter().chain(query_values),
                degree_correction_randomness,
            );
            words.push(self.word_on_ldt_domain(&quotient_batch, &[&codeword]));
            openings.push((Rows::Codewords(codeword), tree));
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
        codewords: &[&Vec<Vec<XFieldElement>>],
    ) -> Vec<XFieldElement> {
        self.ldt_domain
            .values()
            .into_par_iter()
            .enumerate()
            .map(|(i, x)| {
                let values = codewords.iter().flat_map(|c| row(c, i)).collect_vec();
                batch.value(x, &values)
            })
            .collect()
    }

    /// The batch of one quotient: that of the word `g` of `group` by the
    /// points `points` with values `values`, degree corrected to the degree
    /// bound of the DEEP word.
    fn round_word_batch(
        &self,
        group: &RoundGroup,
        root: Digest,
        points: impl IntoIterator<Item = XFieldElement>,
        values: impl IntoIterator<Item = XFieldElement>,
        degree_correction_randomness: XFieldElement,
    ) -> QuotientBatch {
        let word = Obligation {
            root,
            domain_offset: self.ldt_domain.offset(),
            log2_domain_length: self.ldt_domain.len().ilog2(),
            degree_bound: u32::try_from(group.quotient_degree_bound).unwrap(),
            width: 1,
            points: points.into_iter().collect(),
            values: values.into_iter().collect(),
        };
        let challenges = [
            XFieldElement::ONE,
            degree_correction_randomness,
            XFieldElement::ZERO,
        ];
        QuotientBatch::new([&word], challenges, self.degree_bound)
    }

    /// The distinct queried indices into `L`, in order of first occurrence.
    fn sample_queries(proof_stream: &mut ProofStream, group: &RoundGroup) -> Vec<usize> {
        proof_stream
            .sample_indices(group.domain.len(), group.num_queries)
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

    /// The openings that the obligation rounds read, in order, and the roots
    /// against which [`Self::read_openings`] authenticates them.
    round_openings: Vec<MerkleTreeInclusionProof>,
    round_roots: Vec<Digest>,

    /// The height of the Merkle trees of the committed words, all on `D`.
    tree_height: u32,
}

impl Stark {
    /// The number of queries of the obligation round of an obligation whose domain
    /// `L` and quotient degree bound `B` satisfy `⌊log2(|L|/B)⌋ =
    /// log2_expansion`, or `None` if there is no such number.
    pub fn obligation_num_queries(&self, log2_expansion: usize) -> Option<usize> {
        self.obligation_stir_parameters()
            .num_in_domain_queries(log2_expansion)
            .ok()
    }

    /// The number of out-of-domain points of the obligation round of an
    /// obligation whose quotient has degree bound `B` with `log2_degree =
    /// ⌈log2 B⌉` and `log2_ldt_expansion = ⌊log2(|D|/B)⌋`, or `None` if there
    /// is no such number.
    pub fn obligation_num_ood_points(
        &self,
        log2_degree: u32,
        log2_ldt_expansion: usize,
    ) -> Option<usize> {
        self.obligation_stir_parameters()
            .num_ood_queries(log2_degree, log2_ldt_expansion)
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
        plan.verify(proof_stream).map(Some)
    }
}

impl ObligationPlan {
    /// The obligation rounds of the verifier.
    pub(super) fn verify(
        &self,
        proof_stream: &mut ProofStream,
    ) -> Result<ObligationCheck, VerificationError> {
        let mut words = vec![];
        let mut round_openings = vec![];
        let mut round_roots = vec![];

        if !self.direct.is_empty() {
            let challenges = proof_stream.sample_scalars(3).try_into().unwrap();
            self.check_distinct_points(&self.direct)?;
            let members = self.direct.iter().map(|&j| &self.obligations[j]);
            let batch = QuotientBatch::new(members, challenges, self.degree_bound);
            let roots = self
                .direct
                .iter()
                .map(|&j| self.obligations[j].root)
                .collect();
            words.push((batch, roots));
        }

        for group in &self.groups {
            let tau = proof_stream.sample_scalars(1)[0];
            let root = proof_stream.dequeue()?.try_into_merkle_root()?;

            let ood_points = proof_stream.sample_points_outside_base_field(group.num_ood_points);
            let ood_values = proof_stream.dequeue()?.try_into_stir_ood_values()?;
            if ood_values.len() != ood_points.len() {
                return Err(VerificationError::IncorrectNumberOfObligationValues);
            }

            let queries = Self::sample_queries(proof_stream, group);
            let mut member_values = vec![];
            for &j in &group.members {
                let width = self.obligations[j].width as usize;
                let values = proof_stream.dequeue()?.try_into_obligation_values()?;
                if values.len() != queries.len() * width {
                    return Err(VerificationError::IncorrectNumberOfObligationValues);
                }
                let authentication_structure = proof_stream
                    .dequeue()?
                    .try_into_authentication_structure()?;
                let inclusion_proof = MerkleTreeInclusionProof {
                    tree_height: self.obligations[j].log2_domain_length,
                    indexed_leafs: queries
                        .iter()
                        .copied()
                        .zip(values.chunks(width).map(Obligation::leaf))
                        .collect(),
                    authentication_structure,
                };
                // authenticated after the last challenge, in `read_openings`,
                // as the recursive verifier does
                round_openings.push(inclusion_proof);
                round_roots.push(self.obligations[j].root);
                member_values.push((values, width));
            }

            // the recursive verifier finds repeated points here, in the
            // barycentric weights of the member's quotient
            self.check_distinct_points(&group.members)?;
            let members = group.members.iter().map(|&j| &self.obligations[j]);
            let challenges = [XFieldElement::ONE, XFieldElement::ZERO, tau];
            let batch = QuotientBatch::new(members, challenges, group.quotient_degree_bound);

            let degree_correction_randomness = proof_stream.sample_scalars(1)[0];
            let query_points = queries.iter().map(|&q| group.point(q)).collect_vec();
            let query_values = queries
                .iter()
                .enumerate()
                .map(|(n, &q)| {
                    let x = group.domain.value(u32::try_from(q).unwrap());
                    let values = member_values
                        .iter()
                        .flat_map(|(v, w)| &v[n * w..(n + 1) * w])
                        .copied()
                        .collect_vec();
                    batch.value(x, &values)
                })
                .collect_vec();
            let quotient_batch = self.round_word_batch(
                group,
                root,
                ood_points.into_iter().chain(query_points),
                ood_values.into_iter().chain(query_values),
                degree_correction_randomness,
            );
            words.push((quotient_batch, vec![root]));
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
            round_openings,
            round_roots,
            tree_height: self.ldt_domain.len().ilog2(),
        })
    }
}

impl ObligationCheck {
    /// The openings that the obligation rounds read, in order.
    pub fn round_openings(&self) -> &[MerkleTreeInclusionProof] {
        &self.round_openings
    }

    /// Authenticate the openings that the obligation rounds read, then read the
    /// openings of the committed words at the first-round indices `indices`
    /// and authenticate them. Returns, for each index, the values in the order
    /// of `value`, and the openings in the order in which it
    /// authenticated them.
    pub fn read_openings(
        &self,
        proof_stream: &mut ProofStream,
        indices: &[usize],
    ) -> Result<(Vec<Vec<XFieldElement>>, Vec<MerkleTreeInclusionProof>), VerificationError> {
        for (opening, &root) in self.round_openings.iter().zip_eq(&self.round_roots) {
            if !opening.clone().verify(root) {
                return Err(VerificationError::ObligationAuthenticationFailure);
            }
        }

        let tree_height = self.tree_height;
        let mut columns = vec![];
        let mut openings = vec![];
        let roots = self
            .words
            .iter()
            .flat_map(|(batch, roots, _)| roots.iter().zip_eq(batch.widths()));
        for (root, width) in roots {
            let values = proof_stream.dequeue()?.try_into_obligation_values()?;
            if values.len() != indices.len() * width {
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
                    .zip(values.chunks(width).map(Obligation::leaf))
                    .collect(),
                authentication_structure,
            };
            if !inclusion_proof.clone().verify(*root) {
                return Err(VerificationError::ObligationAuthenticationFailure);
            }
            openings.push(inclusion_proof);
            columns.push((values, width));
        }
        let rows = (0..indices.len())
            .map(|i| {
                columns
                    .iter()
                    .flat_map(|(v, w)| &v[i * w..(i + 1) * w])
                    .copied()
                    .collect()
            })
            .collect();
        Ok((rows, openings))
    }

    /// `Σ_b ξ^(b+1)·h_b(x)` from the values `opened` of the committed words at
    /// `x`, as [`Self::read_openings`] returns them.
    pub(super) fn value(&self, x: BFieldElement, opened: &[XFieldElement]) -> XFieldElement {
        let mut opened = opened;
        let mut sum = XFieldElement::from(0_u64);
        for (batch, _, weight) in &self.words {
            let (values, rest) = opened.split_at(batch.widths().sum());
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
    /// direct obligation of width 2 and one obligation of width 3 with a round,
    /// whose last witness polynomial has `excess` more coefficients than its
    /// degree bound allows.
    fn added_word(excess: usize) -> (Vec<XFieldElement>, ArithmeticDomain, usize) {
        let stark = Stark::default();
        let ldt = stark.ldt(1 << 10).unwrap();
        let ldt_domain = ldt.initial_domain();
        let degree_bound = stark.ldt_degree_bound(&*ldt);
        let mut rng = rand::rng();
        let mut witness =
            |domain: ArithmeticDomain, columns: &[usize], points: usize| ObligationWitness {
                coefficients: columns
                    .iter()
                    .map(|&len| (0..len).map(|_| rng.random()).collect())
                    .collect(),
                domain_offset: domain.offset(),
                log2_domain_length: domain.len().ilog2(),
                points: (0..points).map(|_| rng.random()).collect(),
            };
        let subgroup = ArithmeticDomain::of_length(1 << 14).unwrap();
        let round_degree_bound = 1 << 10;
        let witnesses = [
            (witness(ldt_domain, &[degree_bound; 2], 2), degree_bound),
            (
                witness(
                    subgroup,
                    &[round_degree_bound, 1, round_degree_bound + excess],
                    3,
                ),
                round_degree_bound,
            ),
        ];
        let mut obligations = vec![];
        let mut commitments = vec![];
        for (witness, bound) in &witnesses {
            let (obligation, codeword, tree) = witness.commit(*bound as u32).unwrap();
            obligations.push(obligation);
            commitments.push((codeword, tree, witness.polynomials()));
        }

        let plan = ObligationPlan::new(&stark, &obligations, &*ldt).unwrap();
        assert_eq!(1, plan.direct.len());
        assert_eq!(1, plan.groups.len());
        let mut word = vec![XFieldElement::from(0_u64); ldt_domain.len()];
        let mut proof_stream = ProofStream::new();
        plan.prove(commitments, &mut proof_stream, &mut word)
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
    fn obligation_with_a_round_of_too_high_degree_adds_a_word_of_high_degree() {
        let (word, domain, degree_bound) = added_word(1);
        let degree = domain.interpolate(&word).degree();
        assert!(degree >= degree_bound as isize, "{degree} < {degree_bound}");
    }

    /// An obligation with a round is supported if and only if its quotient's
    /// degree bound `B` is at most that of the DEEP word.
    #[macro_rules_attr::apply(test)]
    fn obligation_whose_quotient_exceeds_the_deep_degree_bound_is_unsupported() {
        let stark = Stark::default();
        let ldt = stark.ldt(1 << 10).unwrap();
        let degree_bound = stark.ldt_degree_bound(&*ldt);
        let obligation = |bound: usize| Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 20,
            degree_bound: u32::try_from(bound + 1).unwrap(),
            width: 1,
            points: vec![rand::rng().random()],
            values: vec![xfe!(0)],
        };
        assert!(ObligationPlan::new(&stark, &[obligation(degree_bound)], &*ldt).is_ok());
        let plan = ObligationPlan::new(&stark, &[obligation(degree_bound + 1)], &*ldt);
        assert!(matches!(plan, Err(PlanError::Unsupported(0))));
    }

    #[macro_rules_attr::apply(test)]
    fn too_many_obligations_are_unsupported() {
        let obligation = Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 4,
            degree_bound: 8,
            width: 1,
            points: vec![xfe!([3, 1, 4])],
            values: vec![xfe!(1)],
        };
        let stark = Stark::default();
        let ldt = stark.ldt(1 << 10).unwrap();
        let obligations = vec![obligation; MAX_NUM_OBLIGATIONS + 1];
        let plan = ObligationPlan::new(&stark, &obligations, &*ldt);
        assert!(matches!(
            plan,
            Err(PlanError::Unsupported(MAX_NUM_OBLIGATIONS))
        ));
    }

    #[macro_rules_attr::apply(test)]
    #[allow(deprecated)]
    fn obligations_with_fri_are_unsupported() {
        let obligation = Obligation {
            root: Digest::default(),
            domain_offset: bfe!(1),
            log2_domain_length: 4,
            degree_bound: 8,
            width: 1,
            points: vec![xfe!([3, 1, 4])],
            values: vec![xfe!(1)],
        };
        let stark = Stark::default().with_ldt_choice(LdtChoice::Fri);
        let ldt = stark.ldt(1 << 10).unwrap();
        let plan = ObligationPlan::new(&stark, &[obligation], &*ldt);
        assert!(matches!(plan, Err(PlanError::Unsupported(0))));
    }
}
