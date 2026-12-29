use std::collections::HashSet;

use std::ops::Mul;
use std::ops::MulAssign;
use std::ops::RangeInclusive;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use itertools::Itertools;
use itertools::izip;
use ndarray::Zip;
use ndarray::prelude::*;
use num_traits::ConstOne;
use num_traits::ConstZero;
use rand::prelude::*;
use rand::random;
use rayon::prelude::*;
use serde::Deserialize;
use serde::Serialize;
use twenty_first::math::traits::FiniteField;
use twenty_first::math::traits::ModPowU64;
use twenty_first::prelude::*;

use crate::aet::AlgebraicExecutionTrace;
use crate::arithmetic_domain::ArithmeticDomain;
use crate::challenges::Challenges;
use crate::config::CacheDecision;
use crate::error::LdtParameterError;
use crate::error::ProofStreamError;
use crate::error::ProvingError;
use crate::error::U32_TO_USIZE_ERR;
use crate::error::USIZE_TO_U64_ERR;
use crate::error::VerificationError;
use crate::low_degree_test::LowDegreeTest;
use crate::low_degree_test::ProximityRegime;
#[allow(deprecated)]
use crate::low_degree_test::fri::Fri;
#[allow(deprecated)]
use crate::low_degree_test::fri::FriParameters;
use crate::low_degree_test::stir::Stir;
use crate::low_degree_test::stir::StirParameters;
use crate::ndarray_helper;
use crate::ndarray_helper::COL_AXIS;
use crate::ndarray_helper::ROW_AXIS;
use crate::profiler::profiler;
use crate::proof::Claim;
use crate::proof::Proof;
use crate::proof_item::ProofItem;
use crate::proof_stream::ProofStream;
use crate::stark::obligations::ObligationPlan;
use crate::table::RandQuotientSegments;
use crate::table::auxiliary_table::Evaluable;
use crate::table::master_table::BfeSlice;
use crate::table::master_table::LdeMemory;
use crate::table::master_table::MasterAuxTable;
use crate::table::master_table::MasterMainTable;
use crate::table::master_table::MasterTable;
use crate::table::master_table::WorkingTable;
use crate::table::master_table::all_quotients_combined;
use crate::table::master_table::all_quotients_combined_in_points;
use crate::table::master_table::evaluate_randomized_interpolant_into;
use crate::table::master_table::evaluate_randomized_interpolant_on_short_domain;
use crate::table::master_table::max_degree_with_origin;
use crate::table::master_table::merkle_leaf;
#[cfg(test)]
use crate::table::master_table::merkle_leaf_words;
use crate::table::master_table::offset_rng_seed;

/// The largest log₂ of the padded height that the verifier accepts.
///
/// With the default [`Stark`] parameters, a padded height of 2^28 already gives
/// a [FRI domain](Fri) of length 2^31. One more doubling gives a FRI domain of
/// length 2^32, for which the leaf indices of the corresponding Merkle trees
/// are no longer `u32`s.
pub(crate) const MAX_LOG2_PADDED_HEIGHT: u32 = 28;

/// The smallest log₂ of the padded height that the verifier accepts. A prover
/// never pads to less; the recursive verifier of tasm-lib needs this bound.
pub const MIN_LOG2_PADDED_HEIGHT: u32 = 8;

/// The number of segments the quotient polynomial is split into.
/// Helps keeping the low-degree test domain small.
///
/// The prover only sends, and the verifier only receives, randomized quotient
/// segments, of which there are [`NUM_RANDOMIZED_QUOTIENT_SEGMENTS`].
pub const NUM_QUOTIENT_SEGMENTS: usize = air::TARGET_DEGREE as usize;

/// The number of randomized segments the quotient polynomial is split into.
///
/// See also [`NUM_QUOTIENT_SEGMENTS`].
//
// The magic `+ 1` is due to the construction of quotient table randomization.
// Please see the specification's chapter on Zero Knowledge, section
// “Quotient Table Randomization” for additional details.
pub const NUM_RANDOMIZED_QUOTIENT_SEGMENTS: usize = NUM_QUOTIENT_SEGMENTS + 1;

/// The number of batch randomizers over the [extension field](XFieldElement)
/// used in the [`STARK`](Stark).
///
/// Integral for achieving zero-knowledge in the
/// [low-degree test](LowDegreeTest).
pub const NUM_BATCH_RANDOMIZERS: usize = 1;

/// The maximum number of rows an AIR constraint can access.
//
// This constant mostly exists to reduce the amount of magic numbers when
// deriving some internal quantities. In order to actually change the AIR's
// fan-in, significant changes to vast parts of the codebase are necessary.
const AIR_FAN_IN: usize = 2;

/// The number of out-of-domain quotient evaluations.
///
/// Note that this translates to [`AIR_FAN_IN`] as many out-of-domain
/// [main] & [aux] table rows.
///
/// [main]: MasterMainTable
/// [aux]: MasterAuxTable
//
// This constant exists for the same reasons as `AIR_FAN_IN`. The same caveats
// apply.
const NUM_OUT_OF_DOMAIN_QUOTIENTS: usize = 1;

const NUM_DEEP_CODEWORD_COMPONENTS: usize = 4;

/// Parameters for the Zero-Knowledge
/// [Scalable Transparent ARgument of Knowledge (STARK)][stark] for Triton VM.
///
/// The two core methods are [`Stark::prove`] and [`Stark::verify`].
///
/// [stark]: https://www.iacr.org/archive/crypto2019/116940201/116940201.pdf
#[non_exhaustive]
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Stark {
    /// The conjectured security level in bits.
    ///
    /// In particular, this is the soundness error of the underlying
    /// _interactive oracle proof_ (“IOP”), which
    /// - is perfectly complete, and
    /// - has soundness error 2^(-security_level).
    pub security_level: usize,

    /// The (log₂ of the) ratio between the lengths of the randomized trace
    /// domain and the [low-degree test domain](Stark::ldt).
    ///
    /// Influences runtime performance of both the prover and the verifier.
    /// If you are unsure, use 2 as a starting point (corresponding to an
    /// expansion factor of 4). Then, feel free to experiment.
    ///
    /// If set to 0, generation and verification of STARK proofs will fail.
    pub log2_ldt_expansion_factor: usize,

    /// Which [low-degree test](Self::ldt) to perform.
    ///
    /// If no preference [is given](Self::with_ldt_choice), it is
    /// [STIR](LdtChoice::Stir).
    pub ldt_choice: Option<LdtChoice>,

    /// Whether to rely on conjectured or proven proximity gap results in the
    /// [low-degree test](Self::ldt).
    ///
    /// This choice might influence the soundness of the proof system.
    /// It is recommended to use the [default](ProximityRegime::default), but
    /// you [can change it](Self::with_soundness) if you know what you're doing.
    pub soundness: ProximityRegime,

    /// The (log₂ of the) folding factor of [STIR](Stir), if it is the
    /// [low-degree test](Self::ldt).
    pub log2_stir_folding_factor: usize,
}

pub use ldt_choice::LdtChoice;

// The derived implementations mention the deprecated variant `Fri`.
#[allow(deprecated)]
mod obligations;
pub use obligations::ObligationCheck;

// The derives use the deprecated variant `Fri`.
#[allow(deprecated)]
mod ldt_choice {
    use arbitrary::Arbitrary;
    use serde::Deserialize;
    use serde::Serialize;
    use strum::Display;

    /// The choice of a supported [low-degree tests](crate::low_degree_test::LowDegreeTest).
    ///
    /// Supported are [STIR](crate::low_degree_test::stir::Stir) and
    /// [FRI](crate::low_degree_test::fri::Fri). FRI is deprecated.
    ///
    /// The default is [STIR](Self::Stir). With the default parameters, its
    /// proofs are smaller than those of FRI at every padded height, and
    /// tasm-lib's recursive verifier verifies only STIR.
    #[derive(
        Debug, Display, Copy, Clone, Eq, PartialEq, Hash, Serialize, Deserialize, Arbitrary,
    )]
    pub enum LdtChoice {
        /// Use [STIR](crate::low_degree_test::stir::Stir) as the
        /// [low-degree test](crate::low_degree_test::LowDegreeTest).
        Stir,

        /// Use [FRI](crate::low_degree_test::fri::Fri) as the
        /// [low-degree test](crate::low_degree_test::LowDegreeTest).
        #[deprecated(
            note = "STIR replaces FRI: its proofs are smaller at every padded height, \
                    and tasm-lib verifies only STIR"
        )]
        Fri,
    }
}

/// The prover for Triton VM's [zk-STARK](Stark). The core method is
/// [`prove`](Prover::prove). It is probably more convenient to call
/// [`Stark::prove`] directly.
///
/// It is possible to [set the randomness seed][seed] used for deriving all
/// prover randomness. To prevent accidental randomness re-use, the [`Prover`]
/// does not implement [`Clone`].
///
/// [seed]: Prover::set_randomness_seed_which_may_break_zero_knowledge
#[expect(missing_copy_implementations)]
#[derive(Debug, Eq, PartialEq, Arbitrary)]
pub struct Prover {
    parameters: Stark,

    /// The seed for all randomness used while [proving][Stark::prove].
    ///
    /// For Triton VM's proofs to be zero knowledge, this seed must be sampled
    /// uniformly at random, and independently of all other input. No
    /// information about it must reach the verifier.
    randomness_seed: <StdRng as SeedableRng>::Seed,

    /// The smallest padded height of a proof: the padded height is the larger
    /// of the [AET][AlgebraicExecutionTrace]'s and the power of two at least
    /// this. Default 0. See [`Prover::set_min_padded_height`].
    min_padded_height: usize,
}

/// The verifier for Triton VM's [zs-STARK](Stark). The core method is
/// [`verify`](Verifier::verify). It is probably more convenient to call
/// [`Stark::verify`] directly.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Hash, Serialize, Deserialize, Arbitrary)]
pub struct Verifier {
    parameters: Stark,
}

/// The domains used by the [Prover].
///
/// Triton VM's STARK prover & verifier heavily rely on the
/// [Schwartz-Zippel Lemma][lemma]. Therefore, they use polynomials extensively.
/// In order to lower the concrete computational cost, these polynomials are
/// usually represented in value form as opposed to monomial coefficient
/// form, _i.e._, they are usually codewords. To reduce computational costs and
/// memory requirements even further, both the prover and the verifier generally
/// represent a polynomial using the shortest possible codewords. For a
/// polynomial of degree _n_, the shortest possible codeword has _n + 1_
/// entries.
///
/// Using the shortest possible codewords means that the
/// [arithmetic domains](ArithmeticDomain) associated with those codewords have
/// different lengths. Also for performance reasons, the lengths of all
/// arithmetic domains are powers of two. If _n + 1_ is not a power of two, the
/// next power of two is used. This allows efficient interpolation (and
/// evaluation) using the (inverse) [Number Theoretic Transform (NTT)][ntt].
///
/// The most important of these domains are contained in this struct. In some
/// cases, a domain _could_ be replaced by another existing, longer domain to
/// achieve the same functionality in principle. These instances are pointed
/// out in the fields' documentation below.
///
/// [lemma]: https://dl.acm.org/doi/pdf/10.1145/322217.322225
/// [ntt]: twenty_first::math::ntt::ntt
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ProverDomains {
    /// One of the most central domains.
    /// Its length is dictated by the [AET][AlgebraicExecutionTrace]: must be at
    /// least as long as the tallest column in the AET.
    pub trace: ArithmeticDomain,

    /// Derived from the trace domain. Long enough to account for trace
    /// randomizers in addition to the trace. The trace randomizers are required
    /// for zero-knowledge.
    ///
    /// For the current approach to trace randomizers to work, the randomized
    /// trace domain must be _exactly_ twice as long as the trace domain. If the
    /// number of trace randomizers exceeds the length of the trace, this bumps
    /// the length of the trace domain.
    pub randomized_trace: ArithmeticDomain,

    /// This domain is _just_ large enough to perform all the necessary
    /// computations on polynomials. Concretely, the maximal degree of a
    /// polynomial over the quotient domain is at most only slightly larger than
    /// the maximal degree allowed in the STARK proof, and could be equal. This
    /// makes computation for the prover as fast as possible.
    pub quotient: ArithmeticDomain,

    /// If the quotient has (slightly) more coefficients than the
    /// [quotient domain](ProverDomains::quotient) has points, the quotient's
    /// values on the quotient domain do not determine it. The missing
    /// information is the quotient's values on this (short) domain, which is
    /// disjoint from the quotient domain and has at least as many points as
    /// the quotient has excess coefficients.
    ///
    /// See [`Prover::quotient_segments_from_codeword`] for the details.
    pub quotient_overflow: Option<ArithmeticDomain>,

    /// The initial domain of the low-degree test.
    ///
    /// This domain coincides with the target domain of the
    /// [LDE step](MasterTable::maybe_low_degree_extend_all_columns_into) and,
    /// consequently, all committed codewords are defined over this domain.
    ///
    /// See also [Stark::ldt] and [LowDegreeTest::initial_domain].
    pub ldt: ArithmeticDomain,
}

impl ProverDomains {
    pub fn derive(
        padded_height: usize,
        num_trace_randomizers: usize,
        ldt_domain: ArithmeticDomain,
        max_degree: isize,
    ) -> Self {
        let randomized_trace_len =
            Stark::randomized_trace_len(padded_height, num_trace_randomizers);
        let randomized_trace_domain = ArithmeticDomain::of_length(randomized_trace_len).unwrap();
        let trace_domain = randomized_trace_domain.pow(2).unwrap();

        let max_degree = usize::try_from(max_degree).expect("AIR should constrain the VM");
        let quotient_domain_length = max_degree.next_power_of_two();
        let quotient_domain = ArithmeticDomain::of_length(quotient_domain_length)
            .unwrap()
            .with_offset(ldt_domain.offset());

        let (quotient_domain, quotient_overflow_domain) = Self::short_quotient_domains(
            padded_height,
            num_trace_randomizers,
            trace_domain,
            quotient_domain,
            ldt_domain,
        )
        .unwrap_or((quotient_domain, None));

        Self {
            trace: trace_domain,
            randomized_trace: randomized_trace_domain,
            quotient: quotient_domain,
            quotient_overflow: quotient_overflow_domain,
            ldt: ldt_domain,
        }
    }

    /// A quotient domain that is shorter than the given one, if there is any,
    /// together with the corresponding
    /// [overflow domain](ProverDomains::quotient_overflow).
    ///
    /// The given quotient domain is long enough for constraints over
    /// polynomials whose degree is one less than the length of the randomized
    /// trace domain. The actual degree of the constrained trace polynomials
    /// is [lower][degree]. For traces of non-trivial length, this means that
    /// the quotient has only slightly more than half as many coefficients as
    /// the given quotient domain has points.
    ///
    /// [degree]: Stark::max_constrained_trace_polynomial_degree
    fn short_quotient_domains(
        padded_height: usize,
        num_trace_randomizers: usize,
        trace_domain: ArithmeticDomain,
        quotient_domain: ArithmeticDomain,
        ldt_domain: ArithmeticDomain,
    ) -> Option<(ArithmeticDomain, Option<ArithmeticDomain>)> {
        /// The overflow domain is at least this many times shorter than the
        /// quotient domain; otherwise, shortening the latter does not pay
        /// off: handling the overflow has a fixed cost, which matters for the
        /// shortest traces, in particular with many threads.
        const MIN_LEN_RATIO: usize = 32;

        if trace_domain.len() != padded_height {
            return None;
        }

        let trace_polynomial_degree =
            Stark::max_constrained_trace_polynomial_degree(padded_height, num_trace_randomizers);
        let trace_polynomial_degree = isize::try_from(trace_polynomial_degree).ok()?;
        let max_degree = max_degree_with_origin(trace_polynomial_degree, padded_height).degree;
        let num_coefficients = usize::try_from(max_degree).ok()? + 1;

        // the largest power of two that is not greater
        let short_len = (num_coefficients / 2 + 1).next_power_of_two();
        let overflow_len = (num_coefficients - short_len).next_power_of_two();
        let has_overflow = num_coefficients > short_len;
        let short_len = if has_overflow && overflow_len * MIN_LEN_RATIO > short_len {
            num_coefficients.next_power_of_two()
        } else {
            short_len
        };
        if short_len >= quotient_domain.len() {
            return None;
        }
        let short_domain = ArithmeticDomain::of_length(short_len)
            .ok()?
            .with_offset(quotient_domain.offset());
        if num_coefficients <= short_len {
            return Some((short_domain, None));
        }

        // The overflow domain's points are points of the low-degree test domain, which
        // allows looking up the trace polynomials' values there. They are
        // also evaluated from the trace polynomials' coefficients, which
        // requires the trace zerofier to be constant on the overflow domain.
        let double_len = 2 * short_len;
        if ldt_domain.offset() != quotient_domain.offset()
            || !ldt_domain.len().is_multiple_of(double_len)
            || !trace_domain.len().is_multiple_of(overflow_len)
        {
            return None;
        }
        let exponent = u64::try_from(ldt_domain.len() / double_len).expect(USIZE_TO_U64_ERR);
        let overflow_domain_offset = ldt_domain.offset() * ldt_domain.generator().mod_pow(exponent);
        let overflow_domain = ArithmeticDomain::of_length(overflow_len)
            .ok()?
            .with_offset(overflow_domain_offset);

        Some((short_domain, Some(overflow_domain)))
    }
}

impl Prover {
    /// A [`Prover`] with a sane [randomness seed][seed].
    ///
    /// [seed]: Prover::set_randomness_seed_which_may_break_zero_knowledge
    pub fn new(parameters: Stark) -> Self {
        Self {
            parameters,
            randomness_seed: random(),
            min_padded_height: 0,
        }
    }

    /// Pad every proof to at least `min_padded_height` rows, rounded up to a
    /// power of two. A proof that carries obligations needs this if their
    /// domain is that of a larger padded height than its trace has: the
    /// obligations are then direct instead of unsupported. Padding rows are
    /// constrained like any other, and the verifier reads the padded height
    /// from the proof, so it needs no change.
    #[must_use]
    pub fn set_min_padded_height(mut self, min_padded_height: usize) -> Self {
        self.min_padded_height = min_padded_height;
        self
    }

    /// Manually set the seed for the randomness used during
    /// [proving](Self::prove). This makes the generated [proof](Proof)
    /// deterministic.
    ///
    /// # WARNING!
    ///
    /// Careless use of this method can break Zero-Knowledge of Triton VM. In
    /// particular, the [verifier](Stark::verify) must learn nothing about the
    /// supplied seed, must be unable to influence the supplied seed, and must
    /// be unable to guess anything about the supplied seed. The latter
    /// implies that whatever source of randomness is chosen must have
    /// sufficient entropy.
    ///
    /// ### If in doubt, don't use this method.
    //
    // Even though this method can be used to disable or cripple one of the
    // core promises of Triton VM, it is not marked `unsafe` because it is
    // always _memory_ safe. See also:
    // https://doc.rust-lang.org/std/keyword.unsafe.html
    //
    // The length of the name is intended to discourage use.
    #[must_use]
    pub fn set_randomness_seed_which_may_break_zero_knowledge(
        mut self,
        seed: <StdRng as SeedableRng>::Seed,
    ) -> Self {
        self.randomness_seed = seed;
        self
    }

    /// Fail early instead of producing a proof that the verifier would reject.
    /// See [`MAX_LOG2_PADDED_HEIGHT`].
    fn ensure_verifiable_padded_height(padded_height: usize) -> Result<(), ProvingError> {
        let log2_padded_height = padded_height.ilog2();
        if log2_padded_height > MAX_LOG2_PADDED_HEIGHT {
            return Err(ProvingError::PaddedHeightTooLarge { log2_padded_height });
        }
        Ok(())
    }

    /// See also [`Stark::prove`].
    pub fn prove(
        self,
        claim: &Claim,
        aet: &AlgebraicExecutionTrace,
    ) -> Result<Proof, ProvingError> {
        profiler!(start "Fiat-Shamir: claim" ("hash"));
        let mut proof_stream = ProofStream::new();
        proof_stream.alter_fiat_shamir_state_with(claim);
        profiler!(stop "Fiat-Shamir: claim");

        profiler!(start "derive additional parameters");
        let padded_height = aet
            .padded_height()
            .max(self.min_padded_height.next_power_of_two());
        Self::ensure_verifiable_padded_height(padded_height)?;
        let ldt = self.parameters.ldt(padded_height)?;
        let num_trace_randomizers = Stark::num_trace_randomizers(&*ldt);
        let max_degree = self
            .parameters
            .max_degree(padded_height, num_trace_randomizers);
        let domains = ProverDomains::derive(
            padded_height,
            num_trace_randomizers,
            ldt.initial_domain(),
            max_degree,
        );
        proof_stream.enqueue(ProofItem::Log2PaddedHeight(padded_height.ilog2()));
        profiler!(stop "derive additional parameters");

        // Reserving the memory for the low-degree-extended tables early
        // makes it available faster once it is needed.
        //
        // If no cache decision could be made now, it is made when allocating
        // memory for the tables. If this fails, the prover will not cache.
        // That attempt must not come early: it could succeed by taking the
        // memory the trace tables need, whose allocation cannot fail
        // gracefully. Trying after the respective trace table exists lets
        // the prover fall back to not caching instead.
        let cache_decision = Self::lde_trace_cache_decision(domains);
        let reserve_early = cache_decision.is_some();
        let lde_num_rows = domains.quotient.len().max(domains.ldt.len());
        let reserve_main_lde_memory =
            || LdeMemory::reserve(lde_num_rows * MasterMainTable::NUM_COLUMNS, cache_decision);
        let reserve_aux_lde_memory =
            || LdeMemory::reserve(lde_num_rows * MasterAuxTable::NUM_COLUMNS, cache_decision);
        let main_lde_memory = reserve_early.then(reserve_main_lde_memory).flatten();

        profiler!(start "main tables");
        profiler!(start "create" ("gen"));
        let mut master_main_table =
            MasterMainTable::new(aet, domains, num_trace_randomizers, self.randomness_seed);
        profiler!(stop "create");

        profiler!(start "pad" ("gen"));
        master_main_table.pad();
        profiler!(stop "pad");

        let main_lde_memory = if reserve_early {
            main_lde_memory
        } else {
            reserve_main_lde_memory()
        };
        master_main_table.maybe_low_degree_extend_all_columns_into(main_lde_memory);

        let aux_lde_memory = reserve_early.then(reserve_aux_lde_memory).flatten();

        profiler!(start "Merkle tree");
        let main_merkle_tree = master_main_table.merkle_tree();
        profiler!(stop "Merkle tree");

        profiler!(start "Fiat-Shamir" ("hash"));
        proof_stream.enqueue(ProofItem::MerkleRoot(main_merkle_tree.root()));
        let challenges = proof_stream.sample_scalars(Challenges::SAMPLE_COUNT);
        let challenges = Challenges::new(challenges, claim);
        profiler!(stop "Fiat-Shamir");

        profiler!(start "extend" ("gen"));
        let mut master_aux_table = master_main_table.extend(&challenges);
        profiler!(stop "extend");
        profiler!(stop "main tables");

        profiler!(start "aux tables");
        let aux_lde_memory = if reserve_early {
            aux_lde_memory
        } else {
            reserve_aux_lde_memory()
        };
        master_aux_table.maybe_low_degree_extend_all_columns_into(aux_lde_memory);

        // Without cached low-degree extensions, everything from here on works
        // with the trace interpolants; the auxiliary trace itself is not
        // needed anymore.
        let lde_is_cached = master_main_table.ldt_domain_table().is_some()
            && master_aux_table.ldt_domain_table().is_some();
        if !lde_is_cached {
            profiler!(start "interpolate" ("LDE"));
            master_aux_table.interpolate_trace();
            profiler!(stop "interpolate");
        }

        profiler!(start "Merkle tree");
        let aux_merkle_tree = master_aux_table.merkle_tree();
        profiler!(stop "Merkle tree");

        profiler!(start "Fiat-Shamir" ("hash"));
        proof_stream.enqueue(ProofItem::MerkleRoot(aux_merkle_tree.root()));

        // Get the weights with which to compress the many quotients into one:
        // the powers of one sampled indeterminate.
        let quotient_combination_weights = powers_of(
            proof_stream.sample_scalars(1)[0],
            MasterAuxTable::NUM_CONSTRAINTS,
        );
        profiler!(stop "Fiat-Shamir");
        profiler!(stop "aux tables");

        // Neither is the main trace, now that the auxiliary table exists.
        if !lde_is_cached {
            profiler!(start "interpolate" ("LDE"));
            master_main_table.interpolate_trace();
            profiler!(stop "interpolate");
        }

        let quotient_segment_polynomials = Self::compute_quotient_segments(
            &mut master_main_table,
            &mut master_aux_table,
            &challenges,
            &quotient_combination_weights,
        );

        profiler!(start "randomize quotient segments");
        let (
            ldt_domain_randomized_quotient_segment_codewords,
            randomized_quotient_segment_polynomials,
        ) = self.randomize_quotient_segments(
            domains.ldt,
            num_trace_randomizers,
            quotient_segment_polynomials,
        );
        profiler!(stop "randomize quotient segments");

        profiler!(start "hash rows of randomized quotient segments" ("hash"));
        // for column-major matrices, `XFieldElement::bfe_slice` does not work
        let xfe_row_as_bfes = |row: ArrayView1<XFieldElement>| {
            let mut bfes = Vec::with_capacity(row.len() * x_field_element::EXTENSION_DEGREE);
            for xfe in row {
                bfes.extend_from_slice(&xfe.coefficients);
            }
            bfes
        };
        let randomized_quotient_segments_rows = ldt_domain_randomized_quotient_segment_codewords
            .axis_iter(ROW_AXIS)
            .into_par_iter();
        let hash_row = |row: ArrayView1<XFieldElement>| {
            let row_as_bfes = xfe_row_as_bfes(row);
            Tip5::hash_varlen(&row_as_bfes)
        };
        let ldt_domain_randomized_quotient_segment_codewords_digests =
            randomized_quotient_segments_rows
                .map(hash_row)
                .collect::<Vec<_>>();
        profiler!(stop "hash rows of randomized quotient segments");
        profiler!(start "Merkle tree" ("hash"));
        let quot_merkle_tree =
            MerkleTree::par_new(&ldt_domain_randomized_quotient_segment_codewords_digests)?;
        let quot_merkle_tree_root = quot_merkle_tree.root();
        proof_stream.enqueue(ProofItem::MerkleRoot(quot_merkle_tree_root));
        profiler!(stop "Merkle tree");

        debug_assert_eq!(domains.ldt.len(), quot_merkle_tree.num_leafs());

        profiler!(start "out-of-domain rows");
        let trace_domain_generator = master_main_table.domains().trace.generator();
        let out_of_domain_point_curr_row = Stark::sample_out_of_domain_point(&mut proof_stream);
        let out_of_domain_point_next_row = trace_domain_generator * out_of_domain_point_curr_row;

        let out_of_domain_points = [out_of_domain_point_curr_row, out_of_domain_point_next_row];
        let [ood_main_row, ood_next_main_row] = master_main_table
            .out_of_domain_rows(&out_of_domain_points)
            .try_into()
            .unwrap();
        let [ood_aux_row, ood_next_aux_row] = master_aux_table
            .out_of_domain_rows(&out_of_domain_points)
            .try_into()
            .unwrap();

        let ood_main_row = MasterMainTable::try_to_main_row(ood_main_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainMainRow(Box::new(ood_main_row)));
        let ood_aux_row = MasterAuxTable::try_to_aux_row(ood_aux_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainAuxRow(Box::new(ood_aux_row)));
        let ood_next_main_row = MasterMainTable::try_to_main_row(ood_next_main_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainMainRow(Box::new(ood_next_main_row)));
        let ood_next_aux_row = MasterAuxTable::try_to_aux_row(ood_next_aux_row)?;
        proof_stream.enqueue(ProofItem::OutOfDomainAuxRow(Box::new(ood_next_aux_row)));

        // The following two out-of-domain rows help achieve zero-knowledge for
        // the quotient table. Identifiers `p` and `r` are as in the
        // specification's chapter on Zero-Knowledge.
        let [ref randomized_quot_segment_polys_for_p @ .., ref _last] =
            randomized_quotient_segment_polynomials;
        let ood_point_curr_row_pow_num_segments =
            out_of_domain_point_curr_row.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        let randomized_quot_segment_ood_row_for_p = randomized_quot_segment_polys_for_p
            .par_iter()
            .map(|poly| poly.par_evaluate(ood_point_curr_row_pow_num_segments))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        proof_stream.enqueue(ProofItem::OutOfDomainQuotientSegments(
            randomized_quot_segment_ood_row_for_p,
        ));

        let [ref _first, ref randomized_quot_segment_polys_for_r @ ..] =
            randomized_quotient_segment_polynomials;
        let ood_point_curr_row_times_zeta_pow_num_segments =
            (out_of_domain_point_curr_row * Stark::ZETA).mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        let randomized_quot_segment_ood_row_for_r = randomized_quot_segment_polys_for_r
            .par_iter()
            .map(|poly| poly.par_evaluate(ood_point_curr_row_times_zeta_pow_num_segments))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        proof_stream.enqueue(ProofItem::OutOfDomainQuotientSegments(
            randomized_quot_segment_ood_row_for_r,
        ));
        profiler!(stop "out-of-domain rows");

        profiler!(start "Fiat-Shamir" ("hash"));
        let weights = LinearCombinationWeights::sample(&mut proof_stream);
        profiler!(stop "Fiat-Shamir");

        // Computing the combination codeword on the quotient domain and
        // low-degree extending it afterwards only pays off if the quotient
        // domain is considerably shorter than the low-degree test domain: the extension
        // costs about as much as it saves if the low-degree test domain is twice as long.
        let ldt_domain_is_short_domain = domains.ldt.len() <= 2 * domains.quotient.len();
        let short_domain = if ldt_domain_is_short_domain {
            domains.ldt
        } else {
            domains.quotient
        };

        profiler!(start "linear combination");
        profiler!(start "main" ("CC"));
        let main_combination_poly = master_main_table.weighted_sum_of_columns(weights.main);
        profiler!(stop "main");

        profiler!(start "aux" ("CC"));
        let aux_combination_poly = master_aux_table.weighted_sum_of_columns(weights.aux);
        let main_and_aux_combination_polynomial = par_linear_combination(
            main_combination_poly,
            XFieldElement::ONE,
            &[&aux_combination_poly],
            &[XFieldElement::ONE],
        );
        drop(aux_combination_poly);
        profiler!(stop "aux");

        profiler!(start "quotient" ("CC"));
        let [
            first_rand_seg_quot_poly,
            middle_rand_seg_quot_polys @ ..,
            last_rand_seg_quot_poly,
        ] = randomized_quotient_segment_polynomials;
        // Every combination is computed in the buffer of a polynomial it
        // replaces, which keeps the peak memory at the segments themselves.
        let quot_segment_weights = weights.quot_segments.as_slice().unwrap();
        let [middle_weights @ .., last_weight] = &quot_segment_weights[1..] else {
            unreachable!("there are at least two quotient segments")
        };
        let mut middle_rand_seg_quot_polys = middle_rand_seg_quot_polys.into_iter();
        let first_middle_rand_seg_quot_poly = middle_rand_seg_quot_polys.next().unwrap();
        let other_middle_rand_seg_quot_polys = middle_rand_seg_quot_polys.collect_vec();
        let shared_randomized_quotient_segments_combination_polynomial = par_linear_combination(
            first_middle_rand_seg_quot_poly,
            middle_weights[0],
            &other_middle_rand_seg_quot_polys.iter().collect_vec(),
            &middle_weights[1..],
        );
        drop(other_middle_rand_seg_quot_polys);
        let randomized_quotient_segments_ood_poly_p = par_linear_combination(
            first_rand_seg_quot_poly,
            quot_segment_weights[0],
            &[&shared_randomized_quotient_segments_combination_polynomial],
            &[XFieldElement::ONE],
        );
        let randomized_quotient_segments_ood_poly_r = par_linear_combination(
            shared_randomized_quotient_segments_combination_polynomial,
            XFieldElement::ONE,
            &[&last_rand_seg_quot_poly],
            &[*last_weight],
        );
        drop(last_rand_seg_quot_poly);
        profiler!(stop "quotient");

        // A single evaluation does not keep all threads busy, even though it
        // is parallelized internally. Hence, the three polynomials are
        // evaluated concurrently.
        profiler!(start "evaluate" ("LDE"));
        let (
            main_and_aux_codeword,
            (
                randomized_quotient_segments_ood_codeword_p,
                randomized_quotient_segments_ood_codeword_r,
            ),
        ) = rayon::join(
            || short_domain.par_evaluate(&main_and_aux_combination_polynomial),
            || {
                rayon::join(
                    || short_domain.par_evaluate(&randomized_quotient_segments_ood_poly_p),
                    || short_domain.par_evaluate(&randomized_quotient_segments_ood_poly_r),
                )
            },
        );
        profiler!(stop "evaluate");

        profiler!(stop "linear combination");

        profiler!(start "DEEP");
        // There are (at least) two possible ways to perform the DEEP update.
        // 1. The one used here, where main & aux codewords are DEEP'd twice:
        //    once with the out-of- domain point for the current row (i.e., α)
        //    and once using the out-of-domain point for the next row
        //    (i.e., ω·α). The DEEP update's denominator is a degree-1
        //    polynomial in both cases, namely (ω^i - α) and (ω^i - ω·α)
        //    respectively.
        // 2. One where the main & aux codewords are DEEP'd only once, using the
        //    degree-2 polynomial (ω^i - α)·(ω^i - ω·α) as the denominator. This
        //    requires a linear interpolation in the numerator:
        //    b(ω^i) - i((b(α), α) + (b(ω·α), ω·α))(w^i).
        //
        // In either case, the DEEP'd quotient polynomial is an additional
        // summand for the combination codeword: (q(ω^i) - q(α)) / (ω^i - α).
        // All (three or two) summands are weighted and summed to form the
        // combination codeword. The weights are sampled through the Fiat-Shamir
        // heuristic.
        //
        // Both approaches are sound. The first approach is more efficient, as
        // it requires fewer operations.
        //
        // The summands are never materialized as codewords of their own: the
        // combination codeword is computed in a single pass, see
        // [`Self::deep_codeword`].
        profiler!(start "out-of-domain values");
        let out_of_domain_curr_row_main_and_aux_value =
            main_and_aux_combination_polynomial.par_evaluate(out_of_domain_point_curr_row);
        let out_of_domain_next_row_main_and_aux_value =
            main_and_aux_combination_polynomial.par_evaluate(out_of_domain_point_next_row);
        let out_of_domain_curr_row_pow_num_segments_rand_quot_segments_value =
            randomized_quotient_segments_ood_poly_p
                .par_evaluate(ood_point_curr_row_pow_num_segments);
        let out_of_domain_curr_row_times_zeta_pow_num_segments_rand_quot_segments_value =
            randomized_quotient_segments_ood_poly_r
                .par_evaluate(ood_point_curr_row_times_zeta_pow_num_segments);
        profiler!(stop "out-of-domain values");

        profiler!(start "sum" ("CC"));
        let deep_weights = weights.deep.as_slice().unwrap();
        let deep_codeword_components: [_; NUM_DEEP_CODEWORD_COMPONENTS] = [
            DeepCodewordComponent {
                codeword: &main_and_aux_codeword,
                out_of_domain_point: out_of_domain_point_curr_row,
                out_of_domain_value: out_of_domain_curr_row_main_and_aux_value,
                weight: deep_weights[0],
            },
            DeepCodewordComponent {
                codeword: &main_and_aux_codeword,
                out_of_domain_point: out_of_domain_point_next_row,
                out_of_domain_value: out_of_domain_next_row_main_and_aux_value,
                weight: deep_weights[1],
            },
            DeepCodewordComponent {
                codeword: &randomized_quotient_segments_ood_codeword_p,
                out_of_domain_point: ood_point_curr_row_pow_num_segments,
                out_of_domain_value:
                    out_of_domain_curr_row_pow_num_segments_rand_quot_segments_value,
                weight: deep_weights[2],
            },
            DeepCodewordComponent {
                codeword: &randomized_quotient_segments_ood_codeword_r,
                out_of_domain_point: ood_point_curr_row_times_zeta_pow_num_segments,
                out_of_domain_value:
                    out_of_domain_curr_row_times_zeta_pow_num_segments_rand_quot_segments_value,
                weight: deep_weights[3],
            },
        ];
        let deep_codeword = Self::deep_codeword(short_domain, deep_codeword_components);
        profiler!(stop "sum");
        profiler!(stop "DEEP");

        let mut combination_codeword = if ldt_domain_is_short_domain {
            deep_codeword
        } else {
            profiler!(start "combined DEEP polynomial LDE" ("LDE"));
            let deep_codeword = domains
                .ldt
                .par_evaluate(&domains.quotient.par_interpolate(&deep_codeword));
            profiler!(stop "combined DEEP polynomial LDE");
            deep_codeword
        };
        assert_eq!(domains.ldt.len(), combination_codeword.len());

        profiler!(start "obligations");
        let obligation_openings = if claim.obligations.is_empty() {
            vec![]
        } else {
            let plan = ObligationPlan::new(&self.parameters, &claim.obligations, &*ldt)?;
            profiler!(start "commit to the witnesses");
            let commitments = self.obligation_commitments(claim, aet)?;
            profiler!(stop "commit to the witnesses");
            profiler!(start "rounds");
            let openings = plan.prove(commitments, &mut proof_stream, &mut combination_codeword)?;
            profiler!(stop "rounds");
            openings
        };
        profiler!(stop "obligations");

        profiler!(start "low-degree test");
        let revealed_current_row_indices =
            ldt.prove_owned(combination_codeword, &mut proof_stream)?;
        profiler!(stop "low-degree test");

        let in_domain_points = revealed_current_row_indices
            .iter()
            .map(|&i| domains.ldt.value(u32::try_from(i).unwrap()));
        if Self::zero_knowledge_is_violated(out_of_domain_point_curr_row, in_domain_points) {
            return Err(ProvingError::ZeroKnowledgeViolation);
        }

        profiler!(start "open trace leafs");
        // Open leafs of zipped codewords at indicated positions
        let main_row_err = |row: Vec<_>| ProvingError::TableRowConversionError {
            expected_len: MasterMainTable::NUM_COLUMNS,
            actual_len: row.len(),
        };
        let revealed_main_elems = master_main_table
            .reveal_rows(&revealed_current_row_indices)
            .into_iter()
            .map(|row| row.try_into().map_err(main_row_err))
            .try_collect()?;
        let base_authentication_structure =
            main_merkle_tree.authentication_structure(&revealed_current_row_indices)?;
        proof_stream.enqueue(ProofItem::MasterMainTableRows(revealed_main_elems));
        proof_stream.enqueue(ProofItem::AuthenticationStructure(
            base_authentication_structure,
        ));

        let aux_row_err = |row: Vec<_>| ProvingError::TableRowConversionError {
            expected_len: MasterAuxTable::NUM_COLUMNS,
            actual_len: row.len(),
        };
        let revealed_aux_elems = master_aux_table
            .reveal_rows(&revealed_current_row_indices)
            .into_iter()
            .map(|row| row.try_into().map_err(aux_row_err))
            .try_collect()?;
        let aux_authentication_structure =
            aux_merkle_tree.authentication_structure(&revealed_current_row_indices)?;
        proof_stream.enqueue(ProofItem::MasterAuxTableRows(revealed_aux_elems));
        proof_stream.enqueue(ProofItem::AuthenticationStructure(
            aux_authentication_structure,
        ));

        // Open quotient & combination codewords at the same positions as
        // main & aux codewords.
        let into_fixed_width_row =
            |row: ArrayView1<_>| -> RandQuotientSegments { row.to_vec().try_into().unwrap() };
        let revealed_quotient_segments_rows = revealed_current_row_indices
            .iter()
            .map(|&i| ldt_domain_randomized_quotient_segment_codewords.row(i))
            .map(into_fixed_width_row)
            .collect_vec();
        let revealed_quotient_authentication_structure =
            quot_merkle_tree.authentication_structure(&revealed_current_row_indices)?;
        proof_stream.enqueue(ProofItem::QuotientSegmentsElements(
            revealed_quotient_segments_rows,
        ));
        proof_stream.enqueue(ProofItem::AuthenticationStructure(
            revealed_quotient_authentication_structure,
        ));
        profiler!(stop "open trace leafs");

        profiler!(start "open obligations");
        for (rows, merkle_tree) in obligation_openings {
            let values = revealed_current_row_indices
                .iter()
                .flat_map(|&i| rows.row(i))
                .collect();
            let authentication_structure =
                merkle_tree.authentication_structure(&revealed_current_row_indices)?;
            proof_stream.enqueue(ProofItem::ObligationValues(values));
            proof_stream.enqueue(ProofItem::AuthenticationStructure(authentication_structure));
        }
        profiler!(stop "open obligations");

        Ok(proof_stream.into())
    }

    /// The codewords, the Merkle tree and the polynomials of each of the claim's
    /// obligations, from the witnesses in the execution trace. Fails if an
    /// obligation does not match its witness.
    fn obligation_commitments(
        &self,
        claim: &Claim,
        aet: &AlgebraicExecutionTrace,
    ) -> Result<Vec<obligations::Commitment>, ProvingError> {
        let witnesses = &aet.obligation_witnesses;
        if witnesses.len() != claim.obligations.len() {
            return Err(ProvingError::ObligationWitnessCountMismatch {
                witnesses: witnesses.len(),
                obligations: claim.obligations.len(),
            });
        }
        claim
            .obligations
            .iter()
            .zip(witnesses)
            .enumerate()
            .map(|(j, (obligation, witness))| {
                let mismatch = || ProvingError::ObligationWitnessMismatch(j);
                let degree_bound = obligation.degree_bound as usize;
                if witness.coefficients.iter().any(|c| c.len() > degree_bound) {
                    return Err(mismatch());
                }
                let (expected, rows, merkle_tree) = witness
                    .commit(obligation.degree_bound)
                    .ok_or_else(mismatch)?;
                if &expected != obligation {
                    return Err(mismatch());
                }
                Ok((rows, merkle_tree, witness.polynomials()))
            })
            .collect()
    }

    /// Whether to cache the low-degree extended trace, unless configured
    /// explicitly: only if the memory available to this process suffices.
    ///
    /// The decision is made once for both tables since caching only one of
    /// them does not help; see [`Self::compute_quotient_segments`].
    fn lde_trace_cache_decision(domains: ProverDomains) -> Option<CacheDecision> {
        if let Some(decision) = crate::config::cache_lde_trace() {
            return Some(decision);
        }

        // Compute in `u64` as usize may overflow on 32-bit machines.
        let num_rows = domains.quotient.len().max(domains.ldt.len()) as u64;
        let bytes_per_row = (MasterMainTable::NUM_COLUMNS * size_of::<BFieldElement>()
            + MasterAuxTable::NUM_COLUMNS * size_of::<XFieldElement>())
            as u64;
        let cache_bytes = num_rows.saturating_mul(bytes_per_row);

        // The rest of proof generation needs memory, too: for a padded height
        // of 2^21, the peak memory consumption is 1.3 times the size of the
        // cached tables. Leave some margin.
        let required_bytes = cache_bytes.saturating_mul(3) / 2;

        // The decision is made before the main table's trace is allocated.
        let trace_bytes = (domains.trace.len() as u64)
            .saturating_mul((MasterMainTable::NUM_COLUMNS * size_of::<BFieldElement>()) as u64);
        let required_bytes = required_bytes.saturating_add(trace_bytes);
        crate::config::automatic_lde_trace_caching(required_bytes)
    }

    fn compute_quotient_segments(
        main_table: &mut MasterMainTable,
        aux_table: &mut MasterAuxTable,
        challenges: &Challenges,
        quotient_combination_weights: &[XFieldElement],
    ) -> [Polynomial<'static, XFieldElement>; NUM_QUOTIENT_SEGMENTS] {
        // The quotient domain is only long enough if the constrained trace
        // polynomials are of the degree it has been derived for.
        let max_trace_polynomial_degree = Stark::max_constrained_trace_polynomial_degree(
            main_table.domains().trace.len(),
            main_table.num_trace_randomizers(),
        );
        assert!(
            main_table.max_constrained_trace_polynomial_degree() <= max_trace_polynomial_degree
        );
        assert!(aux_table.max_constrained_trace_polynomial_degree() <= max_trace_polynomial_degree);

        let (Some(main_quotient_domain_codewords), Some(aux_quotient_domain_codewords)) = (
            main_table.quotient_domain_table(),
            aux_table.quotient_domain_table(),
        ) else {
            // The decision to cache the quotient domain main table can be
            // independent of the decision to cache the quotient domain
            // auxiliary table. Additionally, available memory is affected by
            // other running programs. Together, this may result in one table
            // being cached while the other is not. To compute the quotients,
            // either both or neither are needed.[^1] For peak memory
            // consumption, it is beneficial to clear any unused cache.
            //
            // Discarding the cache incurs a performance penalty later, when
            // revealing the rows indicated by the low-degree test. This is an
            // acceptable tradeoff: Executing this very code path means that in
            // the current environment, peak memory usage is a concern. Running
            // out of memory results in abnormal termination of the prover.
            // Slower execution is an acceptable price for normal termination.
            //
            // [^1]: Code using exactly one cache _could_ exist, but oh! the
            //       engineering.
            main_table.clear_cache();
            aux_table.clear_cache();

            profiler!(start "quotient calculation (just-in-time)");
            let quotient_segment_polynomials = Self::compute_quotient_segments_with_jit_lde(
                main_table,
                aux_table,
                challenges,
                quotient_combination_weights,
            );
            profiler!(stop "quotient calculation (just-in-time)");

            return quotient_segment_polynomials;
        };

        profiler!(start "quotient calculation (cached)" ("CC"));
        let domains = main_table.domains();
        let quotient_codeword = all_quotients_combined(
            main_quotient_domain_codewords,
            aux_quotient_domain_codewords,
            domains.trace,
            domains.quotient,
            challenges,
            quotient_combination_weights,
        );
        assert_eq!(domains.quotient.len(), quotient_codeword.len());

        // The overflow domain's points are points of the low-degree test domain: the rows
        // in those points are cached, too.
        let overflow = domains.quotient_overflow.map(|overflow_domain| {
            let cache_is_available = "cache must be available if quotient domain table is";
            let main_ldt_table = main_table.ldt_domain_table().expect(cache_is_available);
            let aux_ldt_table = aux_table.ldt_domain_table().expect(cache_is_available);

            let ldt_domain_len = domains.ldt.len();
            let first_row = ldt_domain_len / (2 * domains.quotient.len());
            let step = ldt_domain_len / overflow_domain.len();
            let unit_distance = ldt_domain_len / domains.trace.len();
            let current_rows = (0..overflow_domain.len()).map(|i| first_row + i * step);
            let next_rows = current_rows
                .clone()
                .map(|row| (row + unit_distance) % ldt_domain_len);

            let points = overflow_domain.values();
            debug_assert!(
                current_rows
                    .clone()
                    .zip(&points)
                    .all(|(row, &point)| domains.ldt.value(row as u32) == point)
            );
            // The four gatherings are too little work to keep all threads of
            // a large machine busy one after the other.
            let (rows_main, rows_aux) = rayon::join(
                || {
                    rayon::join(
                        || Self::select_rows(main_ldt_table, current_rows.clone()),
                        || Self::select_rows(main_ldt_table, next_rows.clone()),
                    )
                },
                || {
                    rayon::join(
                        || Self::select_rows(aux_ldt_table, current_rows.clone()),
                        || Self::select_rows(aux_ldt_table, next_rows.clone()),
                    )
                },
            );
            let quotient_values = all_quotients_combined_in_points(
                &points,
                [rows_main.0.view(), rows_main.1.view()],
                [rows_aux.0.view(), rows_aux.1.view()],
                domains.trace,
                challenges,
                quotient_combination_weights,
            );
            (overflow_domain, quotient_values)
        });
        profiler!(stop "quotient calculation (cached)");

        profiler!(start "interpolate quotient segments" ("LDE"));
        let quotient_segment_polynomials =
            Self::quotient_segments_from_codeword(quotient_codeword, domains.quotient, overflow);
        profiler!(stop "interpolate quotient segments");

        quotient_segment_polynomials
    }

    /// Computes the quotient segments in a memory-friendly way, i.e., without
    /// ever representing the entire low-degree extended trace. Instead, the
    /// trace is extrapolated over cosets of the trace domain, and the
    /// quotients are computed there. Together, the cosets make up the quotient
    /// domain.
    fn compute_quotient_segments_with_jit_lde(
        main_table: &mut MasterMainTable,
        aux_table: &mut MasterAuxTable,
        challenges: &Challenges,
        quotient_combination_weights: &[XFieldElement],
    ) -> [Polynomial<'static, XFieldElement>; NUM_QUOTIENT_SEGMENTS] {
        // This parameter regulates a time-memory tradeoff. Semantically, it is
        // the ratio of the randomized trace length to the length of the domain
        // used for calculating the quotient segments (aka “working domain”).
        // When this factor is larger, there are _more_ cosets of _smaller_ size
        // over which the trace polynomials are evaluated.
        // Must be a power of two and lie in 2..=randomized_trace_domain.length.
        //
        // The requirement for the working domain to be at most as long as the
        // trace domain, i.e., at most half the size of the randomized trace
        // domain, is explained below.
        const RANDOMIZED_TRACE_LEN_TO_WORKING_DOMAIN_LEN_RATIO: usize = 2;

        debug_assert!(RANDOMIZED_TRACE_LEN_TO_WORKING_DOMAIN_LEN_RATIO.is_power_of_two());

        let domains = main_table.domains();
        let quotient_domain = domains.quotient;
        let working_domain = domains
            .randomized_trace
            .pow(RANDOMIZED_TRACE_LEN_TO_WORKING_DOMAIN_LEN_RATIO)
            .unwrap();

        let num_rows = working_domain.len();
        assert!(quotient_domain.len().is_multiple_of(num_rows));
        let num_cosets = quotient_domain.len() / num_rows;

        // The powers of ι define `num_cosets`-many cosets of the working
        // domain. Offset by ψ, they partition the quotient domain: its `i`th
        // point is `ψ·ι^i`, which is point `i / num_cosets` of coset number
        // `i % num_cosets`.
        let iota = quotient_domain.generator();
        let psi = quotient_domain.offset();
        debug_assert_eq!(working_domain.generator(), iota.mod_pow(num_cosets as u64));

        // for every coset, evaluate constraints
        profiler!(start "zero-initialization");
        // Row majority (“`C`”) puts the quotient's values in the order of the
        // quotient domain's points.
        let mut quotient_multicoset_evaluations = ndarray_helper::par_zeros((num_rows, num_cosets));
        // Column majority for contiguous column slices. Every coset overwrites
        // both tables entirely.
        let (main_working_table, aux_working_table) = if num_rows == domains.trace.len() {
            // Reuse the memory that hashing the rows needed, and the values
            // it left there.
            (main_table.working_table(), aux_table.working_table())
        } else {
            (
                WorkingTable::new(num_rows, MasterMainTable::NUM_COLUMNS),
                WorkingTable::new(num_rows, MasterAuxTable::NUM_COLUMNS),
            )
        };
        let WorkingTable {
            table: mut main_columns,
            coset_offset: mut main_columns_coset,
        } = main_working_table;
        let WorkingTable {
            table: mut aux_columns,
            coset_offset: mut aux_columns_coset,
        } = aux_working_table;
        profiler!(stop "zero-initialization");

        profiler!(start "fetch trace randomizers");
        let main_trace_randomizers = (0..MasterMainTable::NUM_COLUMNS)
            .into_par_iter()
            .map(|i| main_table.trace_randomizer_for_column(i).into_owned())
            .collect::<Vec<_>>();
        let aux_trace_randomizers = (0..MasterAuxTable::NUM_COLUMNS)
            .into_par_iter()
            .map(|i| aux_table.trace_randomizer_for_column(i).into_owned())
            .collect::<Vec<_>>();
        let main_trace_randomizers = Array1::from(main_trace_randomizers);
        let aux_trace_randomizers = Array1::from(aux_trace_randomizers);
        profiler!(stop "fetch trace randomizers");

        // The trace tables are left in the form they are found in.
        profiler!(start "poly interpolate" ("LDE"));
        let main_trace_was_interpolated = main_table.trace_is_interpolated();
        let aux_trace_was_interpolated = aux_table.trace_is_interpolated();
        main_table.interpolate_trace();
        aux_table.interpolate_trace();
        profiler!(stop "poly interpolate");

        profiler!(start "calculate quotients");
        for (coset_index, quotient_column) in
            (0..).zip(quotient_multicoset_evaluations.columns_mut())
        {
            // offset by low-degree test domain offset to avoid division by zero
            let working_domain = working_domain.with_offset(iota.mod_pow(coset_index) * psi);
            // A _randomized_ trace interpolant is:
            //
            //    trace_interpolant + trace_zerofier·trace_randomizer
            //    ╶───────┬───────╴   ╶──────────────┬──────────────╴
            //            ╵                          │
            //   was just moved into                 ╵
            //  `{main, aux}_columns`          still missing
            //
            //
            // Knowing the shape of the trace zerofier (see also
            // `domain.zerofier()`), and with the length of the trace domain
            // being `n`, this is:
            //
            //  trace_zerofier·trace_randomizer = (X^n - 1)·trace_randomizer
            //
            // For reasons of efficiency, all three components (interpolant,
            // zerofier, and randomizer) are evaluated over the
            // `working_domain`, i.e., they are codewords. The constant
            // `RANDOMIZED_TRACE_LEN_TO_WORKING_DOMAIN_LEN_RATIO` defines the
            // length of the working domain in relation to the randomized trace
            // domain. Let the length of the working domain `m`, the generator
            // of the working domain a primitive mth root of unity ξ, and the
            // working domain's offset γ.
            //
            // If the length of the working domain `m` is less than or equal the
            // length of the trace domain, i.e., if m <= n or equivalently, if
            // constant `RANDOMIZED_TRACE_LEN_TO_WORKING_DOMAIN_LEN_RATIO` >= 2,
            // then evaluating the trace zerofier (X^n - 1) on the `i`th working
            // domain value gives:
            //
            //   (X^n - 1)(ξ^i·γ) = (ξ^i·γ)^n - 1 = 1^i · γ^n - 1 = γ^n - 1
            //
            // In other words, the trace_zerofier codeword over the working
            // domain is [working_domain_offset^n - 1; m].
            //
            // Should a future re-design want to consider a working domain of
            // length equal to the randomized trace domain, or in other words,
            // should it consider a
            // `RANDOMIZED_TRACE_LEN_TO_WORKING_DOMAIN_LEN_RATIO` of 1, then the
            // trace_zerofier's contribution below needs to be generalized. On
            // working_domain's value `i`, the zerofier contribution would then
            // be (-1)^i·γ^n - 1. In particular, note the term (-1)^i, which is
            // absent from the trace randomizer when evaluated on working
            // domains at most as long as the trace domain.
            assert!(working_domain.len() <= domains.trace.len());

            // The randomizers are added to the interpolants' scaled
            // coefficients before the NTT, which avoids evaluating them
            // separately.
            profiler!(start "poly evaluate" ("LDE"));
            let trace_domain_len = u64::try_from(domains.trace.len()).unwrap();
            let zerofier = working_domain.offset().mod_pow(trace_domain_len) - BFieldElement::ONE;
            // Hashing the rows of the low-degree test domain leaves the columns' values
            // on one of its cosets in the working tables. If that is the
            // current coset, the values are used as they are. In any case,
            // the tables hold the values on the current coset afterwards.
            let is_current_coset =
                |kept_coset: Option<BFieldElement>| kept_coset == Some(working_domain.offset());
            if !is_current_coset(main_columns_coset.take()) {
                Zip::from(main_table.trace_table().axis_iter(COL_AXIS))
                    .and(main_columns.axis_iter_mut(COL_AXIS))
                    .and(main_trace_randomizers.view())
                    .par_for_each(|interpolant, mut codeword, randomizer| {
                        evaluate_randomized_interpolant_into(
                            interpolant.as_slice().unwrap(),
                            randomizer,
                            zerofier,
                            working_domain,
                            codeword.as_slice_mut().unwrap(),
                        );
                    });
            }
            if !is_current_coset(aux_columns_coset.take()) {
                Zip::from(aux_table.trace_table().axis_iter(COL_AXIS))
                    .and(aux_columns.axis_iter_mut(COL_AXIS))
                    .and(aux_trace_randomizers.view())
                    .par_for_each(|interpolant, mut codeword, randomizer| {
                        evaluate_randomized_interpolant_into(
                            interpolant.as_slice().unwrap(),
                            randomizer,
                            zerofier,
                            working_domain,
                            codeword.as_slice_mut().unwrap(),
                        );
                    });
            }
            profiler!(stop "poly evaluate");

            profiler!(start "AIR evaluation" ("AIR"));
            // SAFETY: `evaluate_randomized_interpolant_into` initializes the
            // column it is given, and it was just given every column of both
            // tables, except for a table that was skipped because it holds
            // the current coset's values, which means it is initialized; see
            // `WorkingTable::coset_offset`.
            let (main_columns, aux_columns) = unsafe {
                (
                    main_columns.view().assume_init(),
                    aux_columns.view().assume_init(),
                )
            };
            let all_quotients = all_quotients_combined(
                main_columns,
                aux_columns,
                domains.trace,
                working_domain,
                challenges,
                quotient_combination_weights,
            );
            Array1::from(all_quotients).move_into(quotient_column);
            profiler!(stop "AIR evaluation");
        }
        profiler!(stop "calculate quotients");

        // The working tables are as large as the trace. Freeing them before
        // interpolating the quotient lowers the peak memory consumption.
        drop(main_columns);
        drop(aux_columns);

        // While the trace polynomials are in coefficient form, evaluating them
        // in the few points of the overflow domain is cheap.
        profiler!(start "overflow domain");
        let overflow = domains.quotient_overflow.map(|overflow_domain| {
            let next_row_domain =
                overflow_domain.with_offset(overflow_domain.offset() * domains.trace.generator());
            let rows_main = [overflow_domain, next_row_domain].map(|domain| {
                Self::randomized_interpolants_on_short_domain(
                    main_table.trace_table(),
                    main_trace_randomizers.as_slice().unwrap(),
                    domains.trace,
                    domain,
                )
            });
            let rows_aux = [overflow_domain, next_row_domain].map(|domain| {
                Self::randomized_interpolants_on_short_domain(
                    aux_table.trace_table(),
                    aux_trace_randomizers.as_slice().unwrap(),
                    domains.trace,
                    domain,
                )
            });
            let quotient_values = all_quotients_combined_in_points(
                &overflow_domain.values(),
                [rows_main[0].view(), rows_main[1].view()],
                [rows_aux[0].view(), rows_aux[1].view()],
                domains.trace,
                challenges,
                quotient_combination_weights,
            );
            (overflow_domain, quotient_values)
        });
        profiler!(stop "overflow domain");

        profiler!(start "interpolate quotient segments" ("LDE"));
        let (quotient_codeword, _) = quotient_multicoset_evaluations.into_raw_vec_and_offset();
        let quotient_segment_polynomials =
            Self::quotient_segments_from_codeword(quotient_codeword, quotient_domain, overflow);
        profiler!(stop "interpolate quotient segments");

        profiler!(start "restore original trace" ("LDE"));
        if !main_trace_was_interpolated {
            main_table.restore_trace();
        }
        if !aux_trace_was_interpolated {
            aux_table.restore_trace();
        }
        profiler!(stop "restore original trace");

        quotient_segment_polynomials
    }

    /// The values of all randomized trace polynomials on the given domain,
    /// which must be a coset of a subgroup of the trace domain and is expected
    /// to be much shorter than the trace domain. The trace polynomials are
    /// given through the coefficients of the trace interpolants and the trace
    /// randomizers.
    ///
    /// The result is row-major: row `i` holds all polynomials' values in the
    /// domain's `i`th point.
    fn randomized_interpolants_on_short_domain<FF>(
        interpolants: ArrayView2<FF>,
        randomizers: &[Polynomial<FF>],
        trace_domain: ArithmeticDomain,
        domain: ArithmeticDomain,
    ) -> Array2<FF>
    where
        FF: FiniteField
            + MulAssign<BFieldElement>
            + Mul<BFieldElement, Output = FF>
            + From<BFieldElement>
            + 'static,
    {
        // The trace zerofier, `X^n - 1`, is constant on the domain.
        assert!(trace_domain.len().is_multiple_of(domain.len()));
        let trace_domain_len = u64::try_from(trace_domain.len()).expect(USIZE_TO_U64_ERR);
        let zerofier = domain.offset().mod_pow(trace_domain_len) - BFieldElement::ONE;

        let columns = interpolants
            .axis_iter(COL_AXIS)
            .into_par_iter()
            .zip(randomizers)
            .map(|(interpolant, randomizer)| {
                evaluate_randomized_interpolant_on_short_domain(
                    interpolant.as_slice().expect("columns are contiguous"),
                    randomizer,
                    zerofier,
                    domain,
                )
            })
            .collect::<Vec<_>>();

        Array2::from_shape_fn([domain.len(), columns.len()], |(row, column)| {
            columns[column][row]
        })
    }

    /// Copy the indicated rows of the table into a new, row-major table.
    ///
    /// The table is expected to be column-major. Its columns are read in
    /// parallel, each one front to back: reading row by row would incur a
    /// cache miss for about every element. No task allocates: with many
    /// threads, that costs more than copying the few rows.
    fn select_rows<FF: FiniteField>(
        table: ArrayView2<FF>,
        rows: impl Iterator<Item = usize>,
    ) -> Array2<FF> {
        const MIN_COLUMNS_PER_TASK: usize = 8;

        let rows = rows.collect_vec();
        let mut selected_rows = Array2::zeros([rows.len(), table.ncols()].f());
        selected_rows
            .axis_iter_mut(COL_AXIS)
            .into_par_iter()
            .zip(table.axis_iter(COL_AXIS))
            .with_min_len(MIN_COLUMNS_PER_TASK)
            .for_each(|(mut selected_column, column)| {
                for (cell, &row) in selected_column.iter_mut().zip(&rows) {
                    *cell = column[row];
                }
            });

        selected_rows.as_standard_layout().into_owned()
    }

    /// Interpolate the quotient from its values on the quotient domain, and
    /// [split](Self::split_polynomial_into_segments) it into its segments.
    ///
    /// If the quotient has more coefficients than the quotient domain has
    /// points, the quotient's values on the
    /// [overflow domain](ProverDomains::quotient_overflow) are required, too.
    /// The rest of this text explains that case.
    ///
    /// # Definitions
    ///
    /// - `q` is the quotient, `M` the number of its coefficients as bounded
    ///   by the AIR's degrees.
    /// - `N` is the length of the quotient domain, `ψ` its offset, and
    ///   `c = ψ^N`. Every point `x` of the quotient domain satisfies
    ///   `x^N = c`.
    /// - `E` is the length of the overflow domain and `γ` its offset. Every
    ///   point `x` of the overflow domain satisfies `x^E = γ^E`.
    /// - `q_lo` and `q_hi` are the unique polynomials with
    ///   `q(X) = q_lo(X) + X^N·q_hi(X)` and `deg(q_lo) < N`. In other words,
    ///   `q_lo` has the first `N` coefficients of `q`, and `q_hi` has the
    ///   remaining `M - N`.
    ///
    /// # Why the quotient has more coefficients than the domain has points
    ///
    /// The length of a domain is a power of two, whereas `M` is slightly more
    /// than a power of two: the constrained trace polynomials have
    /// [degree][degree] `padded_height + num_trace_randomizers - 1`, and the
    /// trace randomizers are what pushes `M` beyond a multiple of the padded
    /// height. A domain with at least `M` points would be almost twice as
    /// long as needed. Instead, `N` is the largest power of two that is not
    /// greater than `M`, which makes for `N < M < 2·N`, and the
    /// `M - N` excess coefficients are recovered separately. The domains are
    /// chosen in [`ProverDomains::short_quotient_domains`][domains], and only
    /// if `M - N` is small compared to `N`.
    ///
    /// # What the values on the quotient domain give
    ///
    /// On the quotient domain, `X^N` equals `c`. There, `q` takes the same
    /// values as the “wrapped” polynomial
    ///
    /// ```text
    /// w(X) = q_lo(X) + c·q_hi(X).
    /// ```
    ///
    /// Since `deg(w) < N`, interpolating the `N` values on the quotient domain
    /// gives exactly `w`. The coefficients of `q_hi` are folded into the
    /// lowest coefficients of `w`; they cannot be told apart from `w` alone.
    ///
    /// # Why the overflow domain exists
    ///
    /// The overflow domain is `{γ·η^j}` for an element `η` of order `E` and
    /// an offset `γ` with `γ^N = -c`. Such an offset exists whenever the
    /// length of the low-degree test domain is a multiple of `2·N`: then the
    /// low-degree test domain's generator, raised to the appropriate power,
    /// is an element `ω` of order `2·N`. Because `ω^N` is a square root of 1
    /// other than 1, `ω^N = -1`, and `γ = ψ·ω` satisfies
    /// `γ^N = ψ^N·ω^N = -c`. The divisibility is checked where the [domains]
    /// are chosen; if it does not hold, the quotient domain is not shortened,
    /// and there is no overflow domain.
    ///
    /// `E` is a power of two no greater than `N`, hence `E` divides `N`, and
    /// `η^N = 1`. Therefore, every point `x` of the overflow domain satisfies
    /// `x^N = γ^N = -c`. Two consequences:
    ///
    /// - The overflow domain is disjoint from the quotient domain, since
    ///   `c ≠ -c`.
    /// - On the overflow domain,
    ///
    ///   ```text
    ///   q(X) - w(X) = (X^N - c)·q_hi(X) = -2c·q_hi(X).
    ///   ```
    ///
    /// # Why the overflow domain is long enough
    ///
    /// `q_hi` has `M - N` coefficients, i.e., `deg(q_hi) < M - N`. The
    /// [domains] are chosen with `E` being the smallest power of two that is
    /// not less than `M - N`. Therefore, `E > deg(q_hi)`, and the `E` values
    /// `(q(x) - w(x)) / (-2c)` on the overflow domain determine `q_hi` by
    /// interpolation. With `q_hi` known, `q_lo(X) = w(X) - c·q_hi(X)`.
    ///
    /// # How the wrapped polynomial is evaluated on the overflow domain
    ///
    /// Evaluating `w`, which has `N` coefficients, in `E` points directly
    /// would be expensive. Instead, `w` is first reduced modulo
    /// `X^E - γ^E`. The remainder `r` agrees with `w` on the overflow domain:
    /// `w - r` is a multiple of `X^E - γ^E`, which is zero in every point
    /// of the overflow domain.
    ///
    /// To compute `r`, note that `X^(i + j·E)` is congruent to
    /// `(γ^E)^j·X^i` modulo `X^E - γ^E`. Writing `w_k` for the
    /// coefficients of `w`, coefficient `i` of `r` is
    ///
    /// ```text
    /// r_i = Σ_j w_(i + j·E)·(γ^E)^j,
    /// ```
    ///
    /// a polynomial in `γ^E` whose coefficients are every `E`th coefficient
    /// of `w`, starting at index `i`. Horner's rule evaluates it, starting
    /// from the highest `j`. In total, this takes `N` multiplications,
    /// followed by one evaluation of the `E` coefficients of `r` on the
    /// overflow domain.
    ///
    /// [degree]: Stark::max_constrained_trace_polynomial_degree
    /// [domains]: ProverDomains::short_quotient_domains
    fn quotient_segments_from_codeword(
        quotient_codeword: Vec<XFieldElement>,
        quotient_domain: ArithmeticDomain,
        overflow: Option<(ArithmeticDomain, Vec<XFieldElement>)>,
    ) -> [Polynomial<'static, XFieldElement>; NUM_QUOTIENT_SEGMENTS] {
        const MIN_COEFFICIENTS_PER_TASK: usize = 16;

        let quotient_domain_len = quotient_domain.len();
        assert_eq!(quotient_domain_len, quotient_codeword.len());

        let wrapped_quotient = quotient_domain.par_interpolate(&quotient_codeword);
        drop(quotient_codeword);
        let Some((overflow_domain, quotient_values)) = overflow else {
            return Self::split_polynomial_into_segments(wrapped_quotient);
        };

        let overflow_domain_len = overflow_domain.len();
        assert_eq!(overflow_domain_len, quotient_values.len());
        assert!(quotient_domain_len.is_multiple_of(overflow_domain_len));

        let to_the = |base: BFieldElement, exponent: usize| {
            base.mod_pow(u64::try_from(exponent).expect(USIZE_TO_U64_ERR))
        };
        let c = to_the(quotient_domain.offset(), quotient_domain_len);
        assert_eq!(-c, to_the(overflow_domain.offset(), quotient_domain_len));

        let mut coefficients = wrapped_quotient.into_coefficients();
        coefficients.resize(quotient_domain_len, XFieldElement::ZERO);

        // r(X) = w(X) mod (X^E - γ^E), using Horner's rule for every r_i
        let gamma_to_the_e = to_the(overflow_domain.offset(), overflow_domain_len);
        let wrapped_remainder = (0..overflow_domain_len)
            .into_par_iter()
            .with_min_len(MIN_COEFFICIENTS_PER_TASK)
            .map(|i| {
                coefficients[i..]
                    .iter()
                    .step_by(overflow_domain_len)
                    .rev()
                    .fold(XFieldElement::ZERO, |acc, &coefficient| {
                        acc * gamma_to_the_e + coefficient
                    })
            })
            .collect();
        let wrapped_values = overflow_domain.evaluate(&Polynomial::new(wrapped_remainder));

        let scale = (-c - c).inverse();
        let high_values = quotient_values
            .into_iter()
            .zip(wrapped_values)
            .map(|(quotient_value, wrapped_value)| (quotient_value - wrapped_value) * scale)
            .collect_vec();
        let mut high_coefficients = overflow_domain
            .interpolate(&high_values)
            .into_coefficients();
        high_coefficients.resize(overflow_domain_len, XFieldElement::ZERO);

        for (low_coefficient, &high_coefficient) in coefficients.iter_mut().zip(&high_coefficients)
        {
            *low_coefficient -= high_coefficient * c;
        }
        coefficients.extend(high_coefficients);

        Self::split_polynomial_into_segments(Polynomial::new(coefficients))
    }

    /// Losslessly split the given polynomial `f` into `N` segments of (roughly)
    /// equal degree. The degree of each segment is at most `f.degree() /
    /// N`. It holds that `f(x) = Σ_{i=0}^{N-1} x^i·f_i(x^N)`, where the
    /// `f_i` are the segments.
    ///
    /// For example, let
    /// - `N = 3`, and
    /// - `f(x) = 7·x^7 + 6·x^6 + 5·x^5 + 4·x^4 + 3·x^3 + 2·x^2 + 1·x + 0`.
    ///
    /// Then, the function returns the array:
    ///
    /// ```text
    /// [f_0(x) = 6·x^2 + 3·x + 0,
    ///  f_1(x) = 7·x^2 + 4·x + 1,
    ///  f_2(x) =         5·x + 2]
    /// ```
    ///
    /// The following equality holds: `f(x) == f_0(x^3) + x·f_1(x^3) +
    /// x^2·f_2(x^3)`.
    fn split_polynomial_into_segments<const N: usize, FF: FiniteField>(
        polynomial: Polynomial<FF>,
    ) -> [Polynomial<'static, FF>; N] {
        let coefficients = polynomial.into_coefficients();
        let segments = (0..N)
            .into_par_iter()
            .map(|segment_index| {
                let num_coefficients = coefficients.len().saturating_sub(segment_index).div_ceil(N);
                let segment_coefficients = (0..num_coefficients)
                    .into_par_iter()
                    .map(|i| coefficients[segment_index + i * N])
                    .collect();
                Polynomial::new(segment_coefficients)
            })
            .collect::<Vec<_>>();
        segments.try_into().unwrap()
    }

    /// Construct the randomized segmented quotient table, as well as the
    /// polynomials corresponding to each of its columns.
    ///
    /// For an extended explanation of what's happening, see the specification's
    /// chapter on Zero Knowledge, section “Quotient Table Randomization”.
    ///
    /// A very brief summary of the relevant formula, where `q_i` is a
    /// quotient segment, `s_i` is a randomized quotient segment, `k` is the
    /// number of quotient segments, and `s_k` is the randomizer:
    ///
    /// ```text
    /// s_i(x) = q_i(x) - ζ^i·s_(i+1)(ζ^k·x)
    /// ```
    ///
    /// The randomized segments are computed in coefficient form, which is
    /// cheap. Only then are they evaluated on the low-degree test domain,
    /// which is one evaluation per column of the resulting table.
    fn randomize_quotient_segments(
        &self,
        ldt_domain: ArithmeticDomain,
        num_trace_randomizers: usize,
        segment_polynomials: [Polynomial<'static, XFieldElement>; NUM_QUOTIENT_SEGMENTS],
    ) -> (
        Array2<XFieldElement>,
        [Polynomial<'static, XFieldElement>; NUM_RANDOMIZED_QUOTIENT_SEGMENTS],
    ) {
        /// The number of coefficients one task works on.
        const CHUNK_LEN: usize = 1 << 12;

        // use an offset for the RNG seed that is not used for any other purpose
        let rng_seed_offset = MasterMainTable::NUM_COLUMNS + MasterAuxTable::NUM_COLUMNS + 1;
        let rng_seed = offset_rng_seed(self.randomness_seed, rng_seed_offset);
        let mut rng = StdRng::from_seed(rng_seed);

        let num_coefficients = Stark::num_quotient_table_randomizers(num_trace_randomizers);
        let random_coefficients = (0..num_coefficients).map(|_| rng.random()).collect();
        let quotient_segment_randomizer = Polynomial::new(random_coefficients);

        // Set up the randomized quotient polynomials “from the right”, that
        // is, highest index first: coefficient `j` of `s_i` is coefficient `j`
        // of `q_i` minus `ζ^i·ζ^(k·j)` times coefficient `j` of `s_(i+1)`.
        let mut randomized_segment_polynomials = segment_polynomials.to_vec();
        randomized_segment_polynomials.push(quotient_segment_randomizer);

        let zeta_to_the_k = Stark::ZETA.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        for i in (0..NUM_QUOTIENT_SEGMENTS).rev() {
            let (segments, randomized_segments) =
                randomized_segment_polynomials.split_at_mut(i + 1);
            let s_i_plus_1 = randomized_segments[0].coefficients();
            let s_i = std::mem::replace(&mut segments[i], Polynomial::new(vec![]));
            let mut s_i = s_i.into_coefficients();
            if s_i.len() < s_i_plus_1.len() {
                s_i.resize(s_i_plus_1.len(), XFieldElement::ZERO);
            }

            let minus_zeta_to_the_i = -Stark::ZETA.mod_pow_u32(i as u32);
            s_i.par_chunks_mut(CHUNK_LEN)
                .zip(s_i_plus_1.par_chunks(CHUNK_LEN))
                .enumerate()
                .for_each(|(chunk_index, (s_i, s_i_plus_1))| {
                    let first_index =
                        u64::try_from(chunk_index * CHUNK_LEN).expect(USIZE_TO_U64_ERR);
                    let mut factor = minus_zeta_to_the_i * zeta_to_the_k.mod_pow(first_index);
                    for (s_i, &s_i_plus_1) in s_i.iter_mut().zip(s_i_plus_1) {
                        *s_i += s_i_plus_1 * factor;
                        factor *= zeta_to_the_k;
                    }
                });
            segments[i] = Polynomial::new(s_i);
        }
        let randomized_segment_polynomials: [_; NUM_RANDOMIZED_QUOTIENT_SEGMENTS] =
            randomized_segment_polynomials.try_into().unwrap();

        // Every polynomial is evaluated directly into its column of the
        // column-major table, without any intermediate copy.
        let mut randomized_segment_codewords = ndarray_helper::uninitialized_column_major_table(
            ldt_domain.len(),
            NUM_RANDOMIZED_QUOTIENT_SEGMENTS,
        );
        randomized_segment_codewords
            .axis_iter_mut(COL_AXIS)
            .into_par_iter()
            .zip(&randomized_segment_polynomials)
            .for_each(|(mut column, polynomial)| {
                let column = column.as_slice_mut().expect("columns are contiguous");
                ldt_domain.par_evaluate_into(polynomial, column);
            });
        // SAFETY: Every column was written to by `par_evaluate_into`, which
        // initializes every element of the column. The columns partition the
        // table.
        let randomized_segment_codewords = unsafe { randomized_segment_codewords.assume_init() };

        (randomized_segment_codewords, randomized_segment_polynomials)
    }

    /// Whether the out-of-domain rows of the randomized quotient table conflict
    /// with the rows revealed at the given in-domain points.
    ///
    /// Unrolling the definition of the randomized quotient segments turns the
    /// out-of-domain rows into evaluations of the last segment in
    /// `{ζ^(m·k)·α^k for m in 1..=k}`, and the in-domain rows into evaluations
    /// in `{ζ^(m·k)·x for m in 0..=k}` for every revealed in-domain point `x`.
    /// Zero-Knowledge requires those two sets to be disjoint. See the
    /// specification's chapter on Zero-Knowledge, section “Quotient Table
    /// Randomization”.
    ///
    /// Equivalently, the two sets conflict exactly if `α^k == ζ^(Δ·k)·x` for
    /// some revealed `x` and some `-k <= Δ < k`.
    ///
    /// Note that a conflict only happens with negligible probability.
    fn zero_knowledge_is_violated(
        out_of_domain_point_curr_row: XFieldElement,
        in_domain_points: impl IntoIterator<Item = BFieldElement>,
    ) -> bool {
        // Since ζ lives in the base field, no conflict is possible unless α^k
        // does, too.
        let Some(ood_point_to_the_num_segments) = out_of_domain_point_curr_row
            .mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32)
            .unlift()
        else {
            return false;
        };

        let num_segments = NUM_QUOTIENT_SEGMENTS as u32;
        let zeta_to_the_num_segments = Stark::ZETA.mod_pow_u32(num_segments);
        let scaled_by_powers_of_zeta_to_the_k =
            |point: BFieldElement, exponents: RangeInclusive<u32>| {
                exponents.map(move |m| point * zeta_to_the_num_segments.mod_pow_u32(m))
            };

        let in_domain_indeterminates = in_domain_points
            .into_iter()
            .flat_map(|x| scaled_by_powers_of_zeta_to_the_k(x, 0..=num_segments))
            .collect::<HashSet<_>>();
        scaled_by_powers_of_zeta_to_the_k(ood_point_to_the_num_segments, 1..=num_segments)
            .any(|point| in_domain_indeterminates.contains(&point))
    }

    /// The weighted sum of the [DEEP updates](Stark::deep_update) of
    /// polynomials in value form, _i.e._, of codewords over the given domain.
    ///
    /// The DEEP update is `(f(x) - f(α)) / (x - α)`. Field inversion is
    /// expensive; batch inversion replaces (almost) all of them with
    /// multiplications. The sum is computed chunk by chunk, where a chunk's
    /// denominators for all the components fit into the L2 cache. That way,
    /// the only memory traffic is reading the codewords and writing the sum.
    fn deep_codeword<const N: usize>(
        domain: ArithmeticDomain,
        components: [DeepCodewordComponent; N],
    ) -> Vec<XFieldElement> {
        const CHUNK_LEN: usize = 1 << 8;

        for component in &components {
            assert_eq!(domain.len(), component.codeword.len());
        }

        let mut deep_codeword = vec![XFieldElement::ZERO; domain.len()];
        deep_codeword
            .par_chunks_mut(CHUNK_LEN)
            .enumerate()
            .for_each(|(chunk_index, chunk)| {
                let first_index = chunk_index * CHUNK_LEN;
                let mut domain_value = domain.value(u32::try_from(first_index).unwrap());
                let mut denominators = Vec::with_capacity(N * chunk.len());
                for _ in 0..chunk.len() {
                    for component in &components {
                        denominators.push(domain_value - component.out_of_domain_point);
                    }
                    domain_value *= domain.generator();
                }
                let denominator_inverses = XFieldElement::batch_inversion(denominators);

                let indexed_sums = (first_index..).zip(chunk.iter_mut());
                for ((index, sum), inverses) in indexed_sums.zip(denominator_inverses.chunks(N)) {
                    for (component, &inverse) in components.iter().zip(inverses) {
                        let numerator = component.codeword[index] - component.out_of_domain_value;
                        *sum += numerator * component.weight * inverse;
                    }
                }
            });

        deep_codeword
    }
}

/// A polynomial in value form, together with the information needed to apply
/// the [DEEP update](Stark::deep_update) to it, and its weight in the
/// [combination codeword](Prover::deep_codeword).
#[derive(Debug, Copy, Clone)]
struct DeepCodewordComponent<'a> {
    codeword: &'a [XFieldElement],
    out_of_domain_point: XFieldElement,
    out_of_domain_value: XFieldElement,
    weight: XFieldElement,
}

impl Verifier {
    pub fn new(parameters: Stark) -> Self {
        Self { parameters }
    }

    /// See also [`Stark::verify`].
    pub fn verify(self, claim: &Claim, proof: &Proof) -> Result<(), VerificationError> {
        profiler!(start "deserialize");
        let mut proof_stream = ProofStream::try_from(proof)?;
        profiler!(stop "deserialize");

        profiler!(start "Fiat-Shamir: Claim" ("hash"));
        proof_stream.alter_fiat_shamir_state_with(claim);
        profiler!(stop "Fiat-Shamir: Claim");

        profiler!(start "derive additional parameters");
        let log2_padded_height = proof_stream.dequeue()?.try_into_log2_padded_height()?;

        if log2_padded_height > MAX_LOG2_PADDED_HEIGHT {
            return Err(VerificationError::Log2PaddedHeightTooLarge);
        };
        if log2_padded_height < MIN_LOG2_PADDED_HEIGHT {
            return Err(VerificationError::Log2PaddedHeightTooSmall);
        };

        let padded_height = 1 << log2_padded_height;
        let ldt = self.parameters.ldt(padded_height)?;
        let num_trace_randomizers = Stark::num_trace_randomizers(&*ldt);
        let merkle_tree_height = ldt.initial_domain().len().ilog2();

        // The trace domain used by the prover is not necessarily of length
        // `padded_height`. Concretely, this is the case if the number of trace
        // randomizers is larger than `padded_height`. However, the trace domain
        // length is guaranteed to be _exactly_ half the size of the randomized
        // trace domain's length, due to the current approach for randomizing
        // the trace.
        let trace_domain_len =
            Stark::randomized_trace_len(padded_height, num_trace_randomizers) / 2;
        profiler!(stop "derive additional parameters");

        profiler!(start "Fiat-Shamir 1" ("hash"));
        let main_merkle_tree_root = proof_stream.dequeue()?.try_into_merkle_root()?;
        let extension_challenge_weights = proof_stream.sample_scalars(Challenges::SAMPLE_COUNT);
        let challenges = Challenges::new(extension_challenge_weights, claim);
        let auxiliary_tree_merkle_root = proof_stream.dequeue()?.try_into_merkle_root()?;

        // Sample weights for quotient codeword, which is a part of the
        // combination codeword. See corresponding part in the prover for a more
        // detailed explanation.
        let quot_codeword_weights = powers_of(
            proof_stream.sample_scalars(1)[0],
            MasterAuxTable::NUM_CONSTRAINTS,
        );
        let quot_codeword_weights = Array1::from(quot_codeword_weights);
        let quotient_codeword_merkle_root = proof_stream.dequeue()?.try_into_merkle_root()?;
        profiler!(stop "Fiat-Shamir 1");

        profiler!(start "dequeue ood point and rows" ("hash"));
        let trace_domain_generator =
            ArithmeticDomain::generator_for_length(trace_domain_len as u64)?;
        let out_of_domain_point_curr_row = Stark::sample_out_of_domain_point(&mut proof_stream);
        let out_of_domain_point_next_row = trace_domain_generator * out_of_domain_point_curr_row;
        let ood_point_curr_row_pow_num_segments =
            out_of_domain_point_curr_row.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        let ood_point_curr_row_times_zeta_pow_num_segments =
            (out_of_domain_point_curr_row * Stark::ZETA).mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);

        let out_of_domain_curr_main_row =
            proof_stream.dequeue()?.try_into_out_of_domain_main_row()?;
        let out_of_domain_curr_aux_row =
            proof_stream.dequeue()?.try_into_out_of_domain_aux_row()?;
        let out_of_domain_next_main_row =
            proof_stream.dequeue()?.try_into_out_of_domain_main_row()?;
        let out_of_domain_next_aux_row =
            proof_stream.dequeue()?.try_into_out_of_domain_aux_row()?;
        let ood_curr_row_pow_num_segments_randomized_quot_segments = proof_stream
            .dequeue()?
            .try_into_out_of_domain_quot_segments()?;
        let ood_curr_row_times_zeta_pow_num_segments_randomized_quot_segments = proof_stream
            .dequeue()?
            .try_into_out_of_domain_quot_segments()?;

        let out_of_domain_curr_main_row = Array1::from(out_of_domain_curr_main_row.to_vec());
        let out_of_domain_curr_aux_row = Array1::from(out_of_domain_curr_aux_row.to_vec());
        let out_of_domain_next_main_row = Array1::from(out_of_domain_next_main_row.to_vec());
        let out_of_domain_next_aux_row = Array1::from(out_of_domain_next_aux_row.to_vec());
        profiler!(stop "dequeue ood point and rows");

        profiler!(start "out-of-domain quotient element");
        profiler!(start "evaluate AIR" ("AIR"));
        let evaluated_initial_constraints = MasterAuxTable::evaluate_initial_constraints(
            out_of_domain_curr_main_row.view(),
            out_of_domain_curr_aux_row.view(),
            &challenges,
        );
        let evaluated_consistency_constraints = MasterAuxTable::evaluate_consistency_constraints(
            out_of_domain_curr_main_row.view(),
            out_of_domain_curr_aux_row.view(),
            &challenges,
        );
        let evaluated_transition_constraints = MasterAuxTable::evaluate_transition_constraints(
            out_of_domain_curr_main_row.view(),
            out_of_domain_curr_aux_row.view(),
            out_of_domain_next_main_row.view(),
            out_of_domain_next_aux_row.view(),
            &challenges,
        );
        let evaluated_terminal_constraints = MasterAuxTable::evaluate_terminal_constraints(
            out_of_domain_curr_main_row.view(),
            out_of_domain_curr_aux_row.view(),
            &challenges,
        );
        profiler!(stop "evaluate AIR");

        profiler!(start "zerofiers");
        let initial_zerofier_inv = (out_of_domain_point_curr_row - bfe!(1)).inverse();
        let consistency_zerofier_inv =
            (out_of_domain_point_curr_row.mod_pow_u64(trace_domain_len as u64) - bfe!(1)).inverse();
        let except_last_row = out_of_domain_point_curr_row - trace_domain_generator.inverse();
        let transition_zerofier_inv = except_last_row * consistency_zerofier_inv;
        let terminal_zerofier_inv = except_last_row.inverse(); // i.e., only last row
        profiler!(stop "zerofiers");

        profiler!(start "divide");
        let divide = |constraints: Vec<_>, z_inv| constraints.into_iter().map(move |c| c * z_inv);
        let initial_quotients = divide(evaluated_initial_constraints, initial_zerofier_inv);
        let consistency_quotients =
            divide(evaluated_consistency_constraints, consistency_zerofier_inv);
        let transition_quotients =
            divide(evaluated_transition_constraints, transition_zerofier_inv);
        let terminal_quotients = divide(evaluated_terminal_constraints, terminal_zerofier_inv);

        let quotient_summands = initial_quotients
            .chain(consistency_quotients)
            .chain(transition_quotients)
            .chain(terminal_quotients)
            .collect_vec();
        profiler!(stop "divide");

        profiler!(start "inner product" ("CC"));
        let out_of_domain_quotient_value =
            quot_codeword_weights.dot(&Array1::from(quotient_summands));
        profiler!(stop "inner product");
        profiler!(stop "out-of-domain quotient element");

        profiler!(start "verify quotient's segments");
        let derandomized_ood_quotient_value_curr_row = (0..NUM_QUOTIENT_SEGMENTS as u32)
            .zip_eq(ood_curr_row_pow_num_segments_randomized_quot_segments)
            .map(|(i, x)| out_of_domain_point_curr_row.mod_pow_u32(i) * x)
            .sum::<XFieldElement>();

        let ood_point_curr_row_times_zeta = out_of_domain_point_curr_row * Stark::ZETA;
        let derandomized_ood_quotient_value_curr_row_times_zeta = (0..NUM_QUOTIENT_SEGMENTS as u32)
            .zip_eq(ood_curr_row_times_zeta_pow_num_segments_randomized_quot_segments)
            .map(|(i, x)| ood_point_curr_row_times_zeta.mod_pow_u32(i) * x)
            .sum::<XFieldElement>();

        let derandomized_out_of_domain_quotient_value = derandomized_ood_quotient_value_curr_row
            + derandomized_ood_quotient_value_curr_row_times_zeta;
        if out_of_domain_quotient_value != derandomized_out_of_domain_quotient_value {
            return Err(VerificationError::OutOfDomainQuotientValueMismatch);
        };
        profiler!(stop "verify quotient's segments");

        profiler!(start "Fiat-Shamir 2" ("hash"));
        let weights = LinearCombinationWeights::sample(&mut proof_stream);
        let main_and_aux_codeword_weights = weights.main_and_aux();
        profiler!(stop "Fiat-Shamir 2");

        profiler!(start "sum out-of-domain values" ("CC"));
        let out_of_domain_curr_row_main_and_aux_value = Self::linearly_sum_main_and_aux_row(
            out_of_domain_curr_main_row.view(),
            out_of_domain_curr_aux_row.view(),
            main_and_aux_codeword_weights.view(),
        );
        let out_of_domain_next_row_main_and_aux_value = Self::linearly_sum_main_and_aux_row(
            out_of_domain_next_main_row.view(),
            out_of_domain_next_aux_row.view(),
            main_and_aux_codeword_weights.view(),
        );

        let quot_segment_weights = weights.quot_segments.to_vec();
        let ood_curr_row_pow_num_segments_randomized_quotient_segment_value =
            ood_curr_row_pow_num_segments_randomized_quot_segments
                .into_iter()
                .zip_eq(weights.quot_segments.iter().dropping_back(1))
                .map(|(elem, &weight)| elem * weight)
                .sum();
        let ood_curr_row_times_zeta_pow_num_segments_randomized_quotient_segment_value =
            ood_curr_row_times_zeta_pow_num_segments_randomized_quot_segments
                .into_iter()
                .zip_eq(weights.quot_segments.iter().skip(1))
                .map(|(elem, &weight)| elem * weight)
                .sum();
        profiler!(stop "sum out-of-domain values");

        profiler!(start "obligations");
        let obligation_check = self.parameters.verify_obligation_rounds(
            &claim.obligations,
            &mut proof_stream,
            &*ldt,
        )?;
        profiler!(stop "obligations");

        // verify low degree of combination polynomial
        profiler!(start "low-degree test");
        let ldt_transcript = ldt.verify(&mut proof_stream)?;
        let revealed_current_row_indices = ldt_transcript.first_round_indices();
        let revealed_ldt_values = ldt_transcript.partial_first_codeword();
        profiler!(stop "low-degree test");

        // Check the number of revealed elements against the parameters before
        // using them.
        let num_revealed_elements = ldt.num_first_round_queries();
        if num_revealed_elements != revealed_current_row_indices.len() {
            return Err(VerificationError::IncorrectNumberOfRowIndices);
        }
        if num_revealed_elements != revealed_ldt_values.len() {
            return Err(VerificationError::IncorrectNumberOfLowDegTestValues);
        }

        profiler!(start "check leafs");
        profiler!(start "dequeue main elements");
        let main_table_rows = proof_stream.dequeue()?.try_into_master_main_table_rows()?;
        if num_revealed_elements != main_table_rows.len() {
            return Err(VerificationError::IncorrectNumberOfMainTableRows);
        }
        let main_authentication_structure = proof_stream
            .dequeue()?
            .try_into_authentication_structure()?;
        let leaf_digests_main: Vec<_> = main_table_rows
            .par_iter()
            .map(|revealed_main_elem| Tip5::hash_varlen(revealed_main_elem))
            .collect();
        profiler!(stop "dequeue main elements");

        let index_leaves = |leaves| {
            let index_iter = revealed_current_row_indices.iter().copied();
            index_iter.zip_eq(leaves).collect()
        };
        profiler!(start "Merkle verify (main tree)" ("hash"));
        let base_merkle_tree_inclusion_proof = MerkleTreeInclusionProof {
            tree_height: merkle_tree_height,
            indexed_leafs: index_leaves(leaf_digests_main),
            authentication_structure: main_authentication_structure,
        };
        if !base_merkle_tree_inclusion_proof.verify(main_merkle_tree_root) {
            return Err(VerificationError::MainCodewordAuthenticationFailure);
        }
        profiler!(stop "Merkle verify (main tree)");

        profiler!(start "dequeue auxiliary elements");
        let aux_table_rows = proof_stream.dequeue()?.try_into_master_aux_table_rows()?;
        if num_revealed_elements != aux_table_rows.len() {
            return Err(VerificationError::IncorrectNumberOfAuxTableRows);
        }
        let aux_authentication_structure = proof_stream
            .dequeue()?
            .try_into_authentication_structure()?;
        let leaf_digests_aux = aux_table_rows
            .par_iter()
            .map(|row| row.as_slice())
            .map(XFieldElement::bfe_slice)
            .map(merkle_leaf)
            .collect();
        profiler!(stop "dequeue auxiliary elements");

        profiler!(start "Merkle verify (auxiliary tree)" ("hash"));
        let aux_merkle_tree_inclusion_proof = MerkleTreeInclusionProof {
            tree_height: merkle_tree_height,
            indexed_leafs: index_leaves(leaf_digests_aux),
            authentication_structure: aux_authentication_structure,
        };
        if !aux_merkle_tree_inclusion_proof.verify(auxiliary_tree_merkle_root) {
            return Err(VerificationError::AuxiliaryCodewordAuthenticationFailure);
        }
        profiler!(stop "Merkle verify (auxiliary tree)");

        profiler!(start "dequeue quotient segments' elements");
        let revealed_quotient_segments_elements =
            proof_stream.dequeue()?.try_into_quot_segments_elements()?;
        if num_revealed_elements != revealed_quotient_segments_elements.len() {
            return Err(VerificationError::IncorrectNumberOfQuotientSegmentElements);
        }
        let revealed_quotient_segments_digests = revealed_quotient_segments_elements
            .iter()
            .map(|row| row.as_slice())
            .map(XFieldElement::bfe_slice)
            .map(Tip5::hash_varlen)
            .collect();
        let revealed_quotient_authentication_structure = proof_stream
            .dequeue()?
            .try_into_authentication_structure()?;
        profiler!(stop "dequeue quotient segments' elements");

        profiler!(start "Merkle verify (combined quotient)" ("hash"));
        let quot_merkle_tree_inclusion_proof = MerkleTreeInclusionProof {
            tree_height: merkle_tree_height,
            indexed_leafs: index_leaves(revealed_quotient_segments_digests),
            authentication_structure: revealed_quotient_authentication_structure,
        };
        if !quot_merkle_tree_inclusion_proof.verify(quotient_codeword_merkle_root) {
            return Err(VerificationError::QuotientCodewordAuthenticationFailure);
        }
        profiler!(stop "Merkle verify (combined quotient)");

        profiler!(start "Merkle verify (obligations)" ("hash"));
        let obligation_values = match &obligation_check {
            None => vec![],
            Some(check) => {
                check
                    .read_openings(&mut proof_stream, revealed_current_row_indices)?
                    .0
            }
        };
        profiler!(stop "Merkle verify (obligations)");
        profiler!(stop "check leafs");

        profiler!(start "linear combination");
        for (query, (&row_idx, main_row, aux_row, quotient_segments_elements, &revealed_value)) in
            izip!(
                revealed_current_row_indices,
                main_table_rows,
                aux_table_rows,
                revealed_quotient_segments_elements,
                revealed_ldt_values,
            )
            .enumerate()
        {
            let main_row = Array1::from(main_row.to_vec());
            let aux_row = Array1::from(aux_row.to_vec());
            let current_ldt_domain_value = ldt.initial_domain().value(row_idx as u32);

            profiler!(start "main & aux elements" ("CC"));
            let main_and_aux_curr_row_element = Self::linearly_sum_main_and_aux_row(
                main_row.view(),
                aux_row.view(),
                main_and_aux_codeword_weights.view(),
            );
            profiler!(stop "main & aux elements");

            profiler!(start "quotient elements" ("CC"));
            let [
                first_quotient_segment,
                middle_quotient_segments @ ..,
                last_quotient_segment,
            ] = quotient_segments_elements;
            let shared_part = middle_quotient_segments
                .into_iter()
                .zip_eq(quot_segment_weights.iter().skip(1).dropping_back(1))
                .map(|(x, &w)| x * w)
                .sum::<XFieldElement>();
            let quotient_segments_curr_row_element_for_p =
                quot_segment_weights.first().copied().unwrap() * first_quotient_segment
                    + shared_part;
            let quotient_segments_curr_row_element_for_r =
                quot_segment_weights.last().copied().unwrap() * last_quotient_segment + shared_part;
            profiler!(stop "quotient elements");

            profiler!(start "DEEP update");
            let main_and_aux_curr_row_deep_value = Stark::deep_update(
                current_ldt_domain_value,
                main_and_aux_curr_row_element,
                out_of_domain_point_curr_row,
                out_of_domain_curr_row_main_and_aux_value,
            );
            let main_and_aux_next_row_deep_value = Stark::deep_update(
                current_ldt_domain_value,
                main_and_aux_curr_row_element,
                out_of_domain_point_next_row,
                out_of_domain_next_row_main_and_aux_value,
            );
            let quot_curr_row_pow_num_segments_deep_value = Stark::deep_update(
                current_ldt_domain_value,
                quotient_segments_curr_row_element_for_p,
                ood_point_curr_row_pow_num_segments,
                ood_curr_row_pow_num_segments_randomized_quotient_segment_value,
            );
            let quot_curr_row_times_zeta_pow_num_segments_deep_value = Stark::deep_update(
                current_ldt_domain_value,
                quotient_segments_curr_row_element_for_r,
                ood_point_curr_row_times_zeta_pow_num_segments,
                ood_curr_row_times_zeta_pow_num_segments_randomized_quotient_segment_value,
            );
            profiler!(stop "DEEP update");

            profiler!(start "combination codeword equality");
            let deep_value_components: [_; NUM_DEEP_CODEWORD_COMPONENTS] = [
                main_and_aux_curr_row_deep_value,
                main_and_aux_next_row_deep_value,
                quot_curr_row_pow_num_segments_deep_value,
                quot_curr_row_times_zeta_pow_num_segments_deep_value,
            ];
            let deep_value_components = Array1::from(deep_value_components.to_vec());
            let mut expected_value = weights.deep.dot(&deep_value_components);
            if let Some(check) = &obligation_check {
                expected_value += check.value(current_ldt_domain_value, &obligation_values[query]);
            }
            if revealed_value != expected_value {
                return Err(VerificationError::CombinationCodewordMismatch);
            };
            profiler!(stop "combination codeword equality");
        }
        profiler!(stop "linear combination");

        let Err(ProofStreamError::EmptyQueue) = proof_stream.dequeue() else {
            return Err(VerificationError::SuperfluousProofItems);
        };

        Ok(())
    }

    fn linearly_sum_main_and_aux_row<FF>(
        main_row: ArrayView1<FF>,
        aux_row: ArrayView1<XFieldElement>,
        weights: ArrayView1<XFieldElement>,
    ) -> XFieldElement
    where
        FF: FiniteField + Into<XFieldElement>,
        XFieldElement: Mul<FF, Output = XFieldElement>,
    {
        profiler!(start "collect");
        let mut row = main_row.map(|&element| element.into());
        row.append(ROW_AXIS, aux_row).unwrap();
        profiler!(stop "collect");
        profiler!(start "inner product");
        // todo: Try to get rid of this clone. The alternative line
        //   `let main_and_aux_element = (&weights * &summands).sum();`
        //   without cloning the weights does not compile for a seemingly
        //   nonsensical reason.
        let weights = weights.to_owned();
        let main_and_aux_element = (weights * row).sum();
        profiler!(stop "inner product");
        main_and_aux_element
    }
}

impl Stark {
    /// The [default](Self::default) of
    /// [`log2_stir_folding_factor`](Self::log2_stir_folding_factor).
    pub const DEFAULT_LOG2_STIR_FOLDING_FACTOR: usize = 3;

    /// Helps achieve Zero-Knowledge for the quotient table.
    ///
    /// This constant is publicly accessible but hidden from the documentation
    /// as using it requires intimate familiarity with the internals of
    /// Triton VM. It is probably only useful when re-implementing the
    /// [prover](Self::prove) or the [verifier](Self::verify).
    ///
    /// For more information on this constant and the constraints on it, see the
    /// chapter on “Zero-Knowledge” in the specification.
    #[doc(hidden)]
    pub const ZETA: BFieldElement = BFieldElement::new(3);

    /// Create a new STARK instance.
    ///
    /// The defining parameters are the [`security_level`](Self::security_level)
    /// and the log₂ of the [low-degree test's](LowDegreeTest)
    /// [expansion factor](Self::log2_ldt_expansion_factor).
    ///
    /// # Panics
    ///
    /// Panics if `log2_ldt_expansion_factor` is zero.
    pub fn new(security_level: usize, log2_ldt_expansion_factor: usize) -> Self {
        assert_ne!(
            0, log2_ldt_expansion_factor,
            "low-degree test expansion factor must be greater than one."
        );

        Stark {
            security_level,
            log2_ldt_expansion_factor,
            ldt_choice: None,
            soundness: ProximityRegime::default(),
            log2_stir_folding_factor: Self::DEFAULT_LOG2_STIR_FOLDING_FACTOR,
        }
    }

    #[must_use]
    pub fn with_ldt_choice(mut self, ldt_choice: LdtChoice) -> Self {
        self.ldt_choice = Some(ldt_choice);
        self
    }

    #[must_use]
    pub fn with_log2_stir_folding_factor(mut self, log2_stir_folding_factor: usize) -> Self {
        self.log2_stir_folding_factor = log2_stir_folding_factor;
        self
    }

    #[must_use]
    pub fn with_soundness(mut self, soundness: ProximityRegime) -> Self {
        self.soundness = soundness;
        self
    }

    /// Prove the correctness of the given [Claim] using the given
    /// [witness](AlgebraicExecutionTrace).
    ///
    /// This method should be the first option to consider for proving.
    /// For more control over the proving process, see [`Prover`].
    //
    // This pass-through method guarantees fresh prover randomness at each call.
    pub fn prove(
        &self,
        claim: &Claim,
        aet: &AlgebraicExecutionTrace,
    ) -> Result<Proof, ProvingError> {
        Prover::new(*self).prove(claim, aet)
    }

    /// Verify the accuracy of the given [Claim], supported by the [Proof].
    ///
    /// See also [`Verifier`].
    //
    // This pass-through method achieves symmetry with the [`Prover`].
    pub fn verify(&self, claim: &Claim, proof: &Proof) -> Result<(), VerificationError> {
        Verifier::new(*self).verify(claim, proof)
    }

    /// The length of the trace-randomized, padded trace.
    ///
    /// Guaranteed to be a power of two.
    //
    // There are several lower bounds on the required length of the randomized
    // trace, all of which have to be met:
    //
    // 1. The randomized trace domain must be long enough to include both, all
    //    elements of the padded trace and all trace randomizers.
    // 2. Due to the way we do trace randomization,
    //    a. the length of the trace domain must always be exactly half the
    //       length of the randomized trace domain, and
    //    b. the degree of the trace-randomized interpolation polynomial for any
    //       trace column must be less than the length of the randomized trace
    //       domain.
    //    These two conditions imply:
    //       len > degree(randomized_trace_column_interpolant)
    //     ⟺ len > num_trace_randomizers + degree(zerofier(trace_domain))
    //     ⟺ len > num_trace_randomizers + (len / 2)
    //     ⟺ len > 2·num_trace_randomizers
    // 3. Due to the way we randomize the segmented quotient table, the
    //    randomized trace length must equal or exceed the number of randomizers
    //    used for the (segmented) quotient table.
    fn randomized_trace_len(padded_height: usize, num_trace_randomizers: usize) -> usize {
        (padded_height + num_trace_randomizers)
            .max(2 * num_trace_randomizers + 1)
            .max(Self::num_quotient_table_randomizers(num_trace_randomizers))
            .next_power_of_two()
    }

    // For more details on this formula, see the specification's chapter on
    // Zero Knowledge, section “Quotient Table Randomization”.
    fn num_quotient_table_randomizers(num_trace_randomizers: usize) -> usize {
        (num_trace_randomizers + NUM_OUT_OF_DOMAIN_QUOTIENTS) * NUM_RANDOMIZED_QUOTIENT_SEGMENTS
    }

    /// An upper bound for the degree of any trace polynomial: one less than
    /// the length of the randomized trace domain. The verifier uses this
    /// bound. For the polynomials the AIR constrains, the prover knows a
    /// tighter one; see [`Self::max_constrained_trace_polynomial_degree`].
    pub(crate) fn interpolant_degree(padded_height: usize, num_trace_randomizers: usize) -> isize {
        (Self::randomized_trace_len(padded_height, num_trace_randomizers) - 1) as isize
    }

    /// The largest degree of any trace polynomial that the AIR constrains.
    ///
    /// A trace polynomial is the sum of the interpolant of a trace column,
    /// which has degree less than the padded height, and the product of the
    /// trace domain's zerofier, of degree `padded_height`, with the column's
    /// trace randomizer, which has as many coefficients as the column has
    /// trace randomizers.
    ///
    /// # Premise
    ///
    /// Every column the AIR constrains has at most `num_trace_randomizers`
    /// trace randomizers. Columns with more of them, like the batch
    /// randomizer, must not be constrained. The prover
    /// [asserts] this before it uses the bound.
    ///
    /// The prover's quotient domain is sized by this bound. If the premise
    /// were violated, the prover would compute a wrong quotient, and honest
    /// proofs would fail to verify. Whoever changes how trace randomizers are
    /// allotted has to adapt this function.
    ///
    /// [asserts]: crate::table::master_table::MasterTable::max_constrained_trace_polynomial_degree
    pub(crate) fn max_constrained_trace_polynomial_degree(
        padded_height: usize,
        num_trace_randomizers: usize,
    ) -> usize {
        // also correct without trace randomizers
        (padded_height + num_trace_randomizers).saturating_sub(1)
    }

    /// The upper bound to use for the maximum degree the quotients given the
    /// length of the trace and the number of trace randomizers. The degree
    /// of the quotients depends on the [AIR](air) constraints.
    pub fn max_degree(&self, padded_height: usize, num_trace_randomizers: usize) -> isize {
        let interpolant_degree = Self::interpolant_degree(padded_height, num_trace_randomizers);
        let max_constraint_degree_with_origin =
            max_degree_with_origin(interpolant_degree, padded_height);
        let max_constraint_degree = max_constraint_degree_with_origin.degree as u64;
        let min_arithmetic_domain_length_supporting_max_constraint_degree =
            max_constraint_degree.next_power_of_two();
        let max_degree_supported_by_that_smallest_arithmetic_domain =
            min_arithmetic_domain_length_supporting_max_constraint_degree - 1;

        max_degree_supported_by_that_smallest_arithmetic_domain as isize
    }

    /// The length of the trace domain of a proof with padded height
    /// `padded_height`: half the length of the randomized trace domain. It is
    /// larger than `padded_height` if the number of trace randomizers is.
    pub fn trace_domain_len(&self, padded_height: usize) -> Result<usize, LdtParameterError> {
        let ldt = self.ldt(padded_height)?;
        let num_trace_randomizers = Self::num_trace_randomizers(&*ldt);
        Ok(Self::randomized_trace_len(padded_height, num_trace_randomizers) / 2)
    }

    /// The degree bound of the codeword that the low-degree test `ldt` of this
    /// STARK decides: polynomials of smaller degree are low.
    pub fn ldt_degree_bound(&self, ldt: &dyn LowDegreeTest) -> usize {
        ldt.initial_domain().len() >> self.log2_ldt_expansion_factor
    }

    /// Derive the low-degree test (usually abbreviated “LDT”) for this STARK.
    ///
    /// The length of the [low-degree test domain](ArithmeticDomain) has a major
    /// influence on [proving](Prover::prove) time. It is influenced by the
    /// length of the [execution trace](AlgebraicExecutionTrace) and the
    /// [expansion factor](Self::log2_ldt_expansion_factor), a parameter.
    ///
    /// In principle, the low-degree test domain length is also influenced by
    /// the AIR's degree (see [`air::TARGET_DEGREE`]) as well as the number of
    /// quotient segments (see [`NUM_QUOTIENT_SEGMENTS`]): the higher the AIR's
    /// degree, and the lower the number of quotient segments, the larger the
    /// required low-degree test domain (with limits on all contributing
    /// factors).
    /// By choosing a number of segments that equals the AIR's degree, the
    /// influence of the AIR degree on the low-degree test domain can be fully
    /// mitigated.
    ///
    /// The parameter `padded_height` must be a power of 2. To ensure proper
    /// operation of this method, the parameter is
    /// [rounded](usize::next_power_of_two) before use.
    ///
    /// # Panics
    ///
    /// Panics if the `padded_height` exceeds `1 << (`[`usize::BITS`]` - 1)`.
    #[allow(deprecated)]
    pub fn ldt(&self, padded_height: usize) -> Result<Box<dyn LowDegreeTest>, LdtParameterError> {
        let ldt_choice = self.ldt_choice.unwrap_or(LdtChoice::Stir);
        let ldt = match ldt_choice {
            LdtChoice::Fri => Box::new(self.fri(padded_height)?) as Box<dyn LowDegreeTest>,
            LdtChoice::Stir => Box::new(self.stir(padded_height)?) as Box<dyn LowDegreeTest>,
        };

        Ok(ldt)
    }

    /// The number of [proof items](crate::proof_item::ProofItem) in a proof of
    /// the given padded height, which is the number of items that the
    /// [verifier](Verifier) reads.
    ///
    /// The parameter `padded_height` is rounded as in [`Stark::ldt`].
    ///
    /// # Errors
    ///
    /// Returns an error if the [low-degree test](Self::ldt) has no parameters
    /// for the padded height.
    ///
    /// # Panics
    ///
    /// Panics if the `padded_height` exceeds `1 << (`[`usize::BITS`]` - 1)`.
    #[allow(deprecated)]
    pub fn num_proof_items(&self, padded_height: usize) -> Result<usize, LdtParameterError> {
        // The padded height; the Merkle roots of the main, auxiliary, and
        // quotient tables; four out-of-domain rows; two out-of-domain quotient
        // segments; and, for each of the three tables, the revealed rows and
        // their authentication structure.
        const NUM_ITEMS_OUTSIDE_LDT: usize = 16;

        let num_ldt_items = match self.ldt_choice.unwrap_or(LdtChoice::Stir) {
            // The initial Merkle root, and the final round's polynomial and
            // response; per full round, a Merkle root, the out-of-domain
            // values, and a response.
            LdtChoice::Stir => 3 + 3 * self.stir(padded_height)?.round_queries().len(),
            // The first round's Merkle root and response, and the last
            // round's codeword and polynomial; per further round, a Merkle
            // root and a response.
            LdtChoice::Fri => 4 + 2 * self.fri(padded_height)?.num_rounds(),
        };

        Ok(NUM_ITEMS_OUTSIDE_LDT + num_ldt_items)
    }

    /// Derive an instance of [FRI](Fri) that's usable for the parameters of
    /// this STARK.
    ///
    /// The parameter `padded_height` must be a power of 2. To ensure proper
    /// operation of this method, the parameter is
    /// [rounded](usize::next_power_of_two) before use.
    ///
    /// # Panics
    ///
    /// Panics if the `padded_height` exceeds `1 << (`[`usize::BITS`]` - 1)`.
    //
    // This method is similar to [Stark::stir]; see there for further comments.
    #[deprecated(
        note = "STIR replaces FRI: its proofs are smaller at every padded height, \
                and tasm-lib verifies only STIR"
    )]
    #[allow(deprecated)]
    pub fn fri(&self, padded_height: usize) -> Result<Fri, LdtParameterError> {
        let padded_height = padded_height
            .checked_next_power_of_two()
            .expect("padded height drastically exceeds assumed maximum");
        let log2_padded_height = usize::try_from(padded_height.ilog2()).expect(U32_TO_USIZE_ERR);

        let mut fri_parameters = FriParameters {
            security_level: self.security_level,
            soundness: self.soundness,
            log2_initial_expansion_factor: self.log2_ldt_expansion_factor,
            log2_high_degree_bound: log2_padded_height,
        };

        for _ in 0..=ArithmeticDomain::LOG2_MAX_LEN {
            fri_parameters.log2_high_degree_bound += 1;
            let fri = Fri::try_from(fri_parameters)?;

            let expansion_factor = fri_parameters.expansion_factor();
            if Self::is_ldt_initial_domain_large_enough(&fri, padded_height, expansion_factor) {
                return Ok(fri);
            }
        }
        panic!("internal error: no suitable FRI parameters found; this should be unreachable");
    }

    /// Derive an instance of [STIR](Stir) that's usable for the parameters of
    /// this STARK.
    ///
    /// The parameter `padded_height` must be a power of 2. To ensure proper
    /// operation of this method, the parameter is
    /// [rounded](usize::next_power_of_two) before use.
    ///
    /// # Panics
    ///
    /// Panics if the `padded_height` exceeds `1 << (`[`usize::BITS`]` - 1)`.
    pub fn stir(&self, padded_height: usize) -> Result<Stir, LdtParameterError> {
        let padded_height = padded_height
            .checked_next_power_of_two()
            .expect("padded height drastically exceeds assumed maximum");
        let log2_padded_height = usize::try_from(padded_height.ilog2()).expect(U32_TO_USIZE_ERR);

        // The reason that the bound at which a polynomial is considered to be
        // of “high” degree equals the padded height is a bit subtle:
        // A polynomial interpolating through `padded_height` points is of
        // degree `padded_height - 1`. This is the highest degree that the
        // low-degree test should accept as “low.” Polynomials of degree
        // `padded_height` (and higher) have “high” degree.
        let log2_high_degree_bound = log2_padded_height;
        let mut stir_parameters = StirParameters {
            security_level: self.security_level,
            soundness: self.soundness,
            log2_folding_factor: self.log2_stir_folding_factor,
            log2_initial_expansion_factor: self.log2_ldt_expansion_factor,
            log2_high_degree_bound,
        };

        // The initial domain of STIR must be longer than the length of the
        // randomized trace (after accounting for the expansion factor).
        // However, the STIR instance itself influences the number of trace
        // randomizers, and good luck writing out the direct dependency between
        // the `log2_high_degree_bound` and the number of trace randomizers. I'm
        // sure it can be done, I'm not sure if it's worth the effort. Instead,
        // we perform a linear search for the smallest factor by which to grow
        // the initial domain such that it is big enough.
        //
        // While a binary search would be faster asymptotically, we expect to
        // find the factor very quickly (usually on the first iteration) since a
        // doubling in the domain size grants ample additional space if the
        // `padded_height` is sufficiently large. It's only for very small
        // `padded_heights` that additional iterations are necessary, and there,
        // things are fast anyway.
        //
        // A tighter bound for the maximum number of iterations exists. However,
        // too-large domains cause an unsuccessful derivation of STIR and an
        // early return. Therefore, it's fine to use the absolute maximum here.
        for _ in 0..=ArithmeticDomain::LOG2_MAX_LEN {
            stir_parameters.log2_high_degree_bound += 1;
            let stir = Stir::try_from(stir_parameters)?;

            let expansion_factor = stir_parameters.expansion_factor();
            if Self::is_ldt_initial_domain_large_enough(&stir, padded_height, expansion_factor) {
                return Ok(stir);
            }
        }
        panic!("internal error: no suitable STIR parameters found; this should be unreachable");
    }

    /// Check whether the initial domain of the given low-degree test is large
    /// enough for the given parameters.
    fn is_ldt_initial_domain_large_enough(
        ldt: &dyn LowDegreeTest,
        padded_height: usize,
        expansion_factor: usize,
    ) -> bool {
        let num_trace_randomizers = Self::num_trace_randomizers(ldt);
        let randomized_trace_len = Self::randomized_trace_len(padded_height, num_trace_randomizers);

        ldt.initial_domain().len() >= randomized_trace_len * expansion_factor
    }

    /// The number of trace randomizers to use.
    ///
    /// Each column of the [main](MasterMainTable) and
    /// [auxiliary](MasterAuxTable) must be trace-randomized with this many
    /// rows in order for the STARK to be Zero-Knowledge. The value
    /// returned by this function corresponds to the symbol "h" in the
    /// documentation.
    ///
    /// The type of the trace randomizers must be of the table's corresponding
    /// field, _i.e._, [base field](BFieldElement) elements for the main table
    /// and [extension field](XFieldElement) elements for the auxiliary table.
    pub(crate) fn num_trace_randomizers(ldt: &dyn LowDegreeTest) -> usize {
        // For a detailed explanation of this formula, see the specification's
        // chapter on Zero Knowledge, section “Randomized Trace Polynomials”.
        ldt.num_first_round_queries()
            + NUM_QUOTIENT_SEGMENTS * x_field_element::EXTENSION_DEGREE * AIR_FAN_IN
            + 1
    }

    /// The out-of-domain point α, sampled again until `α^k` lies outside the
    /// base field, for `k` the number of quotient segments. Then α, gα, `α^k`
    /// and `(ζα)^k` all lie outside the base field, which contains every
    /// domain, so no zerofier vanishes at α and no DEEP update divides by 0.
    pub fn sample_out_of_domain_point(proof_stream: &mut ProofStream) -> XFieldElement {
        let k = NUM_QUOTIENT_SEGMENTS as u32;
        proof_stream.sample_scalars_until(1, |a| a[0].mod_pow_u32(k).unlift().is_none())[0]
    }

    /// Given `f(x)` (the in-domain evaluation of polynomial `f` in `x`), the
    /// domain point `x` at which polynomial `f` was evaluated, the
    /// out-of-domain evaluation `f(α)`, and the out-of-domain domain point
    /// `α`, apply the DEEP update: `(f(x) - f(α)) / (x - α)`.
    #[inline]
    fn deep_update(
        in_domain_point: BFieldElement,
        in_domain_value: XFieldElement,
        out_of_domain_point: XFieldElement,
        out_of_domain_value: XFieldElement,
    ) -> XFieldElement {
        (in_domain_value - out_of_domain_value) / (in_domain_point - out_of_domain_point)
    }
}

/// The linear combination `weight · polynomial + Σ weights[i] · summands[i]`,
/// computed in parallel over the coefficients and in `polynomial`'s buffer.
/// Sequential polynomial arithmetic costs one pass over memory per operation,
/// which adds up for long polynomials.
fn par_linear_combination(
    polynomial: Polynomial<XFieldElement>,
    weight: XFieldElement,
    summands: &[&Polynomial<XFieldElement>],
    weights: &[XFieldElement],
) -> Polynomial<'static, XFieldElement> {
    assert_eq!(summands.len(), weights.len());
    let summands = summands.iter().map(|p| p.coefficients()).collect_vec();
    let mut coefficients = polynomial.into_coefficients();
    let len = summands
        .iter()
        .map(|s| s.len())
        .fold(coefficients.len(), usize::max);
    coefficients.reserve_exact(len - coefficients.len());
    coefficients.resize(len, XFieldElement::ZERO);
    coefficients
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, coefficient)| {
            *coefficient = summands
                .iter()
                .zip(weights)
                .filter_map(|(s, &w)| s.get(i).map(|&c| c * w))
                .fold(*coefficient * weight, |acc, x| acc + x);
        });
    Polynomial::new(coefficients)
}

impl Default for Stark {
    fn default() -> Self {
        Stark::new(160, 2)
    }
}

impl Default for Prover {
    fn default() -> Self {
        Self::new(Stark::default())
    }
}

impl<'a> Arbitrary<'a> for Stark {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let stark = Stark {
            security_level: u.int_in_range(1..=490)?,
            log2_ldt_expansion_factor: u.int_in_range(1..=8)?,
            ldt_choice: Some(LdtChoice::arbitrary(u)?),
            soundness: ProximityRegime::arbitrary(u)?,
            log2_stir_folding_factor: Self::DEFAULT_LOG2_STIR_FOLDING_FACTOR,
        };

        Ok(stark)
    }
}

/// The powers `x^0, x^1, …, x^(n-1)`.
fn powers_of(x: XFieldElement, n: usize) -> Vec<XFieldElement> {
    std::iter::successors(Some(XFieldElement::ONE), |&p| Some(p * x))
        .take(n)
        .collect()
}

/// Fiat-Shamir-sampled challenges to compress a row into a single
/// [extension field element][XFieldElement].
///
/// Univariate batching: one indeterminate per category, and the weights are
/// its powers. Main and auxiliary columns form one category, with the
/// indeterminate α: auxiliary column `j` has weight `α^j`, and main column `j`
/// has weight `α^(S + L - 1 - j)`, with S and L as in [`batching_weights`].
/// The indeterminates α, β and γ are μ, ν and γ of the chapter Soundness of
/// the specification.
struct LinearCombinationWeights {
    /// of length [`MasterMainTable::NUM_COLUMNS`]
    main: Array1<XFieldElement>,

    /// of length [`MasterAuxTable::NUM_COLUMNS`]
    aux: Array1<XFieldElement>,

    /// of length [`NUM_RANDOMIZED_QUOTIENT_SEGMENTS`]
    quot_segments: Array1<XFieldElement>,

    /// of length [`NUM_DEEP_CODEWORD_COMPONENTS`]
    deep: Array1<XFieldElement>,
}

/// The weights of the auxiliary and of the main columns in the batched
/// codeword, given the batching indeterminate α.
///
/// Every column has its own power of α, as the univariate batching of the
/// chapter Soundness requires. Auxiliary column j has weight α^j. Main column
/// j has weight α^(S + L - 1 - j), with S = [`MAIN_WEIGHT_SHIFT`] and L =
/// [`MAIN_LEAF_WORDS`]: `b_absorb_horner10` folds the words of the main leaf,
/// the row followed by the padding of [`Tip5::hash_varlen`], the first word
/// the highest coefficient, and `x_absorb_horner3` continues from that value
/// over the auxiliary leaf, which multiplies it by α^S. The padding's one
/// would add α^(S + L - 1 - NUM_MAIN); [`main_accumulator_start`] cancels it.
pub fn batching_weights(alpha: XFieldElement) -> (Vec<XFieldElement>, Vec<XFieldElement>) {
    const NUM_MAIN: usize = MasterMainTable::NUM_COLUMNS;
    let aux = powers_of(alpha, MasterAuxTable::NUM_COLUMNS);
    let shift = alpha.mod_pow_u64((MAIN_WEIGHT_SHIFT + MAIN_LEAF_WORDS - NUM_MAIN) as u64);
    let mut main = powers_of(alpha, NUM_MAIN);
    main.reverse();
    let main = main.into_iter().map(|w| shift * w).collect();
    (aux, main)
}

/// The number of words that `b_absorb_horner10` folds for a row of the main
/// table: the row and the padding of [`Tip5::hash_varlen`].
pub const MAIN_LEAF_WORDS: usize =
    (MasterMainTable::NUM_COLUMNS + 1).div_ceil(tip5::RATE) * tip5::RATE;

/// The start of the accumulator of the main leaf, -α^-(NUM_MAIN + 1). Horner's
/// rule over the L = [`MAIN_LEAF_WORDS`] words of the leaf multiplies it by
/// α^L, and the padding's one, word NUM_MAIN, adds α^(L - 1 - NUM_MAIN): the
/// two cancel.
pub fn main_accumulator_start(alpha: XFieldElement) -> XFieldElement {
    -alpha
        .inverse()
        .mod_pow_u64((MasterMainTable::NUM_COLUMNS + 1) as u64)
}

/// The shift S of the exponents of the weights of the main columns, see
/// [`batching_weights`]: the number of auxiliary columns, rounded up to a
/// multiple of 3, as
/// [`merkle_leaf_words`](crate::table::master_table::merkle_leaf_words) pads
/// an auxiliary leaf.
pub const MAIN_WEIGHT_SHIFT: usize = 3 * MasterAuxTable::NUM_COLUMNS.div_ceil(3);

impl LinearCombinationWeights {
    fn sample(proof_stream: &mut ProofStream) -> Self {
        let [alpha, beta, gamma] = proof_stream.sample_scalars(3).try_into().unwrap();
        let (aux, main) = batching_weights(alpha);

        Self {
            main: main.into(),
            aux: aux.into(),
            quot_segments: powers_of(beta, NUM_RANDOMIZED_QUOTIENT_SEGMENTS).into(),
            deep: powers_of(gamma, NUM_DEEP_CODEWORD_COMPONENTS).into(),
        }
    }

    fn main_and_aux(&self) -> Array1<XFieldElement> {
        let main = self.main.clone().into_iter();
        main.chain(self.aux.clone()).collect()
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod soundness_doc;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::collections::HashSet;
    use std::fmt::Formatter;
    use std::ops::RangeInclusive;

    use air::AIR;
    use air::challenge_id::ChallengeId::StandardInputIndeterminate;
    use air::challenge_id::ChallengeId::StandardOutputIndeterminate;
    use air::cross_table_argument::CrossTableArg;
    use air::cross_table_argument::EvalArg;
    use air::cross_table_argument::GrandCrossTableArg;
    use air::table::TableId;
    use air::table::cascade::CascadeTable;
    use air::table::hash::HashTable;
    use air::table::jump_stack::JumpStackTable;
    use air::table::lookup::LookupTable;
    use air::table::op_stack::OpStackTable;
    use air::table::processor::ProcessorTable;
    use air::table::program::ProgramTable;
    use air::table::ram;
    use air::table::ram::RamTable;
    use air::table::u32::U32Table;
    use air::table_column::MasterAuxColumn;
    use air::table_column::MasterMainColumn;
    use air::table_column::OpStackMainColumn;
    use air::table_column::ProcessorAuxColumn::InputTableEvalArg;
    use air::table_column::ProcessorAuxColumn::OutputTableEvalArg;
    use air::table_column::ProcessorMainColumn;
    use air::table_column::RamMainColumn;
    use assert2::assert;
    use assert2::check;
    use assert2::let_assert;
    use constraint_circuit::ConstraintCircuitBuilder;
    use isa::error::OpStackError;
    use isa::instruction::Instruction;
    use isa::op_stack::OpStackElement;
    use itertools::izip;
    use num_traits::One;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;
    use rand::RngExt;

    use strum::EnumCount;
    use strum::IntoEnumIterator;
    use thiserror::Error;
    use twenty_first::math::other::random_elements;

    use super::*;
    use crate::PublicInput;
    use crate::config::CacheDecision;
    use crate::error::InstructionError;
    use crate::low_degree_test::tests::LdtStats;
    use crate::shared_tests::TestableProgram;
    use crate::table::auxiliary_table;
    use crate::table::auxiliary_table::Evaluable;
    use crate::table::master_table::MasterAuxTable;
    use crate::table::master_table::tests::low_degree_extend_all_columns;
    use crate::tests::proptest;
    use crate::tests::test;
    use crate::triton_program;
    use crate::vm::NonDeterminism;
    use crate::vm::VM;
    use crate::vm::tests::ProgramForMerkleTreeUpdate;
    use crate::vm::tests::ProgramForRecurseOrReturn;
    use crate::vm::tests::ProgramForSpongeAndHashInstructions;
    use crate::vm::tests::property_based_test_program_for_and;
    use crate::vm::tests::property_based_test_program_for_assert_vector;
    use crate::vm::tests::property_based_test_program_for_div_mod;
    use crate::vm::tests::property_based_test_program_for_eq;
    use crate::vm::tests::property_based_test_program_for_is_u32;
    use crate::vm::tests::property_based_test_program_for_log2floor;
    use crate::vm::tests::property_based_test_program_for_lsb;
    use crate::vm::tests::property_based_test_program_for_lt;
    use crate::vm::tests::property_based_test_program_for_pop_count;
    use crate::vm::tests::property_based_test_program_for_pow;
    use crate::vm::tests::property_based_test_program_for_random_ram_access;
    use crate::vm::tests::property_based_test_program_for_split;
    use crate::vm::tests::property_based_test_program_for_xb_dot_step;
    use crate::vm::tests::property_based_test_program_for_xor;
    use crate::vm::tests::property_based_test_program_for_xx_dot_step;
    use crate::vm::tests::test_program_0_lt_0;
    use crate::vm::tests::test_program_claim_in_ram_corresponds_to_currently_running_program;
    use crate::vm::tests::test_program_for_add_mul_invert;
    use crate::vm::tests::test_program_for_and;
    use crate::vm::tests::test_program_for_assert_vector;
    use crate::vm::tests::test_program_for_call_recurse_return;
    use crate::vm::tests::test_program_for_div_mod;
    use crate::vm::tests::test_program_for_divine;
    use crate::vm::tests::test_program_for_eq;
    use crate::vm::tests::test_program_for_halt;
    use crate::vm::tests::test_program_for_hash;
    use crate::vm::tests::test_program_for_log2floor;
    use crate::vm::tests::test_program_for_lsb;
    use crate::vm::tests::test_program_for_lt;
    use crate::vm::tests::test_program_for_many_sponge_instructions;
    use crate::vm::tests::test_program_for_merkle_step_left_sibling;
    use crate::vm::tests::test_program_for_merkle_step_mem_left_sibling;
    use crate::vm::tests::test_program_for_merkle_step_mem_right_sibling;
    use crate::vm::tests::test_program_for_merkle_step_right_sibling;
    use crate::vm::tests::test_program_for_pop_count;
    use crate::vm::tests::test_program_for_pow;
    use crate::vm::tests::test_program_for_push_pop_dup_swap_nop;
    use crate::vm::tests::test_program_for_read_io_write_io;
    use crate::vm::tests::test_program_for_recurse_or_return;
    use crate::vm::tests::test_program_for_skiz;
    use crate::vm::tests::test_program_for_split;
    use crate::vm::tests::test_program_for_sponge_instructions;
    use crate::vm::tests::test_program_for_sponge_instructions_2;
    use crate::vm::tests::test_program_for_starting_with_pop_count;
    use crate::vm::tests::test_program_for_write_mem_read_mem;
    use crate::vm::tests::test_program_for_x_invert;
    use crate::vm::tests::test_program_for_xb_mul;
    use crate::vm::tests::test_program_for_xor;
    use crate::vm::tests::test_program_for_xx_add;
    use crate::vm::tests::test_program_for_xx_mul;
    use crate::vm::tests::test_program_hash_nop_nop_lt;

    impl Stark {
        pub const LOW_SECURITY_LEVEL: usize = 32;

        pub fn low_security() -> Self {
            let log_expansion_factor = 2;
            Stark::new(Self::LOW_SECURITY_LEVEL, log_expansion_factor)
        }
    }

    /// Quotient table randomization scales the indeterminate by ζ^k with every
    /// substitution, so it is the powers of ζ^k – not those of ζ – that the
    /// specification's chapter on Zero-Knowledge constrains. Here: ζ^k must
    /// have multiplicative order larger than k.
    #[macro_rules_attr::apply(test)]
    fn zeta_to_the_k_has_sufficiently_large_multiplicative_order() {
        let k = NUM_QUOTIENT_SEGMENTS as u64;
        assert!((0..=k).map(|m| Stark::ZETA.mod_pow(m * k)).all_unique());
    }

    /// The out-of-domain and in-domain indeterminates of the randomized
    /// quotient table conflict exactly if `α^k == ζ^(Δ·k)·x` for a revealed
    /// in-domain point `x` and some `-k <= Δ < k`. Sweep Δ across that range
    /// and just past both of its ends.
    #[macro_rules_attr::apply(test)]
    fn zero_knowledge_is_violated_exactly_for_conflicting_out_of_domain_points() {
        let k = NUM_QUOTIENT_SEGMENTS as i64;
        let zeta_to_the_k = Stark::ZETA.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);

        // α is in the base field, guaranteeing that α^k is, too.
        let out_of_domain_point = xfe!(1337);
        let ood_point_to_the_k = out_of_domain_point
            .mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32)
            .unlift()
            .unwrap();

        // Conflict iff α^k == ζ^(Δ·k)·x, i.e., iff x == ζ^(-Δ·k)·α^k.
        let conflicting_in_domain_point = |delta: i64| {
            let power_of_zeta_to_the_k = zeta_to_the_k.mod_pow(delta.unsigned_abs());
            match delta >= 0 {
                true => ood_point_to_the_k / power_of_zeta_to_the_k,
                false => ood_point_to_the_k * power_of_zeta_to_the_k,
            }
        };

        for delta in -k - 2..k + 2 {
            let expected_violation = (-k..k).contains(&delta);
            let in_domain_point = conflicting_in_domain_point(delta);
            let is_violated =
                Prover::zero_knowledge_is_violated(out_of_domain_point, [in_domain_point]);
            assert_eq!(expected_violation, is_violated, "for Δ = {delta}");
        }

        // An out-of-domain point without a base field α^k can never conflict.
        let out_of_domain_point = xfe!([1, 2, 3]);
        assert!(!Prover::zero_knowledge_is_violated(
            out_of_domain_point,
            [ood_point_to_the_k]
        ));
    }

    /// none of the powers ζ^(m·k) are an element of the field's 2-adic subgroups
    #[macro_rules_attr::apply(test)]
    fn zeta_to_the_ks_powers_are_not_in_2_adic_subgroups() {
        let k = NUM_QUOTIENT_SEGMENTS as u64;
        for m in 1..=k {
            let mut zeta = Stark::ZETA.mod_pow(m * k);
            for j in 0..=ArithmeticDomain::LOG2_MAX_LEN {
                assert!(!zeta.is_one(), "(ζ^({m}·{k}))^(2^{j}) must not be 1");
                zeta = zeta.square();
            }
        }
    }

    #[macro_rules_attr::apply(proptest)]
    fn two_default_provers_have_different_randomness_seeds() {
        let seed = || Prover::default().randomness_seed;
        prop_assert_ne!(seed(), seed());
    }

    #[macro_rules_attr::apply(test)]
    fn quotient_segments_are_independent_of_table_caching() {
        fn assert_independence(test_program: TestableProgram, expect_quotient_overflow: bool) {
            let artifacts = test_program.generate_proof_artifacts();
            let mut main = artifacts.master_main_table;
            let mut aux = artifacts.master_aux_table;
            let ch = artifacts.challenges;
            let has_quotient_overflow = main.domains().quotient_overflow.is_some();
            assert_eq!(expect_quotient_overflow, has_quotient_overflow);

            let weights = StdRng::seed_from_u64(1632525295622789151)
                .random::<[XFieldElement; MasterAuxTable::NUM_CONSTRAINTS]>();

            debug_assert!(main.ldt_domain_table().is_none());
            debug_assert!(aux.ldt_domain_table().is_none());
            let jit_segments =
                Prover::compute_quotient_segments(&mut main, &mut aux, &ch, &weights);

            debug_assert!(main.ldt_domain_table().is_none());
            low_degree_extend_all_columns(&mut main);
            debug_assert!(main.ldt_domain_table().is_some());

            debug_assert!(aux.ldt_domain_table().is_none());
            low_degree_extend_all_columns(&mut aux);
            debug_assert!(aux.ldt_domain_table().is_some());

            let cache_segments =
                Prover::compute_quotient_segments(&mut main, &mut aux, &ch, &weights);

            assert_eq!(jit_segments, cache_segments);

            // the just-in-time path must cope with interpolated traces
            main.clear_cache();
            aux.clear_cache();
            aux.interpolate_trace();
            let half_interpolated_segments =
                Prover::compute_quotient_segments(&mut main, &mut aux, &ch, &weights);
            assert!(!main.trace_is_interpolated());
            assert!(aux.trace_is_interpolated());
            assert_eq!(jit_segments, half_interpolated_segments);

            main.interpolate_trace();
            let interpolated_segments =
                Prover::compute_quotient_segments(&mut main, &mut aux, &ch, &weights);
            assert!(main.trace_is_interpolated());
            assert!(aux.trace_is_interpolated());
            assert_eq!(jit_segments, interpolated_segments);
        }

        // ensure caching _can_ happen by overwriting environment variables
        crate::config::overwrite_lde_trace_caching_to(CacheDecision::Cache);

        let short_program = TestableProgram::new(triton_program!(halt));
        let long_program =
            TestableProgram::new(crate::example_programs::FIBONACCI_SEQUENCE.clone())
                .with_input(bfe_array![300]);
        // Only for the longer trace, the quotient domain is short enough for
        // the quotient to not fit.
        assert_independence(short_program, false);
        assert_independence(long_program, true);
    }

    /// [`Stark::compute_quotient_segments`] takes mutable references to both,
    /// the main and the auxiliary tables. It is vital that certain
    /// information is _not_ mutated.
    #[macro_rules_attr::apply(test)]
    fn computing_quotient_segments_does_not_change_execution_trace() {
        fn assert_no_trace_mutation(cache_decision: CacheDecision) {
            crate::config::overwrite_lde_trace_caching_to(cache_decision);

            let test_program = TestableProgram::new(triton_program!(halt));
            let artifacts = test_program.generate_proof_artifacts();
            let mut main = artifacts.master_main_table;
            let mut aux = artifacts.master_aux_table;
            let ch = artifacts.challenges;

            let original_main_trace = main.trace_table().to_owned();
            let original_aux_trace = aux.trace_table().to_owned();

            if cache_decision == CacheDecision::Cache {
                low_degree_extend_all_columns(&mut main);
                assert!(main.ldt_domain_table().is_some());

                low_degree_extend_all_columns(&mut aux);
                assert!(aux.ldt_domain_table().is_some());
            }

            let weights = StdRng::seed_from_u64(15157673430940347283)
                .random::<[XFieldElement; MasterAuxTable::NUM_CONSTRAINTS]>();
            let _segments = Prover::compute_quotient_segments(&mut main, &mut aux, &ch, &weights);

            assert_eq!(original_main_trace, main.trace_table());
            assert_eq!(original_aux_trace, aux.trace_table());
        }

        assert_no_trace_mutation(CacheDecision::Cache);
        assert_no_trace_mutation(CacheDecision::NoCache);
    }

    #[macro_rules_attr::apply(proptest(cases = 100))]
    fn randomized_quotient_segment_codewords_and_polynomials_correspond(
        #[strategy(arb())] stark: Stark,
        seed: <StdRng as SeedableRng>::Seed,
        #[strategy(3..=10)]
        #[map(|l2_ph| 1_usize << l2_ph)]
        padded_height: usize,
        #[strategy(arb())] segment_polys: [Polynomial<'static, XFieldElement>;
            NUM_QUOTIENT_SEGMENTS],
    ) {
        let prover = Prover::new(stark).set_randomness_seed_which_may_break_zero_knowledge(seed);
        let Ok(ldt) = prover.parameters.ldt(padded_height) else {
            return Err(TestCaseError::Reject("parameters should be valid".into()));
        };
        let num_trace_randomizers = Stark::num_trace_randomizers(&*ldt);
        let ldt_domain = ldt.initial_domain();
        let (codewords, polys) = prover.randomize_quotient_segments(
            ldt_domain,
            num_trace_randomizers,
            segment_polys.clone(),
        );

        // s_i(x) = q_i(x) - ζ^i·s_(i+1)(ζ^k·x)
        let zeta_to_the_k = Stark::ZETA.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        for (i, q_i) in segment_polys.into_iter().enumerate() {
            let zeta_to_the_i = Stark::ZETA.mod_pow_u32(i as u32);
            let s_i = q_i - polys[i + 1].scale(zeta_to_the_k).scalar_mul(zeta_to_the_i);
            prop_assert_eq!(&s_i, &polys[i]);
        }

        for (codeword, poly) in codewords.axis_iter(COL_AXIS).zip_eq(polys) {
            let poly_again = ldt_domain.interpolate(codeword.as_slice().unwrap());
            prop_assert_eq!(poly, poly_again);
        }
    }

    #[macro_rules_attr::apply(test)]
    fn supplying_prover_randomness_seed_fully_derandomizes_produced_proof() {
        let TestableProgram {
            program,
            public_input,
            non_determinism,
            stark,
        } = program_executing_every_instruction();

        let claim = Claim::about_program(&program).with_input(public_input.clone());
        let (aet, output) = VM::trace_execution(program, public_input, non_determinism).unwrap();
        let claim = claim.with_output(output);

        let mut rng = StdRng::seed_from_u64(3351975627407608972);
        let proof = Prover::new(stark)
            .set_randomness_seed_which_may_break_zero_knowledge(rng.random())
            .prove(&claim, &aet)
            .unwrap();

        insta::assert_snapshot!(
            Tip5::hash(&proof),
            @"16955602802796993990,\
            12380451878558810750,\
            05109872951605344536,\
            12760333093718430489,\
            16980235343805580440",
        );
    }

    #[macro_rules_attr::apply(test)]
    fn too_low_padded_height_results_in_immediate_verification_failure() {
        let program = triton_program!(halt);
        let claim = Claim::about_program(&program);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())
                .unwrap();
        assert!(aet.padded_height() >= 1 << MIN_LOG2_PADDED_HEIGHT);

        let stark = Stark::low_security();
        let proof = stark.prove(&claim, &aet).unwrap();
        let mut proof_stream = ProofStream::try_from(&proof).unwrap();
        for proof_item in &mut proof_stream.items {
            if let ProofItem::Log2PaddedHeight(h) = proof_item {
                *h = MIN_LOG2_PADDED_HEIGHT - 1
            };
        }
        let proof = Proof::from(proof_stream);
        let verdict = stark.verify(&claim, &proof);
        let_assert!(Err(VerificationError::Log2PaddedHeightTooSmall) = verdict);
    }

    #[macro_rules_attr::apply(proptest)]
    fn too_high_padded_height_results_in_immediate_verification_failure(
        #[strategy(prop_oneof![Just(MAX_LOG2_PADDED_HEIGHT + 1), (MAX_LOG2_PADDED_HEIGHT + 1)..])]
        height: u32,
    ) {
        let program = triton_program!(halt);
        let claim = Claim::about_program(&program);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())?;

        let stark = Stark::low_security();
        let proof = stark.prove(&claim, &aet)?;
        let mut proof_stream = ProofStream::try_from(&proof)?;
        for proof_item in &mut proof_stream.items {
            if let ProofItem::Log2PaddedHeight(h) = proof_item {
                *h = height
            };
        }
        let proof = Proof::from(proof_stream);

        let verdict = stark.verify(&claim, &proof);
        let_assert!(Err(VerificationError::Log2PaddedHeightTooLarge) = verdict);
    }

    #[macro_rules_attr::apply(test)]
    fn prover_rejects_padded_height_the_verifier_rejects() {
        let max = 1 << MAX_LOG2_PADDED_HEIGHT;
        assert!(Prover::ensure_verifiable_padded_height(max).is_ok());
        let_assert!(
            Err(ProvingError::PaddedHeightTooLarge { log2_padded_height }) =
                Prover::ensure_verifiable_padded_height(2 * max)
        );
        assert!(MAX_LOG2_PADDED_HEIGHT + 1 == log2_padded_height);
    }

    #[macro_rules_attr::apply(test)]
    fn proof_with_too_few_main_rows_doesnt_panic() {
        let program = triton_program!(halt);
        let claim = Claim::about_program(&program);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())
                .unwrap();
        let stark = Stark::low_security();
        let proof = stark.prove(&claim, &aet).unwrap();

        let mut proof_stream = ProofStream::try_from(&proof).unwrap();
        let main_rows = proof_stream
            .items
            .iter_mut()
            .find(|item| matches!(item, ProofItem::MasterMainTableRows(_)))
            .unwrap();
        let ProofItem::MasterMainTableRows(main_rows) = main_rows else {
            unreachable!()
        };
        main_rows.pop();
        let proof = Proof::from(proof_stream);

        let verdict = stark.verify(&claim, &proof);
        let_assert!(Err(VerificationError::IncorrectNumberOfMainTableRows) = verdict);
    }

    #[macro_rules_attr::apply(test)]
    fn proof_with_too_few_aux_rows_doesnt_panic() {
        let program = triton_program!(halt);
        let claim = Claim::about_program(&program);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())
                .unwrap();
        let stark = Stark::low_security();
        let proof = stark.prove(&claim, &aet).unwrap();

        let mut proof_stream = ProofStream::try_from(&proof).unwrap();
        let aux_rows = proof_stream
            .items
            .iter_mut()
            .find(|item| matches!(item, ProofItem::MasterAuxTableRows(_)))
            .unwrap();
        let ProofItem::MasterAuxTableRows(aux_rows) = aux_rows else {
            unreachable!()
        };
        aux_rows.pop();
        let proof = Proof::from(proof_stream);

        let verdict = stark.verify(&claim, &proof);
        let_assert!(Err(VerificationError::IncorrectNumberOfAuxTableRows) = verdict);
    }

    #[macro_rules_attr::apply(test)]
    fn proof_with_too_few_quotient_segment_elements_doesnt_panic() {
        let program = triton_program!(halt);
        let claim = Claim::about_program(&program);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())
                .unwrap();
        let stark = Stark::low_security();
        let proof = stark.prove(&claim, &aet).unwrap();

        let mut proof_stream = ProofStream::try_from(&proof).unwrap();
        let quot_seg_elems = proof_stream
            .items
            .iter_mut()
            .find(|item| matches!(item, ProofItem::QuotientSegmentsElements(_)))
            .unwrap();
        let ProofItem::QuotientSegmentsElements(quot_seg_elems) = quot_seg_elems else {
            unreachable!()
        };
        quot_seg_elems.pop();
        let proof = Proof::from(proof_stream);

        let verdict = stark.verify(&claim, &proof);
        let_assert!(Err(VerificationError::IncorrectNumberOfQuotientSegmentElements) = verdict);
    }

    #[macro_rules_attr::apply(test)]
    fn proof_with_spurious_trailing_item_is_rejected() {
        let program = triton_program!(halt);
        let claim = Claim::about_program(&program);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())
                .unwrap();
        let stark = Stark::low_security();
        let proof = stark.prove(&claim, &aet).unwrap();

        let mut proof_stream = ProofStream::try_from(&proof).unwrap();
        proof_stream.enqueue(ProofItem::MerkleRoot(Digest::default()));
        let proof = Proof::from(proof_stream);

        let verdict = stark.verify(&claim, &proof);
        let_assert!(Err(VerificationError::SuperfluousProofItems) = verdict);
    }

    #[macro_rules_attr::apply(test)]
    fn print_ram_table_example_for_specification() {
        let program = triton_program!(
            push 20 push 100 write_mem 1 pop 1  // write 20 to address 100
            push 5 push 6 push 7 push 8 push 9
            push 42 write_mem 5 pop 1           // write 5..=9 to addresses 42..=46
            push 42 read_mem 1 pop 2            // read from address 42
            push 45 read_mem 3 pop 4            // read from address 42..=44
            push 17 push 18 push 19
            push 43 write_mem 3 pop 1           // write 17..=19 to addresses 43..=45
            push 46 read_mem 5 pop 1 pop 5      // read from addresses 42..=46
            push 42 read_mem 1 pop 2            // read from address 42
            push 100 read_mem 1 pop 2           // read from address 100
            halt
        );
        let master_main_table = TestableProgram::new(program)
            .generate_proof_artifacts()
            .master_main_table;

        println!();
        println!("Processor Table:\n");
        println!("| clk | ci  | nia | st0 | st1 | st2 | st3 | st4 | st5 |");
        println!("|----:|:----|:----|----:|----:|----:|----:|----:|----:|");
        for row in master_main_table
            .table(TableId::Processor)
            .rows()
            .into_iter()
            .take(40)
        {
            let clk = row[ProcessorMainColumn::CLK.main_index()].to_string();
            let st0 = row[ProcessorMainColumn::ST0.main_index()].to_string();
            let st1 = row[ProcessorMainColumn::ST1.main_index()].to_string();
            let st2 = row[ProcessorMainColumn::ST2.main_index()].to_string();
            let st3 = row[ProcessorMainColumn::ST3.main_index()].to_string();
            let st4 = row[ProcessorMainColumn::ST4.main_index()].to_string();
            let st5 = row[ProcessorMainColumn::ST5.main_index()].to_string();

            let (ci, nia) = ci_and_nia_from_master_table_row(row);

            let interesting_cols = [clk, ci, nia, st0, st1, st2, st3, st4, st5];
            let interesting_cols = interesting_cols
                .iter()
                .map(|ff| format!("{ff:>10}"))
                .join(" | ");
            println!("| {interesting_cols} |");
        }
        println!();
        println!("RAM Table:\n");
        println!("| clk | type | pointer | value | iord |");
        println!("|----:|:-----|--------:|------:|-----:|");
        for row in master_main_table
            .table(TableId::Ram)
            .rows()
            .into_iter()
            .take(25)
        {
            let clk = row[RamMainColumn::CLK.main_index()].to_string();
            let ramp = row[RamMainColumn::RamPointer.main_index()].to_string();
            let ramv = row[RamMainColumn::RamValue.main_index()].to_string();
            let iord = row[RamMainColumn::InverseOfRampDifference.main_index()].to_string();

            let instruction_type = match row[RamMainColumn::InstructionType.main_index()] {
                ram::INSTRUCTION_TYPE_READ => "read",
                ram::INSTRUCTION_TYPE_WRITE => "write",
                ram::PADDING_INDICATOR => "pad",
                _ => "-",
            }
            .to_string();

            let interesting_cols = [clk, instruction_type, ramp, ramv, iord];
            let interesting_cols = interesting_cols
                .iter()
                .map(|ff| format!("{ff:>10}"))
                .join(" | ");
            println!("| {interesting_cols} |");
        }
    }

    #[macro_rules_attr::apply(test)]
    fn print_op_stack_table_example_for_specification() {
        let num_interesting_rows = 30;
        let fake_op_stack_size = 4;

        let program = triton_program! {
            push 42 push 43 push 44 push 45 push 46 push 47 push 48
            nop pop 1 pop 2 pop 1
            push 77 swap 3 push 78 swap 3 push 79
            pop 1 pop 2 pop 3
            halt
        };
        let master_main_table = TestableProgram::new(program)
            .generate_proof_artifacts()
            .master_main_table;

        println!();
        println!("Processor Table:");
        println!("| clk | ci  | nia | st0 | st1 | st2 | st3 | underflow | pointer |");
        println!("|----:|:----|----:|----:|----:|----:|----:|:----------|--------:|");
        for row in master_main_table
            .table(TableId::Processor)
            .rows()
            .into_iter()
            .take(num_interesting_rows)
        {
            let clk = row[ProcessorMainColumn::CLK.main_index()].to_string();
            let st0 = row[ProcessorMainColumn::ST0.main_index()].to_string();
            let st1 = row[ProcessorMainColumn::ST1.main_index()].to_string();
            let st2 = row[ProcessorMainColumn::ST2.main_index()].to_string();
            let st3 = row[ProcessorMainColumn::ST3.main_index()].to_string();
            let st4 = row[ProcessorMainColumn::ST4.main_index()].to_string();
            let st5 = row[ProcessorMainColumn::ST5.main_index()].to_string();
            let st6 = row[ProcessorMainColumn::ST6.main_index()].to_string();
            let st7 = row[ProcessorMainColumn::ST7.main_index()].to_string();
            let st8 = row[ProcessorMainColumn::ST8.main_index()].to_string();
            let st9 = row[ProcessorMainColumn::ST9.main_index()].to_string();

            let osp = row[ProcessorMainColumn::OpStackPointer.main_index()];
            let osp =
                (osp.value() + fake_op_stack_size).saturating_sub(OpStackElement::COUNT as u64);

            let underflow_size = osp.saturating_sub(fake_op_stack_size);
            let underflow_candidates = [st4, st5, st6, st7, st8, st9];
            let underflow = underflow_candidates
                .into_iter()
                .take(underflow_size as usize);
            let underflow = underflow.map(|ff| format!("{ff:>2}"));
            let underflow = format!("[{}]", underflow.collect_vec().join(", "));

            let osp = osp.to_string();
            let (ci, nia) = ci_and_nia_from_master_table_row(row);

            let interesting_cols = [clk, ci, nia, st0, st1, st2, st3, underflow, osp];
            let interesting_cols = interesting_cols.map(|ff| format!("{ff:>10}")).join(" | ");
            println!("| {interesting_cols} |");
        }

        println!();
        println!("Op Stack Table:");
        println!("| clk | ib1 | pointer | value |");
        println!("|----:|----:|--------:|------:|");
        for row in master_main_table
            .table(TableId::OpStack)
            .rows()
            .into_iter()
            .take(num_interesting_rows)
        {
            let clk = row[OpStackMainColumn::CLK.main_index()].to_string();
            let ib1 = row[OpStackMainColumn::IB1ShrinkStack.main_index()].to_string();

            let osp = row[OpStackMainColumn::StackPointer.main_index()];
            let osp =
                (osp.value() + fake_op_stack_size).saturating_sub(OpStackElement::COUNT as u64);
            let osp = osp.to_string();

            let value = row[OpStackMainColumn::FirstUnderflowElement.main_index()].to_string();

            let interesting_cols = [clk, ib1, osp, value];
            let interesting_cols = interesting_cols.map(|ff| format!("{ff:>10}")).join(" | ");
            println!("| {interesting_cols} |");
        }
    }

    fn ci_and_nia_from_master_table_row(row: ArrayView1<BFieldElement>) -> (String, String) {
        let curr_instruction = row[ProcessorMainColumn::CI.main_index()].value();
        let next_instruction_or_arg = row[ProcessorMainColumn::NIA.main_index()].value();

        let curr_instruction = Instruction::try_from(curr_instruction).unwrap();
        let nia = curr_instruction
            .arg()
            .map(|_| next_instruction_or_arg.to_string())
            .unwrap_or_default();
        (curr_instruction.name().to_string(), nia)
    }

    /// To be used with `-- --nocapture`. Has mainly informative purpose.
    #[macro_rules_attr::apply(test)]
    fn print_all_constraint_degrees() {
        let padded_height = 2;
        let num_trace_randomizers = 2;
        let interpolant_degree = Stark::interpolant_degree(padded_height, num_trace_randomizers);
        for deg in auxiliary_table::all_degrees_with_origin(interpolant_degree, padded_height) {
            println!("{deg}");
        }
    }

    #[macro_rules_attr::apply(test)]
    fn check_io_terminals() {
        let read_nop_program = triton_program!(
            read_io 3 nop nop write_io 2 push 17 write_io 1 halt
        );
        let artifacts = TestableProgram::new(read_nop_program)
            .with_input(bfe_vec![3, 5, 7])
            .generate_proof_artifacts();

        let processor_table = artifacts.master_aux_table.table(TableId::Processor);
        let processor_table_last_row = processor_table.slice(s![-1, ..]);
        let ptie = processor_table_last_row[InputTableEvalArg.aux_index()];
        let ine = EvalArg::compute_terminal(
            &artifacts.claim.input,
            EvalArg::default_initial(),
            artifacts.challenges[StandardInputIndeterminate],
        );
        check!(ptie == ine);

        let ptoe = processor_table_last_row[OutputTableEvalArg.aux_index()];
        let oute = EvalArg::compute_terminal(
            &artifacts.claim.output,
            EvalArg::default_initial(),
            artifacts.challenges[StandardOutputIndeterminate],
        );
        check!(ptoe == oute);
    }

    #[macro_rules_attr::apply(test)]
    fn constraint_polynomials_use_right_number_of_variables() {
        let challenges = Challenges::default();
        let main_row = Array1::<BFieldElement>::zeros(MasterMainTable::NUM_COLUMNS);
        let aux_row = Array1::zeros(MasterAuxTable::NUM_COLUMNS);

        let br = main_row.view();
        let er = aux_row.view();

        MasterAuxTable::evaluate_initial_constraints(br, er, &challenges);
        MasterAuxTable::evaluate_consistency_constraints(br, er, &challenges);
        MasterAuxTable::evaluate_transition_constraints(br, er, br, er, &challenges);
        MasterAuxTable::evaluate_terminal_constraints(br, er, &challenges);
    }

    #[macro_rules_attr::apply(test)]
    fn print_number_of_all_constraints_per_table() {
        let table_names = [
            "program table",
            "processor table",
            "op stack table",
            "ram table",
            "jump stack table",
            "hash table",
            "cascade table",
            "lookup table",
            "u32 table",
            "cross-table arg",
        ];
        let circuit_builder = ConstraintCircuitBuilder::new();
        let all_init = [
            ProgramTable::initial_constraints(&circuit_builder),
            ProcessorTable::initial_constraints(&circuit_builder),
            OpStackTable::initial_constraints(&circuit_builder),
            RamTable::initial_constraints(&circuit_builder),
            JumpStackTable::initial_constraints(&circuit_builder),
            HashTable::initial_constraints(&circuit_builder),
            CascadeTable::initial_constraints(&circuit_builder),
            LookupTable::initial_constraints(&circuit_builder),
            U32Table::initial_constraints(&circuit_builder),
            GrandCrossTableArg::initial_constraints(&circuit_builder),
        ]
        .map(|vec| vec.len());
        let circuit_builder = ConstraintCircuitBuilder::new();
        let all_cons = [
            ProgramTable::consistency_constraints(&circuit_builder),
            ProcessorTable::consistency_constraints(&circuit_builder),
            OpStackTable::consistency_constraints(&circuit_builder),
            RamTable::consistency_constraints(&circuit_builder),
            JumpStackTable::consistency_constraints(&circuit_builder),
            HashTable::consistency_constraints(&circuit_builder),
            CascadeTable::consistency_constraints(&circuit_builder),
            LookupTable::consistency_constraints(&circuit_builder),
            U32Table::consistency_constraints(&circuit_builder),
            GrandCrossTableArg::consistency_constraints(&circuit_builder),
        ]
        .map(|vec| vec.len());
        let circuit_builder = ConstraintCircuitBuilder::new();
        let all_trans = [
            ProgramTable::transition_constraints(&circuit_builder),
            ProcessorTable::transition_constraints(&circuit_builder),
            OpStackTable::transition_constraints(&circuit_builder),
            RamTable::transition_constraints(&circuit_builder),
            JumpStackTable::transition_constraints(&circuit_builder),
            HashTable::transition_constraints(&circuit_builder),
            CascadeTable::transition_constraints(&circuit_builder),
            LookupTable::transition_constraints(&circuit_builder),
            U32Table::transition_constraints(&circuit_builder),
            GrandCrossTableArg::transition_constraints(&circuit_builder),
        ]
        .map(|vec| vec.len());
        let circuit_builder = ConstraintCircuitBuilder::new();
        let all_term = [
            ProgramTable::terminal_constraints(&circuit_builder),
            ProcessorTable::terminal_constraints(&circuit_builder),
            OpStackTable::terminal_constraints(&circuit_builder),
            RamTable::terminal_constraints(&circuit_builder),
            JumpStackTable::terminal_constraints(&circuit_builder),
            HashTable::terminal_constraints(&circuit_builder),
            CascadeTable::terminal_constraints(&circuit_builder),
            LookupTable::terminal_constraints(&circuit_builder),
            U32Table::terminal_constraints(&circuit_builder),
            GrandCrossTableArg::terminal_constraints(&circuit_builder),
        ]
        .map(|vec| vec.len());

        let num_total_init: usize = all_init.iter().sum();
        let num_total_cons: usize = all_cons.iter().sum();
        let num_total_trans: usize = all_trans.iter().sum();
        let num_total_term: usize = all_term.iter().sum();
        let num_total = num_total_init + num_total_cons + num_total_trans + num_total_term;

        println!();
        println!("| Table                |  Init |  Cons | Trans |  Term |   Sum |");
        println!("|:---------------------|------:|------:|------:|------:|------:|");
        for (name, num_init, num_cons, num_trans, num_term) in
            izip!(table_names, all_init, all_cons, all_trans, all_term)
        {
            let num_total = num_init + num_cons + num_trans + num_term;
            println!(
                "| {name:<20} | {num_init:>5} | {num_cons:>5} \
                 | {num_trans:>5} | {num_term:>5} | {num_total:>5} |",
            );
        }
        println!(
            "| {:<20} | {num_total_init:>5} | {num_total_cons:>5} \
             | {num_total_trans:>5} | {num_total_term:>5} | {num_total:>5} |",
            "Sum",
        );
    }

    #[macro_rules_attr::apply(test)]
    fn number_of_quotient_degree_bounds_match_number_of_constraints() {
        let main_row = Array1::<BFieldElement>::zeros(MasterMainTable::NUM_COLUMNS);
        let aux_row = Array1::zeros(MasterAuxTable::NUM_COLUMNS);
        let ch = Challenges::default();
        let padded_height = 2;
        let num_trace_randomizers = 2;
        let interpolant_degree = Stark::interpolant_degree(padded_height, num_trace_randomizers);

        // Shorten some names for better formatting. This is just a test.
        let ph = padded_height;
        let id = interpolant_degree;
        let mr = main_row.view();
        let ar = aux_row.view();

        let num_init_quots = MasterAuxTable::NUM_INITIAL_CONSTRAINTS;
        let num_cons_quots = MasterAuxTable::NUM_CONSISTENCY_CONSTRAINTS;
        let num_tran_quots = MasterAuxTable::NUM_TRANSITION_CONSTRAINTS;
        let num_term_quots = MasterAuxTable::NUM_TERMINAL_CONSTRAINTS;

        let eval_init_consts = MasterAuxTable::evaluate_initial_constraints(mr, ar, &ch);
        let eval_cons_consts = MasterAuxTable::evaluate_consistency_constraints(mr, ar, &ch);
        let eval_tran_consts = MasterAuxTable::evaluate_transition_constraints(mr, ar, mr, ar, &ch);
        let eval_term_consts = MasterAuxTable::evaluate_terminal_constraints(mr, ar, &ch);

        assert!(num_init_quots == eval_init_consts.len());
        assert!(num_cons_quots == eval_cons_consts.len());
        assert!(num_tran_quots == eval_tran_consts.len());
        assert!(num_term_quots == eval_term_consts.len());

        assert!(num_init_quots == MasterAuxTable::initial_quotient_degree_bounds(id).len());
        assert!(num_cons_quots == MasterAuxTable::consistency_quotient_degree_bounds(id, ph).len());
        assert!(num_tran_quots == MasterAuxTable::transition_quotient_degree_bounds(id, ph).len());
        assert!(num_term_quots == MasterAuxTable::terminal_quotient_degree_bounds(id).len());
    }

    type ConstraintResult = Result<(), ConstraintErrorCollection>;

    #[derive(Debug, Clone, Eq, PartialEq)]
    struct ConstraintErrorCollection {
        table: &'static str,
        errors: Vec<ConstraintError>,
    }

    impl ConstraintErrorCollection {
        fn new(table: &'static str) -> Self {
            let errors = Vec::new();
            Self { table, errors }
        }

        fn record(&mut self, err: ConstraintError) {
            self.errors.push(err);
        }

        fn into_result(self) -> Result<(), Self> {
            self.errors.is_empty().then_some(()).ok_or(self)
        }
    }

    impl core::fmt::Display for ConstraintErrorCollection {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            for err in &self.errors {
                writeln!(f, "{table}: {err}", table = self.table)?;
            }

            Ok(())
        }
    }

    impl core::error::Error for ConstraintErrorCollection {}

    #[derive(Debug, Copy, Clone, Eq, PartialEq, Error)]
    enum ConstraintError {
        #[error("initial constraint {idx} failed")]
        Initial { idx: usize },

        #[error("consistency constraint {idx} failed on row {row_idx}")]
        Consistency { idx: usize, row_idx: usize },

        #[error("transition constraint {idx} failed on row {row_idx}")]
        Transition { idx: usize, row_idx: usize },

        #[error("terminal constraint {idx} failed.")]
        Terminal { idx: usize },
    }

    macro_rules! check_constraints_fn {
        (fn $fn_name:ident for $table:ident) => {
            fn $fn_name(
                master_main_trace_table: ArrayView2<BFieldElement>,
                master_aux_trace_table: ArrayView2<XFieldElement>,
                challenges: &Challenges,
            ) -> ConstraintResult {
                assert!(master_main_trace_table.nrows() == master_aux_trace_table.nrows());
                let challenges = &challenges.challenges;

                let mut errors = ConstraintErrorCollection::new(stringify!($table));
                let builder = ConstraintCircuitBuilder::new();
                for (idx, constraint) in $table::initial_constraints(&builder)
                    .into_iter()
                    .map(|constraint_monad| constraint_monad.consume())
                    .enumerate()
                {
                    let evaluated_constraint = constraint.evaluate(
                        master_main_trace_table.slice(s![..1, ..]),
                        master_aux_trace_table.slice(s![..1, ..]),
                        challenges,
                    );
                    if evaluated_constraint != xfe!(0) {
                        errors.record(ConstraintError::Initial { idx });
                    }
                }

                let builder = ConstraintCircuitBuilder::new();
                for (idx, constraint) in $table::consistency_constraints(&builder)
                    .into_iter()
                    .map(|constraint_monad| constraint_monad.consume())
                    .enumerate()
                {
                    for row_idx in 0..master_main_trace_table.nrows() {
                        let evaluated_constraint = constraint.evaluate(
                            master_main_trace_table.slice(s![row_idx..=row_idx, ..]),
                            master_aux_trace_table.slice(s![row_idx..=row_idx, ..]),
                            challenges,
                        );
                        if evaluated_constraint != xfe!(0) {
                            errors.record(ConstraintError::Consistency { idx, row_idx });
                        }
                    }
                }

                let builder = ConstraintCircuitBuilder::new();
                for (idx, constraint) in $table::transition_constraints(&builder)
                    .into_iter()
                    .map(|constraint_monad| constraint_monad.consume())
                    .enumerate()
                {
                    for row_idx in 0..master_main_trace_table.nrows() - 1 {
                        let evaluated_constraint = constraint.evaluate(
                            master_main_trace_table.slice(s![row_idx..=row_idx + 1, ..]),
                            master_aux_trace_table.slice(s![row_idx..=row_idx + 1, ..]),
                            challenges,
                        );
                        if evaluated_constraint != xfe!(0) {
                            errors.record(ConstraintError::Transition { idx, row_idx });
                        }
                    }
                }

                let builder = ConstraintCircuitBuilder::new();
                for (idx, constraint) in $table::terminal_constraints(&builder)
                    .into_iter()
                    .map(|constraint_monad| constraint_monad.consume())
                    .enumerate()
                {
                    let evaluated_constraint = constraint.evaluate(
                        master_main_trace_table.slice(s![-1.., ..]),
                        master_aux_trace_table.slice(s![-1.., ..]),
                        challenges,
                    );
                    if evaluated_constraint != xfe!(0) {
                        errors.record(ConstraintError::Terminal { idx });
                    }
                }

                errors.into_result()
            }
        };
    }

    check_constraints_fn!(fn check_program_table_constraints for ProgramTable);
    check_constraints_fn!(fn check_processor_table_constraints for ProcessorTable);
    check_constraints_fn!(fn check_op_stack_table_constraints for OpStackTable);
    check_constraints_fn!(fn check_ram_table_constraints for RamTable);
    check_constraints_fn!(fn check_jump_stack_table_constraints for JumpStackTable);
    check_constraints_fn!(fn check_hash_table_constraints for HashTable);
    check_constraints_fn!(fn check_cascade_table_constraints for CascadeTable);
    check_constraints_fn!(fn check_lookup_table_constraints for LookupTable);
    check_constraints_fn!(fn check_u32_table_constraints for U32Table);
    check_constraints_fn!(fn check_cross_table_constraints for GrandCrossTableArg);

    fn triton_constraints_evaluate_to_zero(program: TestableProgram) -> ConstraintResult {
        let artifacts = program.generate_proof_artifacts();
        let mmt = artifacts.master_main_table.trace_table();
        let mat = artifacts.master_aux_table.trace_table();
        assert!(mmt.nrows() == mat.nrows());

        let challenges = artifacts.challenges;
        check_program_table_constraints(mmt, mat, &challenges)?;
        check_processor_table_constraints(mmt, mat, &challenges)?;
        check_op_stack_table_constraints(mmt, mat, &challenges)?;
        check_ram_table_constraints(mmt, mat, &challenges)?;
        check_jump_stack_table_constraints(mmt, mat, &challenges)?;
        check_hash_table_constraints(mmt, mat, &challenges)?;
        check_cascade_table_constraints(mmt, mat, &challenges)?;
        check_lookup_table_constraints(mmt, mat, &challenges)?;
        check_u32_table_constraints(mmt, mat, &challenges)?;
        check_cross_table_constraints(mmt, mat, &challenges)?;

        Ok(())
    }

    #[macro_rules_attr::apply(test)]
    fn nonzero_initial_sponge_capacity_violates_initial_constraints() {
        use air::table_column::HashMainColumn;

        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        let master_main = artifacts.master_main_table.trace_table();
        let master_aux = artifacts.master_aux_table.trace_table();
        let challenges = &artifacts.challenges;

        let honest = MasterAuxTable::evaluate_initial_constraints(
            master_main.row(0),
            master_aux.row(0),
            challenges,
        );
        assert!(honest.iter().all(|&v| v == xfe!(0)));

        let capacity_columns = [
            HashMainColumn::State10,
            HashMainColumn::State11,
            HashMainColumn::State12,
            HashMainColumn::State13,
            HashMainColumn::State14,
            HashMainColumn::State15,
        ];
        for capacity_column in capacity_columns {
            let mut forged_row = master_main.row(0).to_owned();
            forged_row[capacity_column.master_main_index()] = bfe!(1);
            let forged = MasterAuxTable::evaluate_initial_constraints(
                forged_row.view(),
                master_aux.row(0),
                challenges,
            );
            assert!(
                forged.iter().any(|&v| v != xfe!(0)),
                "a non-zero {capacity_column:?} must violate an initial constraint",
            );
        }
    }

    /// The initial constraint on the Processor Table's hash input argument
    /// absorbed the first row's input only for instruction `hash`, so programs
    /// that begin with `merkle_step` or `merkle_step_mem` could not be proven.
    /// Reported by tcp-raw.
    #[macro_rules_attr::apply(test)]
    fn program_beginning_with_merkle_step_can_be_proven() -> ConstraintResult {
        let sibling = Digest::new(bfe_array![1, 2, 3, 4, 5]);
        let non_determinism = NonDeterminism::default().with_digests(vec![sibling]);
        let program = TestableProgram::new(triton_program!(merkle_step halt))
            .with_non_determinism(non_determinism);
        triton_constraints_evaluate_to_zero(program.clone())?;
        program.prove_and_verify();
        Ok(())
    }

    /// Hashing one input twice gives one permutation in the Hash Table, with
    /// multiplicity 2.
    #[macro_rules_attr::apply(test)]
    fn repeated_hash_appears_once_in_the_hash_table() -> ConstraintResult {
        use air::table_column::HashMainColumn;

        let program = triton_program!(
            push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0
            hash pop 5
            push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0
            hash pop 5
            push 1 push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0 push 0
            hash pop 5
            halt
        );
        let (aet, _) = VM::trace_execution(
            program.clone(),
            PublicInput::default(),
            NonDeterminism::default(),
        )
        .unwrap();
        assert_eq!(2 * (tip5::NUM_ROUNDS + 1), aet.hash_trace.nrows());
        let multiplicities = aet
            .hash_trace
            .column(HashMainColumn::HashLookupMultiplicity.main_index())
            .iter()
            .filter(|&&m| m != bfe!(0))
            .copied()
            .collect_vec();
        assert_eq!(bfe_vec![2, 1], multiplicities);

        let program = TestableProgram::new(program);
        triton_constraints_evaluate_to_zero(program.clone())?;
        program.prove_and_verify();
        Ok(())
    }

    /// See [`program_beginning_with_merkle_step_can_be_proven`].
    #[macro_rules_attr::apply(test)]
    fn program_beginning_with_merkle_step_mem_can_be_proven() -> ConstraintResult {
        let program = TestableProgram::new(triton_program!(merkle_step_mem halt));
        triton_constraints_evaluate_to_zero(program.clone())?;
        program.prove_and_verify();
        Ok(())
    }

    /// Hash-input padding and table padding must not begin on the same row of
    /// the Program Table. If they could, the words of the hash-input padding
    /// could be program words: a program `P ‖ 1 ‖ 0…0` would hash like `P`,
    /// and the Processor Table could execute its padding words.
    /// Reported by tcp-raw.
    #[macro_rules_attr::apply(test)]
    fn table_padding_cannot_begin_together_with_hash_input_padding() {
        use air::table_column::ProgramMainColumn;

        // 10 words: the hash-input padding occupies rows 10 through 19.
        let program = triton_program!(push 7 write_io 1 push 3 pop 1 nop halt);
        assert!(10 == program.len_bwords());

        let artifacts = TestableProgram::new(program).generate_proof_artifacts();
        let challenges = artifacts.challenges;
        let mut master_main_table = artifacts.master_main_table;

        let mmt = master_main_table.trace_table();
        let mat = artifacts.master_aux_table.trace_table();
        assert!(let Ok(()) = check_program_table_constraints(mmt, mat, &challenges));

        let is_table_padding = ProgramMainColumn::IsTablePadding.main_index();
        let mut program_table = master_main_table.table_mut(TableId::Program);
        for row in 10..20 {
            program_table[[row, is_table_padding]] = bfe!(1);
        }
        let master_aux_table = master_main_table.extend(&challenges);
        let mmt = master_main_table.trace_table();
        let mat = master_aux_table.trace_table();
        assert!(let Err(_) = check_program_table_constraints(mmt, mat, &challenges));
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_fibonacci() -> ConstraintResult {
        let program = TestableProgram::new(crate::example_programs::FIBONACCI_SEQUENCE.clone())
            .with_input(bfe_array![300]);
        triton_constraints_evaluate_to_zero(program)
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_big_mmr_snippet() -> ConstraintResult {
        let program = TestableProgram::new(
            crate::example_programs::CALCULATE_NEW_MMR_PEAKS_FROM_APPEND_WITH_SAFE_LISTS.clone(),
        );
        triton_constraints_evaluate_to_zero(program)
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_halt() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_halt())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_hash_nop_nop_lt() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_hash_nop_nop_lt())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_push_pop_dup_swap_nop() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_push_pop_dup_swap_nop())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_divine() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_divine())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_skiz() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_skiz())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_call_recurse_return() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_call_recurse_return())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_recurse_or_return() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_recurse_or_return())
    }

    #[macro_rules_attr::apply(proptest(cases = 20))]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_recurse_or_return(
        program: ProgramForRecurseOrReturn,
    ) {
        triton_constraints_evaluate_to_zero(program.assemble())?;
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_write_mem_read_mem() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_write_mem_read_mem())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_hash() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_hash())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_merkle_step_right_sibling() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_merkle_step_right_sibling())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_merkle_step_left_sibling() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_merkle_step_left_sibling())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_merkle_step_mem_right_sibling()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_merkle_step_mem_right_sibling())
    }

    // todo: https://github.com/rust-lang/rustfmt/issues/6521
    #[rustfmt::skip]
    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_merkle_step_mem_left_sibling()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_merkle_step_mem_left_sibling())
    }

    #[macro_rules_attr::apply(proptest(cases = 20))]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_merkle_tree_update(
        program: ProgramForMerkleTreeUpdate,
    ) {
        triton_constraints_evaluate_to_zero(program.assemble())?;
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_assert_vector() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_assert_vector())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_sponge_instructions() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_sponge_instructions())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_sponge_instructions_2() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_sponge_instructions_2())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_many_sponge_instructions() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_many_sponge_instructions())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_add_mul_invert() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_add_mul_invert())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_eq() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_eq())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_lsb() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_lsb())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_split() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_split())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_0_lt_0() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_0_lt_0())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_lt() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_lt())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_and() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_and())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_xor() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_xor())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_log2floor() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_log2floor())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_pow() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_pow())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_div_mod() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_div_mod())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_starting_with_pop_count() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_starting_with_pop_count())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_pop_count() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_pop_count())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_xx_add() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_xx_add())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_xx_mul() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_xx_mul())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_x_invert() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_x_invert())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_xb_mul() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_xb_mul())
    }

    #[macro_rules_attr::apply(proptest(cases = 5))]
    fn constraints_evaluate_to_zero_on_program_writing_obligations(
        #[strategy(arb())] obligation: crate::obligation::Obligation,
    ) {
        let stream = crate::obligation::Obligation::stream(&[obligation]);
        let mut code = "read_io 1 write_pcs 1 read_io 2 swap 1 write_pcs 2 ".to_string();
        code += &"read_io 1 write_pcs 1 ".repeat(stream.len() - 3);
        let program = isa::program::Program::from_code(&(code + "halt")).unwrap();
        let program = TestableProgram::new(program).with_input(stream);
        prop_assert!(triton_constraints_evaluate_to_zero(program).is_ok());
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_for_read_io_write_io() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(test_program_for_read_io_write_io())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_assert_vector()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_assert_vector())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_single_sponge_absorb_mem_instructions() -> ConstraintResult {
        let program = triton_program!(sponge_init sponge_absorb_mem halt);
        let program = TestableProgram::new(program);
        triton_constraints_evaluate_to_zero(program)
    }

    #[macro_rules_attr::apply(proptest(cases = 3))]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_sponge_instructions(
        program: ProgramForSpongeAndHashInstructions,
    ) {
        triton_constraints_evaluate_to_zero(program.assemble())?;
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_split() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_split())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_eq() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_eq())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_lsb() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_lsb())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_lt() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_lt())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_and() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_and())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_xor() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_xor())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_log2floor()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_log2floor())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_pow() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_pow())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_div_mod() -> ConstraintResult
    {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_div_mod())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_pop_count()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_pop_count())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_is_u32() -> ConstraintResult
    {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_is_u32())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_random_ram_access()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_random_ram_access())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_xx_dot_step()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_xx_dot_step())
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_property_based_test_program_for_xb_dot_step()
    -> ConstraintResult {
        triton_constraints_evaluate_to_zero(property_based_test_program_for_xb_dot_step())
    }

    #[macro_rules_attr::apply(test)]
    fn can_read_twice_from_same_ram_address_within_one_cycle() -> ConstraintResult {
        for i in 0..x_field_element::EXTENSION_DEGREE {
            // This program reads from the same address twice, even if the stack
            // is not well-initialized.
            let program = triton_program! {
                dup 0
                addi {i}
                xx_dot_step
                halt
            };
            let program = TestableProgram::new(program);
            debug_assert!(program.clone().run().is_ok());
            triton_constraints_evaluate_to_zero(program)?;
        }

        Ok(())
    }

    #[macro_rules_attr::apply(test)]
    fn claim_in_ram_corresponds_to_currently_running_program() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(
            test_program_claim_in_ram_corresponds_to_currently_running_program(),
        )
    }

    #[macro_rules_attr::apply(test)]
    fn derived_constraints_evaluate_to_zero_on_halt() {
        derived_constraints_evaluate_to_zero(test_program_for_halt());
    }

    fn derived_constraints_evaluate_to_zero(program: TestableProgram) {
        let artifacts = program.generate_proof_artifacts();
        let master_main_trace_table = artifacts.master_main_table.trace_table();
        let master_aux_trace_table = artifacts.master_aux_table.trace_table();
        let challenges = artifacts.challenges;

        let evaluated_initial_constraints = MasterAuxTable::evaluate_initial_constraints(
            master_main_trace_table.row(0),
            master_aux_trace_table.row(0),
            &challenges,
        );
        for (constraint_idx, evaluated_constraint) in
            evaluated_initial_constraints.into_iter().enumerate()
        {
            assert!(
                xfe!(0) == evaluated_constraint,
                "Initial constraint {constraint_idx} failed.",
            );
        }

        for row_idx in 0..master_main_trace_table.nrows() {
            let evaluated_consistency_constraints =
                MasterAuxTable::evaluate_consistency_constraints(
                    master_main_trace_table.row(row_idx),
                    master_aux_trace_table.row(row_idx),
                    &challenges,
                );
            for (constraint_idx, evaluated_constraint) in
                evaluated_consistency_constraints.into_iter().enumerate()
            {
                assert!(
                    xfe!(0) == evaluated_constraint,
                    "Consistency constraint {constraint_idx} failed in row {row_idx}.",
                );
            }
        }

        for curr_row_idx in 0..master_main_trace_table.nrows() - 1 {
            let next_row_idx = curr_row_idx + 1;
            let evaluated_transition_constraints = MasterAuxTable::evaluate_transition_constraints(
                master_main_trace_table.row(curr_row_idx),
                master_aux_trace_table.row(curr_row_idx),
                master_main_trace_table.row(next_row_idx),
                master_aux_trace_table.row(next_row_idx),
                &challenges,
            );
            for (constraint_idx, evaluated_constraint) in
                evaluated_transition_constraints.into_iter().enumerate()
            {
                assert!(
                    xfe!(0) == evaluated_constraint,
                    "Transition constraint {constraint_idx} failed in row {curr_row_idx}.",
                );
            }
        }

        let evaluated_terminal_constraints = MasterAuxTable::evaluate_terminal_constraints(
            master_main_trace_table.row(master_main_trace_table.nrows() - 1),
            master_aux_trace_table.row(master_aux_trace_table.nrows() - 1),
            &challenges,
        );
        for (constraint_idx, evaluated_constraint) in
            evaluated_terminal_constraints.into_iter().enumerate()
        {
            assert!(
                xfe!(0) == evaluated_constraint,
                "Terminal constraint {constraint_idx} failed.",
            );
        }
    }

    #[macro_rules_attr::apply(test)]
    fn prove_and_verify_simple_program() {
        test_program_hash_nop_nop_lt().prove_and_verify();
    }

    #[test_strategy::proptest(cases = 10)]
    fn prove_and_verify_halt_with_different_stark_parameters(#[strategy(arb())] stark: Stark) {
        test_program_for_halt().use_stark(stark).prove_and_verify();
    }

    #[macro_rules_attr::apply(proptest(cases = 10))]
    fn prove_and_verify_program_with_every_instruction_with_different_stark_parameters(
        #[strategy(arb())] stark: Stark,
    ) {
        program_executing_every_instruction()
            .use_stark(stark)
            .prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn prove_and_verify_fibonacci_100() {
        TestableProgram::new(crate::example_programs::FIBONACCI_SEQUENCE.clone())
            .with_input(PublicInput::from(bfe_array![100]))
            .prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn prove_verify_program_using_pick_and_place() {
        let input = bfe_vec![6, 3, 7, 5, 1, 2, 4, 4, 7, 3, 6, 1, 5, 2];
        let program = triton_program! {       // i: 13 12 11 10  9  8  7  6  5  4  3  2  1  0
            read_io 5 read_io 5 read_io 4     //  _  6  3  7  5 ›1‹ 2  4  4  7  3  6 ›1‹ 5  2
            pick 2 pick 9 place 13 place 13   //  _  1  1  6  3  7  5 ›2‹ 4  4  7  3  6  5 ›2‹
            pick 0 pick 7 place 13 place 13   //  _  2  2  1  1  6 ›3‹ 7  5  4  4  7 ›3‹ 6  5
            pick 2 pick 8 place 13 place 13   //  _  3  3  2  2  1  1  6  7  5 ›4‹›4‹ 7  6  5
            pick 3 pick 4 place 13 place 13   //  _  4  4  3  3  2  2  1  1  6  7 ›5‹ 7  6 ›5‹
            pick 0 pick 3 place 13 place 13   //  _  5  5  4  4  3  3  2  2  1  1 ›6‹ 7  7 ›6‹
            pick 0 pick 3 place 13 place 13   //  _  6  6  5  5  4  4  3  3  2  2  1  1 ›7‹›7‹
            pick 1 pick 1 place 13 place 13   //  _  7  7  6  6  5  5  4  4  3  3  2  2  1  1
            write_io 5 write_io 5 write_io 4  //  _
            halt
        };

        let program = TestableProgram::new(program).with_input(input);
        let output = program.clone().run().unwrap();
        let expected_output = bfe_vec![1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7];
        assert!(expected_output == output);

        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn prove_verify_x_absorb_horner3() {
        // Below the 10 words: an accumulator 0 and α = (2, 3, 4). Two steps
        // absorb the first 20 words of secret input; the second divines the
        // last 10, which are left over.
        let program = triton_program! {
            sponge_init
            push 4 push 3 push 2 push 0 push 0 push 0
            divine 5 divine 5
            x_absorb_horner3 x_absorb_horner3
            pop 5 pop 5 write_io 3 pop 3
            sponge_squeeze write_io 5 pop 5
            halt
        };
        let secret = (0..30_u64).map(|i| bfe!(i * i + 7)).collect_vec();
        let alpha = xfe!([2, 3, 4]);

        // `divine 5 divine 5` pushes the first 10 words one by one, so the
        // last lies in `st0`. `x_absorb_horner3` puts the first in `st0`.
        let first_chunk: [BFieldElement; 10] = secret[0..10]
            .iter()
            .rev()
            .copied()
            .collect_vec()
            .try_into()
            .unwrap();
        let second_chunk: [BFieldElement; 10] = secret[10..20].try_into().unwrap();
        let accumulator = [first_chunk, second_chunk]
            .iter()
            .fold(XFieldElement::ZERO, |acc, words| {
                crate::vm::VMState::x_absorb_horner3_accumulator(acc, alpha, words)
            });
        let mut sponge = Tip5::init();
        sponge.absorb(first_chunk);
        sponge.absorb(second_chunk);
        let squeezed = sponge.squeeze();
        let expected = [accumulator.coefficients.to_vec(), squeezed[..5].to_vec()].concat();

        let program =
            TestableProgram::new(program).with_non_determinism(NonDeterminism::new(secret));
        let output = program.clone().run().unwrap();
        assert_eq!(expected, output);

        triton_constraints_evaluate_to_zero(program.clone()).unwrap();
        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn prove_verify_b_absorb_horner10() {
        // As for `x_absorb_horner3`, with base field coefficients.
        let program = triton_program! {
            sponge_init
            push 4 push 3 push 2 push 0 push 0 push 0
            divine 5 divine 5
            b_absorb_horner10 b_absorb_horner10
            pop 5 pop 5 write_io 3 pop 3
            sponge_squeeze write_io 5 pop 5
            halt
        };
        let secret = (0..30_u64).map(|i| bfe!(i * i + 7)).collect_vec();
        let alpha = xfe!([2, 3, 4]);
        let first_chunk = secret[0..10].iter().rev().copied().collect_vec();
        let second_chunk = secret[10..20].to_vec();
        let words = [first_chunk.clone(), second_chunk.clone()].concat();
        let accumulator = words
            .iter()
            .fold(XFieldElement::ZERO, |acc, &w| acc * alpha + w);
        let mut sponge = Tip5::init();
        sponge.absorb(first_chunk.try_into().unwrap());
        sponge.absorb(second_chunk.try_into().unwrap());
        let squeezed = sponge.squeeze();
        let expected = [accumulator.coefficients.to_vec(), squeezed[..5].to_vec()].concat();

        let program =
            TestableProgram::new(program).with_non_determinism(NonDeterminism::new(secret));
        let output = program.clone().run().unwrap();
        assert_eq!(expected, output);

        triton_constraints_evaluate_to_zero(program.clone()).unwrap();
        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn horner_over_main_and_aux_leaves_gives_the_batched_value() {
        let alpha = xfe!([5, 6, 7]);
        let main_row = (0..MasterMainTable::NUM_COLUMNS as u64)
            .map(|i| bfe!(3 * i + 1))
            .collect_vec();
        let aux_row = (0..MasterAuxTable::NUM_COLUMNS as u64)
            .map(|i| xfe!([i, 2 * i + 1, 5]))
            .collect_vec();

        let mut main_words = main_row.clone();
        main_words.push(bfe!(1));
        main_words.resize(MAIN_LEAF_WORDS, bfe!(0));
        let after_main = main_words
            .chunks(10)
            .fold(main_accumulator_start(alpha), |acc, chunk| {
                crate::vm::VMState::b_absorb_horner_accumulator(acc, alpha, chunk)
            });
        let aux_words = [
            merkle_leaf_words(XFieldElement::bfe_slice(&aux_row)),
            vec![bfe!(1)],
        ]
        .concat();
        let horner = aux_words.chunks(10).fold(after_main, |acc, chunk| {
            crate::vm::VMState::x_absorb_horner3_accumulator(acc, alpha, chunk.try_into().unwrap())
        });

        let (aux_weights, main_weights) = batching_weights(alpha);
        let expected = main_row
            .iter()
            .zip(&main_weights)
            .map(|(&m, &w)| w * m)
            .chain(aux_row.iter().zip(&aux_weights).map(|(&a, &w)| w * a))
            .sum::<XFieldElement>();
        assert_eq!(expected, horner);

        // every column has its own power of α
        let mut weights = [main_weights, aux_weights].concat();
        weights.sort_by_key(|w| w.coefficients.map(|c| c.value()));
        assert!(weights.windows(2).all(|w| w[0] != w[1]));
    }

    #[test]
    fn merkle_leaf_words_give_the_packed_horner_sum() {
        let alpha = xfe!([5, 6, 7]);
        for len in [1, 8, 9, 10, 26, 27, 28, 385, 282] {
            let row = (0..len as u64).map(|i| bfe!(3 * i + 1)).collect_vec();
            let words = [merkle_leaf_words(&row), vec![bfe!(1)]].concat();
            assert_eq!(0, words.len() % 10);
            let horner = words.chunks(10).fold(XFieldElement::ZERO, |acc, chunk| {
                crate::vm::VMState::x_absorb_horner3_accumulator(
                    acc,
                    alpha,
                    chunk.try_into().unwrap(),
                )
            });
            let padded = [row.clone(), vec![bfe!(0); 2]].concat();
            let expected = padded
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
                .map(|(k, &e)| xfe!(e) * alpha.mod_pow_u32(k as u32))
                .sum::<XFieldElement>();
            assert_eq!(expected, horner, "row length {len}");
        }
    }

    #[macro_rules_attr::apply(test)]
    fn prove_verify_horner_steps() {
        // Writes 9 words at 1..=9, then reads them back with Horner steps.
        // The stack holds z₃ z₂ z₁ (all arbitrary), an accumulator, a pointer.
        let program = triton_program! {
            push 9 push 8 push 7 push 6 push 5 push 4 push 3 push 2 push 1
            push 1 write_mem 5 write_mem 4 pop 1
            push 13 push 12 push 11 push 10 push 9 push 8 push 7 push 6 push 5
            push 0 push 0 push 0 push 9
            b_horner3 x_horner3 b_horner3
            pop 1 write_io 3 pop 5 pop 4
            halt
        };

        // The expected accumulator, from the chapter “Instructions” only: a
        // step is acc·z₃ + c₀·z₂ + c₁·z₁ + c₂, where cⱼ is the word, or the
        // triple of words, at the j-th address below the pointer. RAM holds i
        // at address i for 1 ≤ i ≤ 9 and zero everywhere else, so the second
        // and third step read zeros.
        let ram = |i: i64| {
            if (1..=9).contains(&i) {
                bfe!(i)
            } else {
                bfe!(0)
            }
        };
        let xfe_at = |i: i64| xfe!([ram(i - 2), ram(i - 1), ram(i)]);
        let [z1, z2, z3] = [xfe!([5, 6, 7]), xfe!([8, 9, 10]), xfe!([11, 12, 13])];
        let step_b =
            |acc: XFieldElement, p: i64| acc * z3 + z2 * ram(p) + z1 * ram(p - 1) + ram(p - 2);
        let step_x = |acc: XFieldElement, p: i64| {
            acc * z3 + xfe_at(p) * z2 + xfe_at(p - 3) * z1 + xfe_at(p - 6)
        };
        let expected = step_b(step_x(step_b(XFieldElement::ZERO, 9), 6), -3);

        let program = TestableProgram::new(program);
        let output = program.clone().run().unwrap();
        assert_eq!(expected.coefficients.to_vec(), output);

        triton_constraints_evaluate_to_zero(program.clone()).unwrap();
        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_many_u32_operations() -> ConstraintResult {
        let many_u32_instructions = TestableProgram::new(
            crate::example_programs::PROGRAM_WITH_MANY_U32_INSTRUCTIONS.clone(),
        );
        triton_constraints_evaluate_to_zero(many_u32_instructions)
    }

    #[macro_rules_attr::apply(test)]
    fn prove_verify_many_u32_operations() {
        TestableProgram::new(crate::example_programs::PROGRAM_WITH_MANY_U32_INSTRUCTIONS.clone())
            .prove_and_verify();
    }

    #[macro_rules_attr::apply(proptest)]
    fn verifying_arbitrary_proof_does_not_panic(
        #[strategy(arb())] stark: Stark,
        #[strategy(arb())] claim: Claim,
        #[strategy(arb())] proof: Proof,
    ) {
        let _verdict = stark.verify(&claim, &proof);
    }

    #[macro_rules_attr::apply(proptest)]
    fn negative_log_2_floor(
        #[strategy(arb())]
        #[filter(#st0.value() > u64::from(u32::MAX))]
        st0: BFieldElement,
    ) {
        let program = triton_program!(push {st0} log_2_floor halt);
        let_assert!(Err(err) = VM::run(program, [].into(), [].into()));
        let_assert!(InstructionError::OpStackError(err) = err.source);
        let_assert!(OpStackError::FailedU32Conversion(element) = err);
        assert!(st0 == element);
    }

    #[macro_rules_attr::apply(test)]
    fn negative_log_2_floor_of_0() {
        let program = triton_program!(push 0 log_2_floor halt);
        let_assert!(Err(err) = VM::run(program, [].into(), [].into()));
        let_assert!(InstructionError::LogarithmOfZero = err.source);
    }

    #[macro_rules_attr::apply(test)]
    fn deep_update() {
        let domain_length = 1 << 10;
        let domain = ArithmeticDomain::of_length(domain_length).unwrap();

        let poly_degree = rand::rng().random_range(2..20);
        let low_deg_poly_coeffs: Vec<XFieldElement> = random_elements(poly_degree);
        let low_deg_poly = Polynomial::new(low_deg_poly_coeffs.clone());
        let low_deg_codeword = domain.evaluate(&low_deg_poly);

        let out_of_domain_point: XFieldElement = rand::rng().random();
        let out_of_domain_value = low_deg_poly.evaluate(out_of_domain_point);

        let component = DeepCodewordComponent {
            codeword: &low_deg_codeword,
            out_of_domain_point,
            out_of_domain_value,
            weight: XFieldElement::ONE,
        };
        let deep_poly = Prover::deep_codeword(domain, [component]);
        let poly_of_maybe_low_degree = domain.interpolate(&deep_poly);
        assert!(poly_degree as isize - 2 == poly_of_maybe_low_degree.degree());

        let bogus_out_of_domain_value = rand::rng().random();
        let bogus_component = DeepCodewordComponent {
            out_of_domain_value: bogus_out_of_domain_value,
            ..component
        };
        let bogus_deep_poly = Prover::deep_codeword(domain, [bogus_component]);
        let poly_of_hopefully_high_degree = domain.interpolate(&bogus_deep_poly);
        assert!(domain_length as isize - 1 == poly_of_hopefully_high_degree.degree());
    }

    /// Re-compose the segments of a polynomial and assert that the result is
    /// equal to the polynomial itself. Uses the Schwartz-Zippel lemma to
    /// test polynomial equality.
    fn assert_polynomial_equals_recomposed_segments<const N: usize, FF: FiniteField>(
        f: &Polynomial<FF>,
        segments: &[Polynomial<FF>; N],
        x: FF,
    ) {
        let x_pow_n = x.mod_pow_u32(N as u32);
        let evaluate_segment = |(segment_idx, segment): (_, &Polynomial<_>)| {
            segment.evaluate::<_, FF>(x_pow_n) * x.mod_pow_u32(segment_idx as u32)
        };
        let evaluated_segments = segments.iter().enumerate().map(evaluate_segment);
        let sum_of_evaluated_segments = evaluated_segments.fold(FF::zero(), |acc, x| acc + x);
        assert!(f.evaluate::<_, FF>(x) == sum_of_evaluated_segments);
    }

    fn assert_segments_degrees_are_small_enough<const N: usize, FF: FiniteField>(
        f: &Polynomial<FF>,
        segments: &[Polynomial<FF>; N],
    ) {
        let max_allowed_degree = f.degree() / (N as isize);
        let all_degrees_are_small_enough =
            segments.iter().all(|s| s.degree() <= max_allowed_degree);
        assert!(all_degrees_are_small_enough);
    }

    #[macro_rules_attr::apply(test)]
    fn split_polynomial_into_segments_of_unequal_size() {
        let coefficients: [XFieldElement; 211] = rand::rng().random();
        let f = Polynomial::new(coefficients.to_vec());

        let segments_2 = Prover::split_polynomial_into_segments::<2, _>(f.clone());
        let segments_3 = Prover::split_polynomial_into_segments::<3, _>(f.clone());
        let segments_4 = Prover::split_polynomial_into_segments::<4, _>(f.clone());
        let segments_7 = Prover::split_polynomial_into_segments::<7, _>(f.clone());

        assert_segments_degrees_are_small_enough(&f, &segments_2);
        assert_segments_degrees_are_small_enough(&f, &segments_3);
        assert_segments_degrees_are_small_enough(&f, &segments_4);
        assert_segments_degrees_are_small_enough(&f, &segments_7);

        let x = rand::rng().random();
        assert_polynomial_equals_recomposed_segments(&f, &segments_2, x);
        assert_polynomial_equals_recomposed_segments(&f, &segments_3, x);
        assert_polynomial_equals_recomposed_segments(&f, &segments_4, x);
        assert_polynomial_equals_recomposed_segments(&f, &segments_7, x);
    }

    #[macro_rules_attr::apply(test)]
    fn split_polynomial_into_segments_of_equal_size() {
        let coefficients: [BFieldElement; 2 * 3 * 4 * 7] = rand::rng().random();
        let f = Polynomial::new(coefficients.to_vec());

        let segments_2 = Prover::split_polynomial_into_segments::<2, _>(f.clone());
        let segments_3 = Prover::split_polynomial_into_segments::<3, _>(f.clone());
        let segments_4 = Prover::split_polynomial_into_segments::<4, _>(f.clone());
        let segments_7 = Prover::split_polynomial_into_segments::<7, _>(f.clone());

        assert_segments_degrees_are_small_enough(&f, &segments_2);
        assert_segments_degrees_are_small_enough(&f, &segments_3);
        assert_segments_degrees_are_small_enough(&f, &segments_4);
        assert_segments_degrees_are_small_enough(&f, &segments_7);

        let x = rand::rng().random();
        assert_polynomial_equals_recomposed_segments(&f, &segments_2, x);
        assert_polynomial_equals_recomposed_segments(&f, &segments_3, x);
        assert_polynomial_equals_recomposed_segments(&f, &segments_4, x);
        assert_polynomial_equals_recomposed_segments(&f, &segments_7, x);
    }

    #[derive(Debug, Clone, Eq, PartialEq, Hash, test_strategy::Arbitrary)]
    struct QuotientSegmentsProptestData {
        #[strategy(2_usize..10)]
        log_quotient_domain_len: usize,

        /// `None` if the quotient has no more coefficients than the quotient
        /// domain has points.
        #[strategy(proptest::option::of(0..=#log_quotient_domain_len))]
        log_overflow_domain_len: Option<usize>,

        #[strategy(1_usize..=1 << #log_overflow_domain_len.unwrap_or(#log_quotient_domain_len))]
        num_high_coefficients: usize,

        #[strategy(vec(arb(), #log_overflow_domain_len.map_or(
            #num_high_coefficients,
            |_| (1 << #log_quotient_domain_len) + #num_high_coefficients,
        )))]
        #[map(Polynomial::new)]
        quotient: Polynomial<'static, XFieldElement>,

        #[strategy(arb())]
        #[filter(#psi != BFieldElement::ZERO)]
        psi: BFieldElement,

        #[strategy(arb())]
        random_point: XFieldElement,
    }

    #[macro_rules_attr::apply(proptest)]
    fn quotient_segments_cohere_with_originating_quotient(test_data: QuotientSegmentsProptestData) {
        let quotient_domain_len = 1 << test_data.log_quotient_domain_len;
        let quotient_domain =
            ArithmeticDomain::of_length(quotient_domain_len)?.with_offset(test_data.psi);
        let quotient = &test_data.quotient;

        let overflow = test_data
            .log_overflow_domain_len
            .map(|log_len| -> Result<_, TestCaseError> {
                let root_of_twice_the_order =
                    ArithmeticDomain::generator_for_length(2 * quotient_domain_len as u64)?;
                let overflow_domain = ArithmeticDomain::of_length(1 << log_len)?
                    .with_offset(test_data.psi * root_of_twice_the_order);
                Ok((overflow_domain, overflow_domain.evaluate(quotient)))
            })
            .transpose()?;

        let segments = Prover::quotient_segments_from_codeword(
            quotient_domain.evaluate(quotient),
            quotient_domain,
            overflow,
        );

        let point = test_data.random_point;
        let point_to_the_num_segments = point.mod_pow_u32(NUM_QUOTIENT_SEGMENTS as u32);
        let recomposition = (0..)
            .zip(&segments)
            .map(|(segment_index, segment)| -> XFieldElement {
                point.mod_pow_u32(segment_index)
                    * segment.evaluate_in_same_field(point_to_the_num_segments)
            })
            .sum::<XFieldElement>();
        prop_assert_eq!(quotient.evaluate_in_same_field(point), recomposition);

        let max_segment_degree = quotient.degree() / NUM_QUOTIENT_SEGMENTS as isize;
        for segment in &segments {
            prop_assert!(segment.degree() <= max_segment_degree);
        }
    }

    #[macro_rules_attr::apply(proptest)]
    fn linear_combination_weights_samples_correct_number_of_elements(
        mut proof_stream: ProofStream,
    ) {
        let weights = LinearCombinationWeights::sample(&mut proof_stream);

        prop_assert_eq!(MasterMainTable::NUM_COLUMNS, weights.main.len());
        prop_assert_eq!(MasterAuxTable::NUM_COLUMNS, weights.aux.len());
        prop_assert_eq!(
            NUM_RANDOMIZED_QUOTIENT_SEGMENTS,
            weights.quot_segments.len()
        );
        prop_assert_eq!(NUM_DEEP_CODEWORD_COMPONENTS, weights.deep.len());
        prop_assert_eq!(
            MasterMainTable::NUM_COLUMNS + MasterAuxTable::NUM_COLUMNS,
            weights.main_and_aux().len()
        );
    }

    /// A program that executes every instruction in the instruction set.
    pub fn program_executing_every_instruction() -> TestableProgram {
        let m_step_mem_addr = 100_000;

        let program = triton_program! {
            // merkle_step using the following fake tree:
            //     ─── 1 ───
            //    ╱         ╲
            //   2           3
            //  ╱  ╲
            // 4    5
            push {m_step_mem_addr}  // _ addr (address for `merkle_step_mem`)
            push 0                  // _ addr 0 (spacer)
            push 5                  // _ addr 0 5 (node index for `merkle_step`s)
            read_io 5               // _ addr 0 5 [digest; 5]
            merkle_step             // _ addr 0 2 [digest; 5]
            merkle_step_mem         // _ addr 0 1 [digest; 5]
            divine 5                // _ addr 0 1 [digest; 5] [digest; 5]
            assert_vector           // _ addr 0 1 [digest; 5]
            pop 5                   // _ addr 0 1
            assert                  // _ addr 0
            pop 2                   // _

            // stack manipulation
            push 1 push 2 push 3    // _  1  2  3
            place 2                 // _  3  1  2
            pick 1                  // _  3  2  1
            swap 2                  // _  1  2  3
            dup 2 assert            // _  1  2  3
            addi -2 assert          // _  1  2
            addi -1 assert          // _  1
            assert                  // _

            // dot_step
            push 0 push 0 push 0    // _ [accumulator; 3]
            push 500                // _ [accumulator; 3] addr_0
            push 800                // _ [accumulator; 3] addr_0 addr_1
            xb_dot_step             // _ [accumulator; 3] addr_0 addr_1
            xx_dot_step             // _ [accumulator; 3] addr_0 addr_1
            write_io 5              // _

            // Horner steps: write 9 words to RAM, then read them back. The
            // three elements z₁, z₂, z₃ need not be powers of one element,
            // and are not here. `x_horner3` overwrites `st13` to `st15`,
            // which hold zeros at this point.
            push 9 push 8 push 7    // _ [words; 3]
            push 6 push 5 push 4    // _ [words; 6]
            push 3 push 2 push 1    // _ [words; 9]
            push 1                  // _ [words; 9] addr
            write_mem 5             // _ [words; 4] addr+5
            write_mem 4             // _ addr+9
            pop 1                   // _
            push 13 push 12 push 11 // _ [z₃; 3]
            push 10 push 9 push 8   // _ [z₃; 3] [z₂; 3]
            push 7 push 6 push 5    // _ [z₃; 3] [z₂; 3] [z₁; 3]
            push 0 push 0 push 0    // _ [z₃; 3] [z₂; 3] [z₁; 3] [acc; 3]
            push 9                  // _ [z₃; 3] [z₂; 3] [z₁; 3] [acc; 3] addr
            b_horner3               // _ [z₃; 3] [z₂; 3] [z₁; 3] [acc; 3] addr-3
            x_horner3               // _ [z₃; 3] [z₂; 3] [z₁; 3] [acc; 3] addr-12
            b_horner3               // _ [z₃; 3] [z₂; 3] [z₁; 3] [acc; 3] addr-15
            pop 5 pop 5 pop 3       // _

            // extension field arithmetic
            push 1 push 2 push 3    // _ [xfe_0; 3]
            push 7 push 8 push 9    // _ [xfe_0; 3] [xfe_1; 3]
            dup 3 dup 3 dup 3       // _ [xfe_0; 3] [xfe_1; 3] [xfe_2; 3]
            xx_add                  // _ [xfe_0; 3] [xfe_1; 3]
            dup 4 dup 4 dup 4       // _ [xfe_0; 3] [xfe_1; 3] [xfe_2; 3]
            xx_mul                  // _ [xfe_0; 3] [xfe_1; 3]
            x_invert                // _ [xfe_0; 3] [xfe_1; 3]
            push 42                 // _ [xfe_0; 3] [xfe_1; 3] 42
            xb_mul                  // _ [xfe_0; 3] [xfe_1; 3]

            // base field arithmetic
            add mul                 // _ bfe_0 bfe_1 bfe_2 bfe_3
            addi 0                  // _ bfe_0 bfe_1 bfe_2 bfe_3
            invert                  // _ bfe_0 bfe_1 bfe_2 bfe_3
            mul add                 // _ bfe_0 bfe_1
            eq                      // _ bfe_0
            pop 1                   // _

            // bit-wise arithmetic
            push 38                 // _ 38
            push 2                  // _ 38 2
            pow                     // _ big_num
            push 1337               // _ big_num 1337
            add                     // _ big_num
            split                   // _ u32_0 u32_1
            dup 1 dup 1 lt pop 1    // _ u32_0 u32_1
            dup 1 and               // _ u32_0 u32_1
            dup 1 xor               // _ u32_0 u32_1
            push 9                  // _ u32_0 u32_1 9
            log_2_floor pop 1       // _ u32_0 u32_1
            div_mod                 // _ u32_0 u32_1
            pop_count               // _ u32_0 u32_1
            pop 2                   // _

            // Sponge
            sponge_init             // _
            divine 5 divine 5       // _ [stuff; 10]
            sponge_absorb           // _
            push 42                 // _ 42
            sponge_absorb_mem       // _ 52
            pop 1                   // _
            sponge_squeeze          // _ [stuff; 10]
            hash                    // _ [stuff; 5]
            pop 5                   // _

            // absorbing secret input into the Sponge and a Horner accumulator
            push 0 push 0 push 0    // _ [α; 3]
            push 0 push 0 push 0    // _ [α; 3] [acc; 3]
            divine 5 divine 5       // _ [α; 3] [acc; 3] [stuff; 10]
            x_absorb_horner3        // _ [α; 3] [acc'; 3] [stuff'; 10]
            b_absorb_horner10       // _ [α; 3] [acc''; 3] [stuff''; 10]
            pop 5 pop 5 pop 5 pop 1 // _

            // RAM
            push 300                // _ address
            read_mem 5              // _ [stuff; 5] address
            swap 6                  // _ [stuff; 5] address
            write_mem 5             // _ address
            pop 1                   // _

            // control flow
            push 0 skiz nop         // _
            push 1 skiz nop         // _
            push 0 push 2           // _ 0 2
            push 0 push 0 push 0    // _ 0 2 [0; 3]
            push 0 push 0           // _ 0 2 [0; 5]
            call rec_or_ret         // _ 0 0 [0; 5]
            pop 5 pop 2             // _
            push 2                  // _ 2
            call rec                // _ 0
            pop 1
            halt

            // BEFORE: _ n
            // AFTER:  _ 0
            rec:
                dup 0 push 0 eq     // _ n n==0
                skiz return         // _ n
                push -1 add         // _ n-1
                recurse             // _ n-1

            // BEFORE: _ m n [_; 5]
            // AFTER:  _ m m [_; 5]
            rec_or_ret:
                swap 5              // _ m [_; 5] n
                push -1 add         // _ m [_; 5] n-1
                swap 5              // _ m n-1 [_; 5]
                recurse_or_return   // _ m n-1 [_; 5]
        };

        let tree_node_5 = Digest::new(bfe_array![5; 5]);
        let tree_node_4 = Digest::new(bfe_array![4; 5]);
        let tree_node_3 = Digest::new(bfe_array![3; 5]);
        let tree_node_2 = Tip5::hash_pair(tree_node_4, tree_node_5);
        let tree_node_1 = Tip5::hash_pair(tree_node_2, tree_node_3);

        let public_input = tree_node_5.values().to_vec();

        let secret_input = [
            tree_node_1.reversed().values().to_vec(),
            bfe_vec![1337; 10],
            bfe_vec![7; 3 * tip5::RATE],
        ]
        .concat();
        let mut ram = (0..)
            .zip(42..)
            .take(1_000)
            .map(|(l, r)| (bfe!(l), bfe!(r)))
            .collect::<HashMap<_, _>>();
        for (address, digest_element) in (m_step_mem_addr..).zip(tree_node_3.values()) {
            ram.insert(bfe!(address), digest_element);
        }
        let non_determinism = NonDeterminism::new(secret_input)
            .with_digests([tree_node_4])
            .with_ram(ram);

        TestableProgram::new(program)
            .with_input(public_input)
            .with_non_determinism(non_determinism)
    }

    #[macro_rules_attr::apply(test)]
    fn program_executing_every_instruction_actually_executes_every_instruction() {
        let TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = program_executing_every_instruction();
        let (aet, _) = VM::trace_execution(program, public_input, non_determinism).unwrap();
        let opcodes_of_all_executed_instructions = aet
            .processor_trace
            .column(ProcessorMainColumn::CI.main_index())
            .iter()
            .copied()
            .collect::<HashSet<_>>();

        // `write_pcs` writes an obligation, which only a program with a
        // matching witness can prove, for one choice of STARK parameters. The
        // tests of module `obligation` and
        // `constraints_evaluate_to_zero_on_program_writing_obligations` cover it.
        let all_opcodes = Instruction::iter()
            .filter(|instruction| !matches!(instruction, Instruction::WritePcs(_)))
            .map(|instruction| instruction.opcode_b())
            .collect::<HashSet<_>>();

        all_opcodes
            .difference(&opcodes_of_all_executed_instructions)
            .for_each(|&opcode| {
                let instruction = Instruction::try_from(opcode).unwrap();
                eprintln!("Instruction {instruction} was not executed.");
            });
        assert_eq!(all_opcodes, opcodes_of_all_executed_instructions);
    }

    #[macro_rules_attr::apply(test)]
    fn constraints_evaluate_to_zero_on_program_executing_every_instruction() -> ConstraintResult {
        triton_constraints_evaluate_to_zero(program_executing_every_instruction())
    }

    /// Verify that the program-hashing logic has not regressed.
    ///
    /// If a change is intentional, update the expected snapshot.
    #[macro_rules_attr::apply(test)]
    fn program_hash_is_unchanged() {
        insta::assert_snapshot!(
            program_executing_every_instruction().program.hash(),
            @"10470710665643392854,\
            12087060893726882944,\
            02983260068426347006,\
            07631419774993803561,\
            08977145787195650359",
        );
    }

    #[macro_rules_attr::apply(test)]
    #[allow(deprecated)]
    fn different_ldts_are_mutually_incompatible() {
        let program = || triton_program!(halt);
        let claim = Claim::about_program(&program());
        let non_determinism = || NonDeterminism::default();

        let stark_fri = Stark::low_security().with_ldt_choice(LdtChoice::Fri);
        let proof_fri = crate::prove(stark_fri, &claim, program(), non_determinism()).unwrap();
        assert!(crate::verify(stark_fri, &claim, &proof_fri)); // sanity check

        let stark_stir = Stark::low_security().with_ldt_choice(LdtChoice::Stir);
        let proof_stir = crate::prove(stark_stir, &claim, program(), non_determinism()).unwrap();
        assert!(crate::verify(stark_stir, &claim, &proof_stir)); // sanity check

        assert!(!crate::verify(stark_fri, &claim, &proof_stir));
        assert!(!crate::verify(stark_stir, &claim, &proof_fri));
    }

    #[macro_rules_attr::apply(test)]
    #[allow(deprecated)]
    fn num_proof_items_is_the_number_of_items_of_a_proof() {
        let program = triton_program!(push 1 push 2 add pop 1 halt);
        let claim = Claim::about_program(&program);
        let starks = [
            Stark::low_security().with_ldt_choice(LdtChoice::Fri),
            Stark::low_security().with_ldt_choice(LdtChoice::Stir),
            Stark::low_security().with_log2_stir_folding_factor(2),
            Stark::default(),
        ];

        let mut num_stir_rounds = vec![];
        for stark in starks {
            let proof = crate::prove(stark, &claim, program.clone(), [].into()).unwrap();
            let padded_height = proof.padded_height().unwrap();
            let num_items = ProofStream::try_from(&proof).unwrap().items.len();
            assert_eq!(num_items, stark.num_proof_items(padded_height).unwrap());
            if let Ok(stir) = stark.stir(padded_height) {
                num_stir_rounds.push(stir.round_queries().len());
            }
        }

        // the test covers STIR with and without full rounds
        assert!(num_stir_rounds.contains(&0), "{num_stir_rounds:?}");
        assert!(
            num_stir_rounds.iter().any(|&m| m > 0),
            "{num_stir_rounds:?}"
        );
    }

    #[macro_rules_attr::apply(test)]
    fn different_proximty_regimes_are_mutually_incompatible() {
        let program = || triton_program!(halt);
        let claim = Claim::about_program(&program());
        let non_determinism = || NonDeterminism::default();

        let stark_conjectured = Stark::low_security().with_soundness(ProximityRegime::Conjectured);
        let proof_conjectured =
            crate::prove(stark_conjectured, &claim, program(), non_determinism()).unwrap();
        assert!(crate::verify(stark_conjectured, &claim, &proof_conjectured)); // sanity check

        let stark_proven = Stark::low_security().with_soundness(ProximityRegime::Proven);
        let proof_proven =
            crate::prove(stark_proven, &claim, program(), non_determinism()).unwrap();
        assert!(crate::verify(stark_proven, &claim, &proof_proven)); // sanity check

        assert!(!crate::verify(stark_conjectured, &claim, &proof_proven));
        assert!(!crate::verify(stark_proven, &claim, &proof_conjectured));
    }

    // Not `#[macro_rules_attr::apply(test)]` because this test is only intended
    // to inform about internal parameters of the LDTs.
    #[test]
    #[allow(deprecated)]
    fn print_various_ldt_parameters() {
        const LOG2_PADDED_HEIGHTS: RangeInclusive<usize> = 8..=29;

        let mut fris = ProximityRegime::iter()
            .map(|s| (s, HashMap::new()))
            .collect::<HashMap<_, _>>();
        let mut stirs = ProximityRegime::iter()
            .map(|s| (s, HashMap::new()))
            .collect::<HashMap<_, _>>();
        for (soundness, h) in ProximityRegime::iter().cartesian_product(LOG2_PADDED_HEIGHTS) {
            let stark = Stark::default().with_soundness(soundness);
            let fri = stark.fri(1 << h).unwrap();
            let stir = stark.stir(1 << h).unwrap();
            fris.get_mut(&soundness).unwrap().insert(h, fri);
            stirs.get_mut(&soundness).unwrap().insert(h, stir);
        }

        let print_table = |title: &str,
                           rows: RangeInclusive<usize>,
                           accessor: &dyn Fn(&dyn LdtStats) -> usize| {
            println!(
                "## {title}\n| log₂(padded height) | {0} {2} | {0} {3} | {1} {2} | {1} {3} |",
                "FRI", "STIR", "(proven)", "(conjectured)",
            );
            println!(
                "|-{:->19}:|-{:->12}:|-{:->17}:|-{:->13}:|-{:->18}:|",
                "", "", "", "", ""
            );
            for r in rows {
                println!(
                    "| {r:>19} | {:>12} | {:>17} | {:>13} | {:>18} |",
                    accessor(&fris[&ProximityRegime::Proven][&r]).to_string(),
                    accessor(&fris[&ProximityRegime::Conjectured][&r]).to_string(),
                    accessor(&stirs[&ProximityRegime::Proven][&r]).to_string(),
                    accessor(&stirs[&ProximityRegime::Conjectured][&r]).to_string(),
                );
            }
            println!("\n");
        };

        print_table("Number of Rounds", LOG2_PADDED_HEIGHTS, &|s| s.num_rounds());
        print_table(
            "Number of Queries (first round)",
            LOG2_PADDED_HEIGHTS,
            &|s| s.num_first_round_queries(),
        );
        print_table("Number of Queries (total)", LOG2_PADDED_HEIGHTS, &|s| {
            s.num_total_queries()
        });
        print_table("log₂(initial domain len)", LOG2_PADDED_HEIGHTS, &|s| {
            s.log2_initial_domain_len()
        });
        print_table("log₂(final degree + 1)", LOG2_PADDED_HEIGHTS, &|s| {
            s.log2_final_degree_plus_1()
        });
        print_table("proof size [KiB]", 8..=20, &|s| s.proof_size());
    }
}
