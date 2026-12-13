// The proof item `FriResponse` stays until FRI is removed.
#![allow(deprecated)]

use arbitrary::Arbitrary;
use strum::Display;
use strum::EnumCount;
use strum::EnumDiscriminants;
use strum::EnumIter;
use twenty_first::math::bfield_codec::BFieldCodecError;
use twenty_first::prelude::*;

use crate::error::ProofStreamError;
use crate::error::ProofStreamError::UnexpectedItem;
use crate::low_degree_test::fri::FriResponse;
use crate::low_degree_test::stir::StirResponse;
use crate::table::AuxiliaryRow;
use crate::table::MainRow;
use crate::table::OodQuotientSegments;
use crate::table::RandQuotientSegments;

pub type AuthenticationStructure = Vec<Digest>;

/// Rows of a table, each encoded followed by the padding that
/// [`Tip5::hash_varlen`] appends: a one, then zeros up to a multiple of
/// [`tip5::RATE`]. A recursive verifier can then hash a row by absorbing
/// it from memory as it is. The padding carries no information, and decoding
/// rejects any other padding.
#[derive(Debug, Clone, Eq, PartialEq, Hash, Arbitrary)]
pub struct PaddedRows<R>(pub Vec<R>);

impl<R> PaddedRows<R> {
    /// The length of an encoded row with its padding.
    pub fn padded_row_length(row_length: usize) -> usize {
        (row_length / tip5::RATE + 1) * tip5::RATE
    }
}

impl<R: BFieldCodec> BFieldCodec for PaddedRows<R> {
    type Error = BFieldCodecError;

    fn decode(sequence: &[BFieldElement]) -> Result<Box<Self>, Self::Error> {
        let row_length = R::static_length().ok_or(BFieldCodecError::InvalidLengthIndicator)?;
        let padded_length = Self::padded_row_length(row_length);
        let (num_rows, rows) = sequence
            .split_first()
            .ok_or(BFieldCodecError::EmptySequence)?;
        let num_rows = usize::try_from(num_rows.value())?;
        let expected_length = num_rows
            .checked_mul(padded_length)
            .ok_or(BFieldCodecError::InvalidLengthIndicator)?;
        if rows.len() < expected_length {
            return Err(BFieldCodecError::SequenceTooShort);
        }
        if rows.len() > expected_length {
            return Err(BFieldCodecError::SequenceTooLong);
        }
        let rows = rows
            .chunks_exact(padded_length)
            .map(|padded_row| {
                let (row, padding) = padded_row.split_at(row_length);
                let (one, zeros) = padding.split_first().unwrap();
                if *one != bfe!(1) || zeros.iter().any(|&z| z != bfe!(0)) {
                    return Err(BFieldCodecError::ElementOutOfRange);
                }
                R::decode(row)
                    .map(|row| *row)
                    .map_err(|e| BFieldCodecError::InnerDecodingFailure(e.into()))
            })
            .collect::<Result<_, _>>()?;
        Ok(Box::new(Self(rows)))
    }

    fn encode(&self) -> Vec<BFieldElement> {
        let mut sequence = vec![bfe!(self.0.len() as u64)];
        for row in &self.0 {
            let row = row.encode();
            let num_zeros = Self::padded_row_length(row.len()) - row.len() - 1;
            sequence.extend(row);
            sequence.push(bfe!(1));
            sequence.extend(vec![bfe!(0); num_zeros]);
        }
        sequence
    }

    fn static_length() -> Option<usize> {
        None
    }
}

macro_rules! proof_items {
    ($($variant:ident($payload:ty) => $in_fiat_shamir_heuristic:literal, $try_into_fn:ident,)+) => {
        #[derive(
            Debug,
            Display,
            Clone,
            Eq,
            PartialEq,
            Hash,
            EnumCount,
            EnumDiscriminants,
            BFieldCodec,
            Arbitrary,
        )]
        #[strum_discriminants(name(ProofItemVariant))]
        // discriminants' default derives: Debug, Copy, Clone, Eq, PartialEq
        #[strum_discriminants(derive(Display, EnumIter, BFieldCodec, Arbitrary))]
        pub enum ProofItem {
            $( $variant($payload), )+
        }

        impl ProofItem {
            /// Whether a given proof item should be considered in the
            /// Fiat-Shamir heuristic.
            ///
            /// The Fiat-Shamir heuristic is sound only if all elements in the
            /// (current) transcript are considered. However, certain elements
            /// indirectly appear more than once. For example, a Merkle root is
            /// a commitment to any number of elements. If the Merkle root is
            /// part of the transcript, has been considered in the Fiat-Shamir
            /// heuristic, and assuming collision resistance of the hash
            /// function in use, none of the committed-to elements have to be
            /// considered in the Fiat-Shamir heuristic again. This also extends
            /// to the authentication structure of these elements, et cetera.
            pub const fn include_in_fiat_shamir_heuristic(&self) -> bool {
                match self {
                    $( Self::$variant(_) => $in_fiat_shamir_heuristic, )+
                }
            }

            $(
            pub fn $try_into_fn(self) -> Result<$payload, ProofStreamError> {
                match self {
                    Self::$variant(payload) => Ok(payload),
                    _ => Err(UnexpectedItem {
                        expected: ProofItemVariant::$variant,
                        got: self,
                    }),
                }
            }
            )+
        }

        impl ProofItemVariant {
            pub fn payload_static_length(self) -> Option<usize> {
                match self {
                    $( Self::$variant => <$payload>::static_length(), )+
                }
            }

            /// See [`ProofItem::include_in_fiat_shamir_heuristic`].
            pub const fn include_in_fiat_shamir_heuristic(self) -> bool {
                match self {
                    $( Self::$variant => $in_fiat_shamir_heuristic, )+
                }
            }

            /// Can be used as “reflection”, for example through `syn`.
            pub const fn payload_type(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($payload), )+
                }
            }
        }
    };
}

proof_items!(
    MerkleRoot(Digest) => true, try_into_merkle_root,
    Log2PaddedHeight(u32) => true, try_into_log2_padded_height,
    OutOfDomainMainRow(Box<MainRow<XFieldElement>>) => true, try_into_out_of_domain_main_row,
    OutOfDomainAuxRow(Box<AuxiliaryRow>) => true, try_into_out_of_domain_aux_row,
    OutOfDomainQuotientSegments(OodQuotientSegments) => true, try_into_out_of_domain_quot_segments,
    Polynomial(Polynomial<'static, XFieldElement>) => true, try_into_polynomial,
    StirOutOfDomainValues(Vec<XFieldElement>) => true, try_into_stir_ood_values,

    // For performance reasons (only!), the following items are not included in
    // the Fiat-Shamir heuristic. The resulting proof system is still sound if
    // (and only if!) the prover has already committed to the item in question
    // in some other fashion.
    //
    // Before including additional items in the section below, make certain that
    // the prover is _actually_ committed to the item in some other fashion.
    // An oversight will lead (and has led) to soundness vulnerabilities. If you
    // are unsure, better err on the side of performance degradation than on the
    // side of an unsound verifier.
    //
    // Ideally, write down the argument right above the item; bonus points if
    // you write down a proof instead. This helps in making assumptions (more)
    // explicit.

    // 1. An authentication structure is only valid with respect to some
    //    `MerkleRoot`.
    // 2. Merkle roots alter the Fiat-Shamir state, committing the prover.
    // 3. For every authentication structure we supply, the corresponding Merkle
    //    root is integrated into the proof stream first.
    // 4. The verifier samples the indices the prover should open.
    AuthenticationStructure(AuthenticationStructure) => false, try_into_authentication_structure,

    // 1. A (main, aux, or quotient-segment) row is only hashed in full, never
    //    partially.
    // 2. All rows of a table are put into a Merkle tree.
    // 3. The root of that tree is integrated into the proof stream before
    //    any row is revealed.
    // 4. The verifier dictates which rows to reveal.
    MasterMainTableRows(PaddedRows<MainRow<BFieldElement>>) => false, try_into_master_main_table_rows,
    MasterAuxTableRows(PaddedRows<AuxiliaryRow>) => false, try_into_master_aux_table_rows,
    QuotientSegmentsElements(PaddedRows<RandQuotientSegments>) => false, try_into_quot_segments_elements,

    // 1. The Merkle root of the tree of the codeword is integrated into the
    //    proof stream before the codeword is sent.
    FriCodeword(Vec<XFieldElement>) => false, try_into_fri_codeword,

    // Since a `{Fri, Stir}Response` is both, an authentication structure and
    // some revealed elements, the arguments of `AuthenticationStructure` and
    // the tables' rows apply.
    FriResponse(FriResponse) => false, try_into_fri_response,
    StirResponse(StirResponse) => false, try_into_stir_response,
);

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use std::collections::HashSet;

    use assert2::assert;
    use assert2::let_assert;
    use proptest::prelude::*;
    use strum::IntoEnumIterator;

    use crate::proof::Proof;
    use crate::proof_stream::ProofStream;
    use crate::shared_tests::LeavedMerkleTreeTestData;
    use crate::tests::proptest;
    use crate::tests::test;

    use super::*;

    #[macro_rules_attr::apply(proptest)]
    fn serialize_stir_response_in_isolation(leaved_merkle_tree: LeavedMerkleTreeTestData) {
        let response = leaved_merkle_tree.into_stir_response();
        let encoding = response.encode();
        let_assert!(Ok(decoding) = StirResponse::decode(&encoding));
        prop_assert_eq!(response, *decoding);
    }

    #[macro_rules_attr::apply(proptest)]
    fn serialize_stir_response_in_proof_stream(leaved_merkle_tree: LeavedMerkleTreeTestData) {
        let response = leaved_merkle_tree.into_stir_response();
        let mut proof_stream = ProofStream::new();
        proof_stream.enqueue(ProofItem::StirResponse(response.clone()));
        let proof: Proof = proof_stream.into();

        let_assert!(Ok(mut proof_stream) = ProofStream::try_from(&proof));
        let_assert!(Ok(proof_item) = proof_stream.dequeue());
        let_assert!(Ok(response_) = proof_item.try_into_stir_response());
        prop_assert_eq!(response, response_);
    }

    #[macro_rules_attr::apply(proptest)]
    fn serialize_authentication_structure_in_isolation(
        leaved_merkle_tree: LeavedMerkleTreeTestData,
    ) {
        let auth_structure = leaved_merkle_tree.auth_structure;
        let encoding = auth_structure.encode();
        let_assert!(Ok(decoding) = AuthenticationStructure::decode(&encoding));
        prop_assert_eq!(auth_structure, *decoding);
    }

    #[macro_rules_attr::apply(proptest)]
    fn serialize_authentication_structure_in_proof_stream(
        leaved_merkle_tree: LeavedMerkleTreeTestData,
    ) {
        let auth_structure = leaved_merkle_tree.auth_structure;
        let mut proof_stream = ProofStream::new();
        proof_stream.enqueue(ProofItem::AuthenticationStructure(auth_structure.clone()));
        let proof: Proof = proof_stream.into();

        let_assert!(Ok(mut proof_stream) = ProofStream::try_from(&proof));
        let_assert!(Ok(proof_item) = proof_stream.dequeue());
        let_assert!(Ok(auth_structure_) = proof_item.try_into_authentication_structure());
        prop_assert_eq!(auth_structure, auth_structure_);
    }

    #[macro_rules_attr::apply(test)]
    fn interpreting_a_merkle_root_as_anything_else_gives_appropriate_error() {
        let fake_root = Digest::default();
        let item = ProofItem::MerkleRoot(fake_root);
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_authentication_structure());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_stir_response());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_master_main_table_rows());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_master_aux_table_rows());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_out_of_domain_main_row());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_out_of_domain_aux_row());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_out_of_domain_quot_segments());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_log2_padded_height());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_quot_segments_elements());
        assert!(let Err(UnexpectedItem{..}) = item.clone().try_into_stir_ood_values());
        assert!(let Err(UnexpectedItem{..}) = item.try_into_polynomial());
    }

    #[macro_rules_attr::apply(test)]
    fn proof_item_payload_static_length_is_as_expected() {
        assert!(let Some(_) =  ProofItemVariant::MerkleRoot.payload_static_length());
        assert!(let Some(_) =  ProofItemVariant::Log2PaddedHeight.payload_static_length());
        assert_eq!(None, ProofItemVariant::StirResponse.payload_static_length());
    }

    #[macro_rules_attr::apply(test)]
    fn can_loop_over_proof_item_variants() {
        let all_discriminants: HashSet<_> = ProofItemVariant::iter()
            .map(|variant| variant.bfield_codec_discriminant())
            .collect();
        assert_eq!(ProofItem::COUNT, all_discriminants.len());
    }

    #[macro_rules_attr::apply(test)]
    fn proof_item_and_its_variant_have_same_bfield_codec_discriminant() {
        assert_eq!(
            ProofItem::MerkleRoot(Digest::default()).bfield_codec_discriminant(),
            ProofItemVariant::MerkleRoot.bfield_codec_discriminant()
        );
        assert_eq!(
            ProofItem::Log2PaddedHeight(0).bfield_codec_discriminant(),
            ProofItemVariant::Log2PaddedHeight.bfield_codec_discriminant()
        );
        assert_eq!(
            ProofItem::Polynomial(Polynomial::new(vec![])).bfield_codec_discriminant(),
            ProofItemVariant::Polynomial.bfield_codec_discriminant()
        );
    }

    #[macro_rules_attr::apply(test)]
    fn proof_item_variants_payload_type_has_expected_format() {
        assert_eq!("Digest", ProofItemVariant::MerkleRoot.payload_type());
    }
}
