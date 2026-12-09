use std::ops::AddAssign;

use air::AIR;
use air::table::TableId;
use air::table::hash::HashTable;
use air::table::hash::PermutationTrace;
use air::table::op_stack;
use air::table::processor;
use air::table::ram;
use air::table_column::HashMainColumn::CI;
use air::table_column::MasterMainColumn;
use arbitrary::Arbitrary;
use indexmap::IndexMap;
use indexmap::map::Entry::Occupied;
use indexmap::map::Entry::Vacant;
use isa::error::InstructionError;
use isa::error::InstructionError::InstructionPointerOverflow;
use isa::instruction::Instruction;
use isa::program::Program;
use itertools::Itertools;
use ndarray::Array2;
use ndarray::ArrayView2;
use rayon::prelude::*;
use strum::EnumCount;
use strum::IntoEnumIterator;
use twenty_first::prelude::*;

use crate::ndarray_helper::ROW_AXIS;
use crate::table;
use crate::table::u32::U32TableEntry;
use crate::vm::CoProcessorCall;
use crate::vm::VMState;

/// An Algebraic Execution Trace (AET) is the primary witness required for proof
/// generation. It holds every intermediate state of the processor and all
/// co-processors, alongside additional witness information, such as the number
/// of times each instruction has been looked up (equivalently, how often each
/// instruction has been executed).
#[derive(Debug, Clone)]
pub struct AlgebraicExecutionTrace {
    /// The program that was executed in order to generate the trace.
    pub program: Program,

    /// The number of times each instruction has been executed.
    ///
    /// Each instruction in the `program` has one associated entry in
    /// `instruction_multiplicities`, counting the number of times this
    /// specific instruction at that location in the program memory has been
    /// executed.
    pub instruction_multiplicities: Vec<u32>,

    /// Records the state of the processor after each instruction.
    pub processor_trace: Array2<BFieldElement>,

    pub op_stack_underflow_trace: Array2<BFieldElement>,

    pub ram_trace: Array2<BFieldElement>,

    /// The trace of hashing the program whose execution generated this
    /// `AlgebraicExecutionTrace`. The resulting digest
    /// 1. ties a [`Proof`](crate::proof::Proof) to the program it was produced
    ///    from, and
    /// 1. is accessible to the program being executed.
    pub program_hash_trace: Array2<BFieldElement>,

    /// For the `hash` instruction, the hash trace records the internal state of
    /// the Tip5 permutation for each round.
    pub hash_trace: Array2<BFieldElement>,

    /// For the Sponge instructions, i.e., `sponge_init`, `sponge_absorb`,
    /// `sponge_absorb_mem`, and `sponge_squeeze`, the Sponge trace records the
    /// internal state of the Tip5 permutation for each round.
    pub sponge_trace: Array2<BFieldElement>,

    /// The u32 entries hold all pairs of BFieldElements that were written to
    /// the U32 Table, alongside the u32 instruction that was executed at
    /// the time. Additionally, it records how often the instruction was
    /// executed with these arguments.
    //
    // `IndexMap` over `HashMap` for deterministic iteration order. This is not
    // needed for correctness of the STARK.
    pub u32_entries: IndexMap<U32TableEntry, u64>,

    /// Records how often each entry in the cascade table was looked up.
    //
    // `IndexMap` over `HashMap` for the same reasons as for field `u32_entries`
    pub cascade_table_lookup_multiplicities: IndexMap<u16, u64>,

    /// Records how often each entry in the lookup table was looked up.
    pub lookup_table_lookup_multiplicities: [u64; AlgebraicExecutionTrace::LOOKUP_TABLE_HEIGHT],
}

/// Remembers, for every 16-bit limb, the index of the limb's entry in
/// [`AlgebraicExecutionTrace::cascade_table_lookup_multiplicities`].
///
/// Looking up a limb's multiplicity by index is a lot cheaper than hashing
/// the limb, and this happens for every limb of every split-and-lookup S-box
/// of every recorded permutation.
///
/// The cache only speeds up recording an [`AlgebraicExecutionTrace`]. It is
/// not part of the trace, and can be discarded, or replaced by a
/// [new](Self::new) one, at any time.
pub(crate) struct CascadeEntryIndexCache {
    /// The (presumed) index of every limb's entry, or [`u32::MAX`] if
    /// unknown. Every use must check that the entry at the index is the
    /// limb's entry: the map is public and can be modified, and the cache
    /// might have been used for a different trace.
    indices: Vec<u32>,
}

impl CascadeEntryIndexCache {
    pub fn new() -> Self {
        let indices = vec![u32::MAX; 1 << u16::BITS];
        Self { indices }
    }
}

/// Rows that are about to be appended to the tables of an
/// [`AlgebraicExecutionTrace`], in row-major order; see
/// [`AlgebraicExecutionTrace::append_trace_rows`].
#[derive(Debug, Default, Clone)]
pub(crate) struct TraceRows {
    processor: Vec<BFieldElement>,
    op_stack: Vec<BFieldElement>,
    ram: Vec<BFieldElement>,

    /// What the rows of the two traces of the hash coprocessor are made
    /// from. Making the rows is left for later, when all of them can be made
    /// at once, in parallel.
    hash: Vec<HashTableSegment>,
    sponge: Vec<HashTableSegment>,
}

/// Consecutive rows of the Hash Table that belong together: those of one
/// permutation on behalf of some instruction or, for instruction
/// [`SpongeInit`](Instruction::SpongeInit), the one row for the initial state
/// of the Sponge, in which case there is no permutation to speak of.
#[derive(Debug, Copy, Clone)]
struct HashTableSegment {
    instruction: Instruction,
    trace: PermutationTrace,
}

impl HashTableSegment {
    const NUM_COLUMNS: usize = <HashTable as AIR>::MainColumn::COUNT;

    fn initial_sponge_state() -> Self {
        let instruction = Instruction::SpongeInit;
        let trace = [Tip5::init().state; tip5::NUM_ROUNDS + 1];
        Self { instruction, trace }
    }

    /// The number of elements of the segment's rows.
    fn len(&self) -> usize {
        match self.instruction {
            Instruction::SpongeInit => Self::NUM_COLUMNS,
            _ => table::hash::TRACE_TABLE_ROWS_LEN,
        }
    }

    /// Write the segment's rows, in row-major order, to the given slice,
    /// which must hold [`Self::len`] zeros.
    fn fill_rows(&self, rows: &mut [BFieldElement]) {
        if self.instruction == Instruction::SpongeInit {
            let round_number = 0;
            let row = table::hash::trace_row_to_table_row(self.trace[0], round_number);
            rows.copy_from_slice(row.as_slice().unwrap());
        } else {
            table::hash::fill_table_rows_using_trace(rows, self.trace);
        }
        for row in rows.chunks_exact_mut(Self::NUM_COLUMNS) {
            row[CI.main_index()] = self.instruction.opcode_b();
        }
    }

    /// The rows of all the given segments, in row-major order.
    fn rows(segments: &[Self]) -> Vec<BFieldElement> {
        // Few segments are not worth the overhead of working in parallel.
        const MIN_SEGMENTS_PER_THREAD: usize = 64;

        let num_elements = segments.iter().map(Self::len).sum();
        let mut rows = vec![bfe!(0); num_elements];

        // every segment's part of the rows
        let mut segments_rows = Vec::with_capacity(segments.len());
        let mut remaining_rows = rows.as_mut_slice();
        for segment in segments {
            let (segment_rows, rest) = remaining_rows.split_at_mut(segment.len());
            segments_rows.push(segment_rows);
            remaining_rows = rest;
        }

        if segments.len() < 2 * MIN_SEGMENTS_PER_THREAD {
            for (segment, segment_rows) in segments.iter().zip(segments_rows) {
                segment.fill_rows(segment_rows);
            }
        } else {
            segments
                .par_iter()
                .zip(segments_rows)
                .with_min_len(MIN_SEGMENTS_PER_THREAD)
                .for_each(|(segment, segment_rows)| segment.fill_rows(segment_rows));
        }

        rows
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Arbitrary)]
pub struct TableHeight {
    pub table: TableId,
    pub height: usize,
}

impl AlgebraicExecutionTrace {
    pub(crate) const LOOKUP_TABLE_HEIGHT: usize = 1 << 8;

    pub fn new(program: Program) -> Self {
        const PROCESSOR_WIDTH: usize = <processor::ProcessorTable as AIR>::MainColumn::COUNT;
        const OP_STACK_WIDTH: usize = <op_stack::OpStackTable as AIR>::MainColumn::COUNT;
        const RAM_WIDTH: usize = <ram::RamTable as AIR>::MainColumn::COUNT;
        const HASH_WIDTH: usize = <HashTable as AIR>::MainColumn::COUNT;

        let program_len = program.len_bwords();

        let mut aet = Self {
            program,
            instruction_multiplicities: vec![0_u32; program_len],
            processor_trace: Array2::default([0, PROCESSOR_WIDTH]),
            op_stack_underflow_trace: Array2::default([0, OP_STACK_WIDTH]),
            ram_trace: Array2::default([0, RAM_WIDTH]),
            program_hash_trace: Array2::default([0, HASH_WIDTH]),
            hash_trace: Array2::default([0, HASH_WIDTH]),
            sponge_trace: Array2::default([0, HASH_WIDTH]),
            u32_entries: IndexMap::new(),
            cascade_table_lookup_multiplicities: IndexMap::new(),
            lookup_table_lookup_multiplicities: [0; Self::LOOKUP_TABLE_HEIGHT],
        };
        aet.fill_program_hash_trace();
        aet
    }

    /// An empty trace that records a part of the execution that `self` is the
    /// trace of. It becomes part of `self` through [`Self::merge_segments`].
    ///
    /// Such a trace knows nothing about the program, except for its length.
    pub(crate) fn for_segment(&self) -> Self {
        let empty_trace = |trace: &Array2<BFieldElement>| Array2::default([0, trace.ncols()]);
        Self {
            program: Program::new(&[]),
            instruction_multiplicities: vec![0; self.instruction_multiplicities.len()],
            processor_trace: empty_trace(&self.processor_trace),
            op_stack_underflow_trace: empty_trace(&self.op_stack_underflow_trace),
            ram_trace: empty_trace(&self.ram_trace),
            program_hash_trace: empty_trace(&self.program_hash_trace),
            hash_trace: empty_trace(&self.hash_trace),
            sponge_trace: empty_trace(&self.sponge_trace),
            u32_entries: IndexMap::new(),
            cascade_table_lookup_multiplicities: IndexMap::new(),
            lookup_table_lookup_multiplicities: [0; Self::LOOKUP_TABLE_HEIGHT],
        }
    }

    /// Make the given [segments](Self::for_segment), which recorded
    /// consecutive parts of an execution, and their rows part of this trace.
    /// The result is the same as if this trace had recorded the entire
    /// execution.
    ///
    /// The rows of the Processor Table are those of all segments. Apart from
    /// them, the segments' [`TraceRows`] hold all of the segments' rows.
    pub(crate) fn merge_segments(
        &mut self,
        segments: Vec<(Self, TraceRows)>,
        processor_rows: Vec<BFieldElement>,
    ) {
        const NUM_LIMBS: usize = 1 << u16::BITS;

        let all_rows = TraceRows {
            processor: processor_rows,
            op_stack: concat_in_parallel(&segments, |(_, rows)| &rows.op_stack),
            ram: concat_in_parallel(&segments, |(_, rows)| &rows.ram),
            hash: concat_in_parallel(&segments, |(_, rows)| &rows.hash),
            sponge: concat_in_parallel(&segments, |(_, rows)| &rows.sponge),
        };

        // Most limbs are looked up in most segments. The total multiplicities
        // do not depend on the order of the segments, unlike the order of the
        // entries, which is that of the limbs' first lookups: only the
        // segments that are the first to look up some limb matter for it.
        let no_lookups = || (vec![0_u64; NUM_LIMBS], vec![usize::MAX; NUM_LIMBS]);
        let (multiplicities, first_segments) = segments
            .par_iter()
            .enumerate()
            .with_min_len(16)
            .fold(
                no_lookups,
                |(mut multiplicities, mut first_segments), (i, (segment, _))| {
                    for (&limb, &multiplicity) in &segment.cascade_table_lookup_multiplicities {
                        let limb = usize::from(limb);
                        multiplicities[limb] += multiplicity;
                        first_segments[limb] = first_segments[limb].min(i);
                    }
                    (multiplicities, first_segments)
                },
            )
            .reduce_with(
                |(mut multiplicities, mut first_segments), (other_m, other_f)| {
                    for (total, multiplicity) in multiplicities.iter_mut().zip(other_m) {
                        *total += multiplicity;
                    }
                    for (first, other_first) in first_segments.iter_mut().zip(other_f) {
                        *first = (*first).min(other_first);
                    }
                    (multiplicities, first_segments)
                },
            )
            .unwrap_or_else(no_lookups);
        let mut segments_with_new_limbs = first_segments
            .iter()
            .enumerate()
            .filter(|&(limb, &first)| {
                let limb = limb as u16;
                first != usize::MAX && !self.cascade_table_lookup_multiplicities.contains_key(&limb)
            })
            .map(|(_, &first)| first)
            .collect::<Vec<_>>();
        segments_with_new_limbs.sort_unstable();
        segments_with_new_limbs.dedup();
        for i in segments_with_new_limbs {
            for &limb in segments[i].0.cascade_table_lookup_multiplicities.keys() {
                // few of a later segment's limbs are new
                if first_segments[usize::from(limb)] != i {
                    continue;
                }
                if let Vacant(entry) = self.cascade_table_lookup_multiplicities.entry(limb) {
                    entry.insert(0);
                    self.increase_lookup_table_multiplicities_for_limb(limb);
                }
            }
        }
        for (&limb, total) in &mut self.cascade_table_lookup_multiplicities {
            *total += multiplicities[usize::from(limb)];
        }

        for (segment, rows) in segments {
            assert!(rows.processor.is_empty());

            let multiplicities = self.instruction_multiplicities.iter_mut();
            for (total, multiplicity) in multiplicities.zip(segment.instruction_multiplicities) {
                *total += multiplicity;
            }

            // The order of the entries is that of their first occurrence.
            for (u32_entry, multiplicity) in segment.u32_entries {
                *self.u32_entries.entry(u32_entry).or_insert(0) += multiplicity;
            }
        }
        self.append_trace_rows(all_rows);
    }

    /// The height of the [AET](AlgebraicExecutionTrace) after [padding][pad].
    ///
    /// Guaranteed to be a power of two.
    ///
    /// [pad]: table::master_table::MasterMainTable::pad
    pub fn padded_height(&self) -> usize {
        self.height().height.next_power_of_two()
    }

    /// The height of the [AET](AlgebraicExecutionTrace) before [padding][pad].
    /// Corresponds to the height of the longest table.
    ///
    /// [pad]: table::master_table::MasterMainTable::pad
    pub fn height(&self) -> TableHeight {
        TableId::iter()
            .map(|t| TableHeight::new(t, self.height_of_table(t)))
            .max()
            .unwrap()
    }

    pub fn height_of_table(&self, table: TableId) -> usize {
        let hash_table_height = || {
            self.sponge_trace.nrows() + self.hash_trace.nrows() + self.program_hash_trace.nrows()
        };

        match table {
            TableId::Program => Self::padded_program_length(&self.program),
            TableId::Processor => self.processor_trace.nrows(),
            TableId::OpStack => self.op_stack_underflow_trace.nrows(),
            TableId::Ram => self.ram_trace.nrows(),
            TableId::JumpStack => self.processor_trace.nrows(),
            TableId::Hash => hash_table_height(),
            TableId::Cascade => self.cascade_table_lookup_multiplicities.len(),
            TableId::Lookup => Self::LOOKUP_TABLE_HEIGHT,
            TableId::U32 => self.u32_table_height(),
        }
    }

    /// # Panics
    ///
    /// - if the table height exceeds [`u32::MAX`]
    /// - if the table height exceeds [`usize::MAX`]
    fn u32_table_height(&self) -> usize {
        let entry_len = U32TableEntry::table_height_contribution;
        let height = self.u32_entries.keys().map(entry_len).sum::<u32>();
        height.try_into().unwrap()
    }

    fn padded_program_length(program: &Program) -> usize {
        // Padding is at least one 1.
        // Also note that the Program Table's side of the instruction lookup
        // argument requires at least one padding row to account for the
        // processor's “next instruction or argument.” Both of these are
        // captured by the “+ 1” in the following line.
        (program.len_bwords() + 1).next_multiple_of(Tip5::RATE)
    }

    /// Hash the program and record the entire Sponge's trace for program
    /// attestation.
    fn fill_program_hash_trace(&mut self) {
        let padded_program = Self::hash_input_pad_program(&self.program);
        let mut program_sponge = Tip5::init();
        let mut cascade_entry_indices = CascadeEntryIndexCache::new();
        for chunk_to_absorb in padded_program.chunks(Tip5::RATE) {
            program_sponge.state[..Tip5::RATE]
                .iter_mut()
                .zip_eq(chunk_to_absorb)
                .for_each(|(sponge_state_elem, &absorb_elem)| *sponge_state_elem = absorb_elem);
            let hash_trace = program_sponge.trace();
            let trace_addendum = table::hash::trace_to_table_rows(hash_trace);

            self.increase_lookup_multiplicities(hash_trace, &mut cascade_entry_indices);
            self.program_hash_trace
                .append(ROW_AXIS, trace_addendum.view())
                .expect("shapes must be identical");
        }

        let instruction_column_index = CI.main_index();
        let mut instruction_column = self.program_hash_trace.column_mut(instruction_column_index);
        instruction_column.fill(Instruction::Hash.opcode_b());

        // consistency check
        let program_digest = program_sponge.state[..Digest::LEN].try_into().unwrap();
        let program_digest = Digest::new(program_digest);
        let expected_digest = self.program.hash();
        assert_eq!(expected_digest, program_digest);
    }

    fn hash_input_pad_program(program: &Program) -> Vec<BFieldElement> {
        let padded_program_length = Self::padded_program_length(program);

        // padding is one 1, then as many zeros as necessary: [1, 0, 0, …]
        let program_iter = program.to_bwords().into_iter();
        let one = bfe_array![1];
        let zeros = bfe_array![0; tip5::RATE];
        program_iter
            .chain(one)
            .chain(zeros)
            .take(padded_program_length)
            .collect()
    }

    pub(crate) fn record_state(&mut self, state: &VMState) -> Result<(), InstructionError> {
        self.record_instruction_lookup(state.instruction_pointer)?;
        append_rows(&mut self.processor_trace, &state.processor_row());
        Ok(())
    }

    /// Like [`Self::record_state`], except that the trace's new rows go to
    /// `rows`. They become part of the trace through
    /// [`Self::append_trace_rows`].
    pub(crate) fn record_state_into(
        &mut self,
        state: &VMState,
        rows: &mut TraceRows,
    ) -> Result<(), InstructionError> {
        self.record_instruction_lookup(state.instruction_pointer)?;
        rows.processor.extend_from_slice(&state.processor_row());
        Ok(())
    }

    /// Append the given rows to the trace's tables.
    ///
    /// Appending rows to a table takes a while. Whoever records many states
    /// and co-processor calls, and is not interested in the trace before all
    /// of them are recorded, collects all the rows first.
    pub(crate) fn append_trace_rows(&mut self, rows: TraceRows) {
        let TraceRows {
            processor,
            op_stack,
            ram,
            hash,
            sponge,
        } = rows;
        let hash = HashTableSegment::rows(&hash);
        let sponge = HashTableSegment::rows(&sponge);
        for (trace, rows) in [
            (&mut self.processor_trace, processor),
            (&mut self.op_stack_underflow_trace, op_stack),
            (&mut self.ram_trace, ram),
            (&mut self.hash_trace, hash),
            (&mut self.sponge_trace, sponge),
        ] {
            let num_columns = trace.ncols();
            if rows.is_empty() {
                continue;
            }
            if trace.is_empty() {
                // no need to copy anything
                let num_rows = rows.len() / num_columns;
                *trace = Array2::from_shape_vec((num_rows, num_columns), rows)
                    .expect("rows must be complete");
            } else {
                append_rows(trace, &rows);
            }
        }
    }

    pub(crate) fn record_instruction_lookup(
        &mut self,
        instruction_pointer: usize,
    ) -> Result<(), InstructionError> {
        if instruction_pointer >= self.instruction_multiplicities.len() {
            return Err(InstructionPointerOverflow);
        }
        self.instruction_multiplicities[instruction_pointer] += 1;
        Ok(())
    }

    pub(crate) fn record_co_processor_call(
        &mut self,
        co_processor_call: CoProcessorCall,
        cascade_entry_indices: &mut CascadeEntryIndexCache,
    ) {
        let mut rows = TraceRows::default();
        self.record_co_processor_call_into(co_processor_call, cascade_entry_indices, &mut rows);
        self.append_trace_rows(rows);
    }

    /// Like [`Self::record_co_processor_call`], except that the trace's new
    /// rows go to `rows`. They become part of the trace through
    /// [`Self::append_trace_rows`].
    pub(crate) fn record_co_processor_call_into(
        &mut self,
        co_processor_call: CoProcessorCall,
        cascade_entry_indices: &mut CascadeEntryIndexCache,
        rows: &mut TraceRows,
    ) {
        match co_processor_call {
            CoProcessorCall::Tip5Trace(Instruction::Hash, trace) => {
                self.increase_lookup_multiplicities(*trace, cascade_entry_indices);
                let instruction = Instruction::Hash;
                let trace = *trace;
                rows.hash.push(HashTableSegment { instruction, trace });
            }
            CoProcessorCall::SpongeStateReset => {
                rows.sponge.push(HashTableSegment::initial_sponge_state());
            }
            CoProcessorCall::Tip5Trace(instruction, trace) => {
                assert!(matches!(
                    instruction,
                    Instruction::SpongeAbsorb | Instruction::SpongeSqueeze
                ));
                self.increase_lookup_multiplicities(*trace, cascade_entry_indices);
                let trace = *trace;
                rows.sponge.push(HashTableSegment { instruction, trace });
            }
            CoProcessorCall::U32(u32_entry) => self.record_u32_table_entry(u32_entry),
            CoProcessorCall::OpStack(op_stack_entry) => {
                rows.op_stack
                    .extend_from_slice(&op_stack_entry.main_table_row());
            }
            CoProcessorCall::Ram(ram_call) => rows.ram.extend_from_slice(&ram_call.table_row()),
        }
    }

    /// Given a trace of the hash function's permutation, determines how often
    /// each entry in the
    /// - cascade table was looked up, and
    /// - lookup table was looked up;
    ///
    /// and increases the multiplicities accordingly
    fn increase_lookup_multiplicities(
        &mut self,
        trace: PermutationTrace,
        cascade_entry_indices: &mut CascadeEntryIndexCache,
    ) {
        // The last row in the trace is the permutation's result: no lookups are
        // performed for it.
        let rows_for_which_lookups_are_performed = trace.iter().dropping_back(1);
        for row in rows_for_which_lookups_are_performed {
            self.increase_lookup_multiplicities_for_row(row, cascade_entry_indices);
        }
    }

    /// Given one row of the hash function's permutation trace, increase the
    /// multiplicities of the relevant entries in the cascade table and/or
    /// the lookup table.
    fn increase_lookup_multiplicities_for_row(
        &mut self,
        row: &[BFieldElement; tip5::STATE_SIZE],
        cascade_entry_indices: &mut CascadeEntryIndexCache,
    ) {
        for &state_element in &row[0..tip5::NUM_SPLIT_AND_LOOKUP] {
            self.increase_lookup_multiplicities_for_state_element(
                state_element,
                cascade_entry_indices,
            );
        }
    }

    /// Given one state element, increase the multiplicities of the
    /// corresponding entries in the cascade table and/or the lookup table.
    fn increase_lookup_multiplicities_for_state_element(
        &mut self,
        state_element: BFieldElement,
        cascade_entry_indices: &mut CascadeEntryIndexCache,
    ) {
        for limb in table::hash::base_field_element_into_16_bit_limbs(state_element) {
            let cached_index = cascade_entry_indices.indices[usize::from(limb)] as usize;
            if let Some((&limb_at_index, multiplicity)) = self
                .cascade_table_lookup_multiplicities
                .get_index_mut(cached_index)
                && limb_at_index == limb
            {
                *multiplicity += 1;
                continue;
            }

            match self.cascade_table_lookup_multiplicities.entry(limb) {
                Occupied(mut cascade_table_entry) => {
                    let index = cascade_table_entry.index();
                    *cascade_table_entry.get_mut() += 1;
                    cascade_entry_indices.indices[usize::from(limb)] = index as u32;
                }
                Vacant(cascade_table_entry) => {
                    let index = cascade_table_entry.index();
                    cascade_table_entry.insert(1);
                    cascade_entry_indices.indices[usize::from(limb)] = index as u32;
                    self.increase_lookup_table_multiplicities_for_limb(limb);
                }
            }
        }
    }

    /// Given one 16-bit limb, increase the multiplicities of the corresponding
    /// entries in the lookup table.
    fn increase_lookup_table_multiplicities_for_limb(&mut self, limb: u16) {
        let limb_lo = limb & 0xff;
        let limb_hi = (limb >> 8) & 0xff;
        self.lookup_table_lookup_multiplicities[limb_lo as usize] += 1;
        self.lookup_table_lookup_multiplicities[limb_hi as usize] += 1;
    }

    fn record_u32_table_entry(&mut self, u32_entry: U32TableEntry) {
        self.u32_entries.entry(u32_entry).or_insert(0).add_assign(1)
    }
}

/// The concatenation of one slice per item, copied in parallel.
fn concat_in_parallel<I: Sync, T: Copy + Send + Sync>(
    items: &[I],
    part: impl Fn(&I) -> &[T] + Sync,
) -> Vec<T> {
    let len = items.iter().map(|item| part(item).len()).sum();
    let mut concatenation = Vec::with_capacity(len);

    let mut destinations = Vec::with_capacity(items.len());
    let mut remaining = &mut concatenation.spare_capacity_mut()[..len];
    for item in items {
        let (destination, rest) = remaining.split_at_mut(part(item).len());
        destinations.push(destination);
        remaining = rest;
    }
    items
        .par_iter()
        .zip(destinations)
        .for_each(|(item, destination)| {
            for (element, &value) in destination.iter_mut().zip(part(item)) {
                element.write(value);
            }
        });

    // SAFETY: Every part was copied entirely, and the parts make up all of
    // the concatenation.
    unsafe { concatenation.set_len(len) };
    concatenation
}

/// Append rows, given as their elements in row-major order, to a trace.
///
/// A trace grows by a few rows per executed instruction. Appending the rows'
/// elements to the vector that backs the trace is considerably faster than
/// what [`Array2::append`] and [`Array2::push_row`] do for general arrays.
fn append_rows(trace: &mut Array2<BFieldElement>, rows: &[BFieldElement]) {
    let num_columns = trace.ncols();
    debug_assert!(num_columns > 0);
    debug_assert!(rows.len().is_multiple_of(num_columns));
    if !trace.is_standard_layout() {
        let rows = ArrayView2::from_shape((rows.len() / num_columns, num_columns), rows);
        trace.append(ROW_AXIS, rows.unwrap()).unwrap();
        return;
    }

    let num_rows = trace.nrows() + rows.len() / num_columns;
    let (mut elements, offset) = std::mem::take(trace).into_raw_vec_and_offset();
    // A trace that only ever grows row by row owns exactly its elements.
    debug_assert!(offset.is_none_or(|offset| offset == 0));
    elements.extend_from_slice(rows);
    *trace = Array2::from_shape_vec((num_rows, num_columns), elements)
        .expect("a trace must own exactly its elements");
}

impl TableHeight {
    fn new(table: TableId, height: usize) -> Self {
        Self { table, height }
    }
}

impl PartialOrd for TableHeight {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TableHeight {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.height.cmp(&other.height)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use assert2::assert;
    use isa::triton_asm;
    use isa::triton_program;

    use super::*;
    use crate::prelude::*;
    use crate::tests::test;

    #[macro_rules_attr::apply(test)]
    fn pad_program_requiring_no_padding_zeros() {
        let eight_nops = triton_asm![nop; 8];
        let program = triton_program!({&eight_nops} halt);
        let padded_program = AlgebraicExecutionTrace::hash_input_pad_program(&program);

        let expected = [program.to_bwords(), bfe_vec![1]].concat();
        assert!(expected == padded_program);
    }

    #[macro_rules_attr::apply(test)]
    fn height_of_any_table_can_be_computed() {
        let program = triton_program!(halt);
        let (aet, _) =
            VM::trace_execution(program, PublicInput::default(), NonDeterminism::default())
                .unwrap();

        let _ = aet.height();
        for table in TableId::iter() {
            let _ = aet.height_of_table(table);
        }
    }
}
