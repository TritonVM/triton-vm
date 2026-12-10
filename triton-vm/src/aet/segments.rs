//! Recording an execution of Triton VM in segments, on many threads.
//!
//! Whoever [runs the machine][in_segments] cuts its execution into segments.
//! For every segment, a [`SegmentRecorder`] is the [`Environment`] of a
//! machine that repeats the segment, and records it. The rows of the tables
//! that grow as instructions are executed go straight to where they belong
//! in the [`TableRows`], the rest is kept as [`SegmentLookups`]. In the
//! end, an [`AlgebraicExecutionTrace`](super::AlgebraicExecutionTrace)
//! [takes it all][merge].
//!
//! [in_segments]: crate::vm::VM::trace_execution_of_state_in_segments
//! [merge]: super::AlgebraicExecutionTrace::merge_segments

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::hash::Hasher;
use std::mem::MaybeUninit;
use std::sync::Mutex;

use air::table_column::HashMainColumn::CI;
use air::table_column::MasterMainColumn;
use indexmap::IndexMap;
use isa::instruction::Instruction;
use num_traits::ConstZero;
use rayon::prelude::*;
use twenty_first::prelude::*;

use super::HASH_WIDTH;
use super::OP_STACK_WIDTH;
use super::PROCESSOR_WIDTH;
use super::RAM_WIDTH;
use crate::table;
use crate::table::op_stack::OpStackTableEntry;
use crate::table::ram::RamTableCall;
use crate::table::u32::U32TableEntry;
use crate::vm::Environment;

/// The number of tables that grow as instructions are executed, where the
/// rows of the Hash Table that are due to hashing and those that are due to
/// the Sponge count as tables of their own.
const NUM_TABLES: usize = 5;

/// The number of rows of every table that grows as instructions are
/// executed.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct TraceLen {
    pub processor: usize,
    pub op_stack: usize,
    pub ram: usize,

    /// The number of rows of the Hash Table that are due to hashing.
    pub hash: usize,

    /// The number of rows of the Hash Table that are due to the Sponge.
    pub sponge: usize,
}

impl TraceLen {
    /// The number of elements of every table.
    fn num_elements(self) -> [usize; NUM_TABLES] {
        [
            self.processor * PROCESSOR_WIDTH,
            self.op_stack * OP_STACK_WIDTH,
            self.ram * RAM_WIDTH,
            self.hash * HASH_WIDTH,
            self.sponge * HASH_WIDTH,
        ]
    }
}

/// The rows, in row-major order, of the tables that grow as instructions are
/// executed, for an execution that is recorded when the lengths of the
/// tables are already known: the tables can be filled from many threads at
/// once, and no row is ever moved.
#[derive(Debug)]
pub(crate) struct TableRows {
    len: TraceLen,
    pub processor: Vec<BFieldElement>,
    pub op_stack: Vec<BFieldElement>,
    pub ram: Vec<BFieldElement>,
    pub hash: Vec<BFieldElement>,
    pub sponge: Vec<BFieldElement>,
}

impl TableRows {
    /// Room for tables of the given lengths. No row has been written.
    pub fn new(len: TraceLen) -> Self {
        let [processor, op_stack, ram, hash, sponge] = len.num_elements().map(Vec::with_capacity);

        Self {
            len,
            processor,
            op_stack,
            ram,
            hash,
            sponge,
        }
    }

    /// The rows of consecutive segments of the execution. A segment starts
    /// where the previous one ends; `ends` are the lengths of the tables at
    /// the segments' ends, the last of which must be the end of the
    /// execution.
    pub fn segments(&mut self, ends: impl IntoIterator<Item = TraceLen>) -> Vec<SegmentRows<'_>> {
        let num_elements = self.len.num_elements();
        let tables = [
            &mut self.processor,
            &mut self.op_stack,
            &mut self.ram,
            &mut self.hash,
            &mut self.sponge,
        ];
        let mut table = 0;
        let mut tables = tables.map(|rows| {
            let rows = &mut rows.spare_capacity_mut()[..num_elements[table]];
            table += 1;
            rows
        });

        let mut segments = vec![];
        let mut start = [0; NUM_TABLES];
        for end in ends {
            let end = end.num_elements();
            let mut table = 0;
            let rows = tables.each_mut().map(|rows| {
                let num_elements = end[table].checked_sub(start[table]);
                let num_elements = num_elements.expect("no segment must end before it starts");
                let rows = rows.split_off_mut(..num_elements);
                table += 1;
                RowWriter {
                    rows: rows.expect("no segment must end after the execution"),
                }
            });
            segments.push(SegmentRows { rows });
            start = end;
        }
        assert_eq!(
            num_elements, start,
            "the last segment must end with the execution"
        );

        segments
    }

    /// The tables with all their rows.
    ///
    /// # Safety
    ///
    /// Every row of every [segment](Self::segments) must have been written,
    /// which is the case if every segment's [`SegmentRecorder`] has
    /// [finished](SegmentRecorder::finish).
    pub unsafe fn assume_init(mut self) -> Self {
        let [processor, op_stack, ram, hash, sponge] = self.len.num_elements();

        // SAFETY: The segments' rows are all rows, and they were written.
        unsafe {
            self.processor.set_len(processor);
            self.op_stack.set_len(op_stack);
            self.ram.set_len(ram);
            self.hash.set_len(hash);
            self.sponge.set_len(sponge);
        }
        self
    }
}

/// The rows of a segment of an execution, to be written by a
/// [`SegmentRecorder`].
pub(crate) struct SegmentRows<'a> {
    rows: [RowWriter<'a>; NUM_TABLES],
}

/// Writes the rows of a part of a table one after the other.
struct RowWriter<'a> {
    /// The elements of the rows that are yet to be written.
    rows: &'a mut [MaybeUninit<BFieldElement>],
}

impl RowWriter<'_> {
    /// Write the next row, or rows.
    #[inline]
    fn write(&mut self, row: &[BFieldElement]) {
        let rows = self.rows.split_off_mut(..row.len());
        let rows = rows.expect("the segment must not have more rows than the first time around");
        for (element, &value) in rows.iter_mut().zip(row) {
            element.write(value);
        }
    }
}

/// How often every 16-bit limb was looked up in the Cascade Table by the
/// permutations of an execution that is recorded by many threads at once.
///
/// A thread counts the lookups of the permutations it records in a counter
/// of its own. There are as many counters as threads were recording at the
/// same time, no matter how many segments the execution has.
#[derive(Debug, Default)]
pub(crate) struct LimbMultiplicities {
    counters: Mutex<Vec<Vec<u64>>>,
}

impl LimbMultiplicities {
    pub const NUM_LIMBS: usize = 1 << u16::BITS;

    /// A counter that no one else is using.
    fn counter(&self) -> Vec<u64> {
        let counter = self.counters.lock().unwrap().pop();
        counter.unwrap_or_else(|| vec![0; Self::NUM_LIMBS])
    }

    fn put_back(&self, counter: Vec<u64>) {
        self.counters.lock().unwrap().push(counter);
    }

    /// The multiplicity of every limb, if there were any lookups at all. If
    /// `is_parallel` is set, the work is spread over many threads.
    pub fn total(self, is_parallel: bool) -> Option<Vec<u64>> {
        /// The number of limbs whose multiplicities are summed in one go.
        const CHUNK_LEN: usize = 1 << 10;

        let mut counters = self.counters.into_inner().unwrap();
        let mut total = counters.pop()?;
        if counters.is_empty() {
            return Some(total);
        }

        let add_chunk = |(chunk, total): (usize, &mut [u64])| {
            let first_limb = chunk * CHUNK_LEN;
            for counter in &counters {
                for (sum, multiplicity) in total.iter_mut().zip(&counter[first_limb..]) {
                    *sum += multiplicity;
                }
            }
        };
        match is_parallel {
            true => total
                .par_chunks_mut(CHUNK_LEN)
                .enumerate()
                .for_each(add_chunk),
            false => total.chunks_mut(CHUNK_LEN).enumerate().for_each(add_chunk),
        }

        Some(total)
    }
}

/// The entries of the U32 Table that are due to a part of an execution, in
/// the order of their first occurrence, and how often they occur.
///
/// Unlike the map of all entries in an
/// [`AlgebraicExecutionTrace`](super::AlgebraicExecutionTrace), these maps
/// are short-lived, and no one else gets to see them. Their hash function is
/// a cheap one.
pub(crate) type U32Entries = IndexMap<U32TableEntry, u64, BuildHasherDefault<CheapHasher>>;

/// Mixes whatever it gets with a rotation and a multiplication per word,
/// which is enough to tell apart the entries of the U32 Table.
#[derive(Debug, Default, Copy, Clone)]
pub(crate) struct CheapHasher {
    hash: u64,
}

impl Hasher for CheapHasher {
    fn finish(&self) -> u64 {
        // the multiplication leaves the low bits weak
        self.hash.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(size_of::<u64>()) {
            let mut word = [0; size_of::<u64>()];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const MULTIPLIER: u64 = 0xf135_7aea_2e62_a9c5;

        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(MULTIPLIER);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// What a segment of an execution asked of the co-processors whose tables do
/// not grow with every call; see [`SegmentRecorder`].
#[derive(Debug)]
pub(crate) struct SegmentLookups {
    pub u32_entries: U32Entries,

    /// The 16-bit limbs that the segment's permutations looked up in the
    /// Cascade Table, in the order of their first lookup.
    pub limbs: Vec<u16>,
}

/// The [`Environment`] of a machine that repeats a segment of an execution
/// in order to record it. The start and the end of the segment, the length
/// of the trace at both points, and the words the machine reads from RAM in
/// between are known from the first time around.
///
/// The recorder writes all rows to where they belong. It needs to be
/// [told](Self::record_processor_row) the rows of the Processor Table.
pub(crate) struct SegmentRecorder<'a> {
    /// The words the machine reads from RAM, in order.
    words_read: &'a [BFieldElement],
    num_words_read: usize,

    rows: SegmentRows<'a>,
    u32_entries: U32Entries,

    all_limb_multiplicities: &'a LimbMultiplicities,

    /// Counts the segment's lookups, among others. There is none until the
    /// segment's first permutation.
    limb_multiplicities: Option<Vec<u64>>,

    /// One bit per 16-bit limb: whether the segment has looked it up.
    is_limb_looked_up: Vec<u64>,

    /// See [`SegmentLookups::limbs`].
    limbs: Vec<u16>,
}

impl<'a> SegmentRecorder<'a> {
    const PROCESSOR: usize = 0;
    const OP_STACK: usize = 1;
    const RAM: usize = 2;
    const HASH: usize = 3;
    const SPONGE: usize = 4;

    pub fn new(
        rows: SegmentRows<'a>,
        words_read: &'a [BFieldElement],
        all_limb_multiplicities: &'a LimbMultiplicities,
    ) -> Self {
        Self {
            words_read,
            num_words_read: 0,
            rows,
            u32_entries: U32Entries::default(),
            all_limb_multiplicities,
            limb_multiplicities: None,
            is_limb_looked_up: vec![],
            limbs: vec![],
        }
    }

    /// One of the words that the machine's next instruction reads from RAM:
    /// the one it reads after as many other words as the given index says.
    #[inline]
    pub fn word_about_to_be_read(&self, index: usize) -> BFieldElement {
        self.words_read[self.num_words_read + index]
    }

    /// Record the state of the processor before its next step.
    #[inline]
    pub fn record_processor_row(&mut self, row: &[BFieldElement; PROCESSOR_WIDTH]) {
        self.rows.rows[Self::PROCESSOR].write(row);
    }

    /// To be called when the machine has taken all steps of the segment.
    ///
    /// # Panics
    ///
    /// Panics if the tables have fewer rows than the first time around.
    pub fn finish(self) -> SegmentLookups {
        let has_written_all_rows = self.rows.rows.iter().all(|table| table.rows.is_empty());
        assert!(has_written_all_rows, "the execution must be reproducible");
        assert_eq!(self.words_read.len(), self.num_words_read);

        if let Some(limb_multiplicities) = self.limb_multiplicities {
            self.all_limb_multiplicities.put_back(limb_multiplicities);
        }

        SegmentLookups {
            u32_entries: self.u32_entries,
            limbs: self.limbs,
        }
    }

    /// Account for the lookups of a permutation with the given trace.
    fn count_lookups(&mut self, trace: &[[BFieldElement; tip5::STATE_SIZE]]) {
        const BITS: usize = u64::BITS as usize;

        let multiplicities = self.limb_multiplicities.get_or_insert_with(|| {
            self.is_limb_looked_up = vec![0; LimbMultiplicities::NUM_LIMBS / BITS];
            self.all_limb_multiplicities.counter()
        });

        // The last row in the trace is the permutation's result: no lookups
        // are performed for it.
        for row in &trace[..tip5::NUM_ROUNDS] {
            for &state_element in &row[..tip5::NUM_SPLIT_AND_LOOKUP] {
                for limb in table::hash::base_field_element_into_16_bit_limbs(state_element) {
                    multiplicities[usize::from(limb)] += 1;

                    let is_looked_up = &mut self.is_limb_looked_up[usize::from(limb) / BITS];
                    let limb_bit = 1 << (usize::from(limb) % BITS);
                    if *is_looked_up & limb_bit == 0 {
                        *is_looked_up |= limb_bit;
                        self.limbs.push(limb);
                    }
                }
            }
        }
    }
}

impl Environment for SegmentRecorder<'_> {
    #[inline]
    fn read_ram(
        &mut self,
        _: &HashMap<BFieldElement, BFieldElement>,
        clk: u32,
        ram_pointer: BFieldElement,
    ) -> BFieldElement {
        let ram_value = self.words_read[self.num_words_read];
        self.num_words_read += 1;

        let call = RamTableCall {
            clk,
            ram_pointer,
            ram_value,
            is_write: false,
        };
        self.rows.rows[Self::RAM].write(&call.table_row());

        ram_value
    }

    #[inline]
    fn write_ram(
        &mut self,
        _: &mut HashMap<BFieldElement, BFieldElement>,
        clk: u32,
        ram_pointer: BFieldElement,
        ram_value: BFieldElement,
    ) {
        let call = RamTableCall {
            clk,
            ram_pointer,
            ram_value,
            is_write: true,
        };
        self.rows.rows[Self::RAM].write(&call.table_row());
    }

    fn permute(&mut self, instruction: Instruction, tip5: &mut Tip5) {
        let trace = tip5.trace();
        self.count_lookups(&trace);

        let mut rows = [BFieldElement::ZERO; table::hash::TRACE_TABLE_ROWS_LEN];
        table::hash::fill_table_rows_using_trace(&mut rows, trace);
        for row in rows.chunks_exact_mut(HASH_WIDTH) {
            row[CI.main_index()] = instruction.opcode_b();
        }
        match instruction {
            Instruction::Hash => self.rows.rows[Self::HASH].write(&rows),
            Instruction::SpongeAbsorb | Instruction::SpongeSqueeze => {
                self.rows.rows[Self::SPONGE].write(&rows);
            }
            _ => unreachable!("instruction {instruction} does not permute"),
        }
    }

    fn reset_sponge(&mut self) {
        let round_number = 0;
        let mut row = table::hash::trace_row_to_table_row(Tip5::init().state, round_number);
        row[CI.main_index()] = Instruction::SpongeInit.opcode_b();
        self.rows.rows[Self::SPONGE].write(row.as_slice().unwrap());
    }

    #[inline]
    fn call_u32(&mut self, entry: impl FnOnce() -> U32TableEntry) {
        *self.u32_entries.entry(entry()).or_insert(0) += 1;
    }

    #[inline]
    fn change_op_stack_height(&mut self, clk: u32, stack: &[BFieldElement], previous_len: usize) {
        OpStackTableEntry::for_height_change(clk, stack, previous_len, |entry| {
            self.rows.rows[Self::OP_STACK].write(&entry.main_table_row());
        });
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::tests::test;

    #[macro_rules_attr::apply(test)]
    fn cheap_hasher_hashes_bytes_like_the_words_they_spell() {
        let words = [1_u64, 2, u64::MAX];
        let bytes = words.map(u64::to_le_bytes).concat();

        let mut word_hasher = CheapHasher::default();
        for word in words {
            word_hasher.write_u64(word);
        }
        let mut byte_hasher = CheapHasher::default();
        byte_hasher.write(&bytes);
        assert_eq!(word_hasher.finish(), byte_hasher.finish());

        // an incomplete last word is padded with zeros
        let mut short_hasher = CheapHasher::default();
        short_hasher.write(&[1, 0, 0]);
        let mut word_hasher = CheapHasher::default();
        word_hasher.write_u64(1);
        assert_eq!(word_hasher.finish(), short_hasher.finish());
    }
}
