use std::cmp::Ordering;

use air::challenge_id::ChallengeId;
use air::cross_table_argument::CrossTableArg;
use air::cross_table_argument::LookupArg;
use air::cross_table_argument::PermArg;
use air::table::TableId;
use air::table::op_stack::OpStackTable;
use air::table::op_stack::PADDING_VALUE;
use air::table_column::MasterAuxColumn;
use air::table_column::MasterMainColumn;
use air::table_column::OpStackAuxColumn;
use arbitrary::Arbitrary;
use isa::op_stack::OpStackElement;
use isa::op_stack::UnderflowIO;
use itertools::Itertools;
use ndarray::parallel::prelude::*;
use ndarray::prelude::*;
use num_traits::ConstOne;
use rayon::prelude::*;
use strum::EnumCount;
use strum::IntoEnumIterator;
use twenty_first::prelude::*;

use crate::aet::AlgebraicExecutionTrace;
use crate::challenges::Challenges;
use crate::ndarray_helper::contiguous_column_slices;
use crate::ndarray_helper::horizontal_multi_slice_mut;
use crate::ndarray_helper::par_fill_rows;
use crate::ndarray_helper::par_sort_rows_into;
use crate::profiler::profiler;
use crate::table::TraceTable;
use crate::table::bfe_from_len;
use crate::table::bfe_from_u32;
use crate::table::running_arguments::par_log_derivative_into;
use crate::table::running_arguments::par_running_product_into;
use crate::table::running_arguments::with_contiguous_column;

type MainColumn = <OpStackTable as air::AIR>::MainColumn;
type AuxColumn = <OpStackTable as air::AIR>::AuxColumn;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Arbitrary)]
pub struct OpStackTableEntry {
    pub clk: u32,
    pub op_stack_pointer: BFieldElement,
    pub underflow_io: UnderflowIO,
}

impl OpStackTableEntry {
    pub fn new(clk: u32, op_stack_pointer: BFieldElement, underflow_io: UnderflowIO) -> Self {
        Self {
            clk,
            op_stack_pointer,
            underflow_io,
        }
    }

    pub fn shrinks_stack(&self) -> bool {
        self.underflow_io.shrinks_stack()
    }

    pub fn grows_stack(&self) -> bool {
        self.underflow_io.grows_stack()
    }

    pub fn from_underflow_io_sequence(
        clk: u32,
        op_stack_pointer_after_sequence_execution: BFieldElement,
        mut underflow_io_sequence: Vec<UnderflowIO>,
    ) -> Vec<Self> {
        UnderflowIO::canonicalize_sequence(&mut underflow_io_sequence);
        assert!(UnderflowIO::is_uniform_sequence(&underflow_io_sequence));

        let sequence_length: BFieldElement =
            u32::try_from(underflow_io_sequence.len()).unwrap().into();
        let mut op_stack_pointer = match UnderflowIO::is_writing_sequence(&underflow_io_sequence) {
            true => op_stack_pointer_after_sequence_execution - sequence_length,
            false => op_stack_pointer_after_sequence_execution + sequence_length,
        };
        let mut op_stack_table_entries = vec![];
        for underflow_io in underflow_io_sequence {
            if underflow_io.shrinks_stack() {
                op_stack_pointer.decrement();
            }
            let op_stack_table_entry = Self::new(clk, op_stack_pointer, underflow_io);
            op_stack_table_entries.push(op_stack_table_entry);
            if underflow_io.grows_stack() {
                op_stack_pointer.increment();
            }
        }
        op_stack_table_entries
    }

    /// The entries for an instruction that the processor executed in the
    /// given cycle, in the order in which they go into the Op Stack Table.
    /// The stack is the one after the instruction, and `previous_len` is the
    /// length of the stack before it.
    ///
    /// Whatever an instruction does, in the end, the stack has either grown
    /// by some elements, which then are the topmost ones of the underflow
    /// memory, or it has shrunk by some elements, which then are the lowest
    /// ones of the stack's registers: no instruction removes more elements
    /// than the stack has registers.
    #[inline]
    pub(crate) fn for_height_change(
        clk: u32,
        stack: &[BFieldElement],
        previous_len: usize,
        mut entry: impl FnMut(Self),
    ) {
        const NUM_REGISTERS: usize = OpStackElement::COUNT;

        let len = stack.len();
        let mut op_stack_pointer = bfe_from_len(previous_len);
        if len > previous_len {
            for &element in &stack[previous_len - NUM_REGISTERS..len - NUM_REGISTERS] {
                entry(Self::new(
                    clk,
                    op_stack_pointer,
                    UnderflowIO::Write(element),
                ));
                op_stack_pointer.increment();
            }
        } else {
            for &element in stack[len - NUM_REGISTERS..previous_len - NUM_REGISTERS]
                .iter()
                .rev()
            {
                op_stack_pointer.decrement();
                entry(Self::new(clk, op_stack_pointer, UnderflowIO::Read(element)));
            }
        }
    }

    pub fn to_main_table_row(self) -> Array1<BFieldElement> {
        Array1::from(self.main_table_row().to_vec())
    }

    /// Like [`Self::to_main_table_row`], without allocating memory.
    pub(crate) fn main_table_row(self) -> [BFieldElement; MainColumn::COUNT] {
        let shrink_stack_indicator = if self.shrinks_stack() {
            bfe!(1)
        } else {
            bfe!(0)
        };

        let mut row = [bfe!(0); MainColumn::COUNT];
        row[MainColumn::CLK.main_index()] = bfe_from_u32(self.clk);
        row[MainColumn::IB1ShrinkStack.main_index()] = shrink_stack_indicator;
        row[MainColumn::StackPointer.main_index()] = self.op_stack_pointer;
        row[MainColumn::FirstUnderflowElement.main_index()] = self.underflow_io.payload();
        row
    }
}

fn auxiliary_column_running_product_permutation_argument(
    main_table: ArrayView2<BFieldElement>,
    challenges: &Challenges,
    column: &mut [XFieldElement],
) {
    let perm_arg_indeterminate = challenges[ChallengeId::OpStackIndeterminate];

    par_running_product_into(column, PermArg::default_initial(), |row_idx| {
        let row = main_table.row(row_idx);
        (row[MainColumn::IB1ShrinkStack.main_index()] != PADDING_VALUE).then(|| {
            let compressed_row = row[MainColumn::CLK.main_index()]
                * challenges[ChallengeId::OpStackClkWeight]
                + row[MainColumn::IB1ShrinkStack.main_index()]
                    * challenges[ChallengeId::OpStackIb1Weight]
                + row[MainColumn::StackPointer.main_index()]
                    * challenges[ChallengeId::OpStackPointerWeight]
                + row[MainColumn::FirstUnderflowElement.main_index()]
                    * challenges[ChallengeId::OpStackFirstUnderflowElementWeight];
            perm_arg_indeterminate - compressed_row
        })
    });
}

fn auxiliary_column_clock_jump_diff_lookup_log_derivative(
    main_table: ArrayView2<BFieldElement>,
    challenges: &Challenges,
    column: &mut [XFieldElement],
) {
    let cjd_lookup_indeterminate = challenges[ChallengeId::ClockJumpDifferenceLookupIndeterminate];
    let fraction = |row_idx: usize| {
        let previous_row_idx = row_idx.checked_sub(1)?;
        let previous_row = main_table.row(previous_row_idx);
        let current_row = main_table.row(row_idx);

        // The padding section, which is at the end of the table, does not
        // contribute.
        if current_row[MainColumn::IB1ShrinkStack.main_index()] == PADDING_VALUE {
            return None;
        }

        let previous_stack_pointer = previous_row[MainColumn::StackPointer.main_index()];
        let current_stack_pointer = current_row[MainColumn::StackPointer.main_index()];
        (previous_stack_pointer == current_stack_pointer).then(|| {
            let previous_clock = previous_row[MainColumn::CLK.main_index()];
            let current_clock = current_row[MainColumn::CLK.main_index()];
            let clock_jump_difference = current_clock - previous_clock;
            let denominator = cjd_lookup_indeterminate - clock_jump_difference;
            (denominator, XFieldElement::ONE)
        })
    };
    par_log_derivative_into(column, LookupArg::default_initial(), |row_idx| {
        [fraction(row_idx)]
    });
}

impl TraceTable for OpStackTable {
    type FillParam = ();
    type FillReturnInfo = Vec<BFieldElement>;

    fn fill(
        mut op_stack_table: ArrayViewMut2<BFieldElement>,
        aet: &AlgebraicExecutionTrace,
        _: Self::FillParam,
    ) -> Vec<BFieldElement> {
        let mut op_stack_table =
            op_stack_table.slice_mut(s![0..aet.height_of_table(TableId::OpStack), ..]);
        let sort_keys = par_sort_rows_into(
            op_stack_table.view_mut(),
            aet.op_stack_underflow_trace.view(),
            MainColumn::StackPointer.main_index(),
            MainColumn::CLK.main_index(),
        );
        debug_assert!(
            op_stack_table
                .rows()
                .into_iter()
                .tuple_windows()
                .all(|(row_0, row_1)| compare_rows(row_0, row_1) != Ordering::Greater)
        );

        clock_jump_differences(&sort_keys)
    }

    fn pad(mut op_stack_table: ArrayViewMut2<BFieldElement>, op_stack_table_len: usize) {
        let last_row_index = op_stack_table_len.saturating_sub(1);
        let mut padding_row = op_stack_table.row(last_row_index).to_owned();
        padding_row[MainColumn::IB1ShrinkStack.main_index()] = PADDING_VALUE;
        if op_stack_table_len == 0 {
            let first_stack_pointer = u32::try_from(OpStackElement::COUNT).unwrap().into();
            padding_row[MainColumn::StackPointer.main_index()] = first_stack_pointer;
        }

        let padding_rows = op_stack_table_len..op_stack_table.nrows();
        par_fill_rows(
            &mut op_stack_table,
            padding_rows,
            padding_row.as_slice().unwrap(),
        );
    }

    fn extend(
        main_table: ArrayView2<BFieldElement>,
        mut aux_table: ArrayViewMut2<XFieldElement>,
        challenges: &Challenges,
    ) {
        profiler!(start "op stack table");
        assert_eq!(MainColumn::COUNT, main_table.ncols());
        assert_eq!(AuxColumn::COUNT, aux_table.ncols());
        assert_eq!(main_table.nrows(), aux_table.nrows());

        let auxiliary_column_indices = OpStackAuxColumn::iter()
            .map(|column| column.aux_index())
            .collect_vec();
        let auxiliary_column_slices = horizontal_multi_slice_mut(
            aux_table.view_mut(),
            &contiguous_column_slices(&auxiliary_column_indices),
        );
        let extension_functions = [
            auxiliary_column_running_product_permutation_argument,
            auxiliary_column_clock_jump_diff_lookup_log_derivative,
        ];

        extension_functions
            .into_par_iter()
            .zip_eq(auxiliary_column_slices)
            .for_each(|(generator, mut slice)| {
                with_contiguous_column(slice.column_mut(0), |column| {
                    generator(main_table, challenges, column)
                });
            });

        profiler!(stop "op stack table");
    }
}

fn compare_rows(row_0: ArrayView1<BFieldElement>, row_1: ArrayView1<BFieldElement>) -> Ordering {
    let stack_pointer_0 = row_0[MainColumn::StackPointer.main_index()].value();
    let stack_pointer_1 = row_1[MainColumn::StackPointer.main_index()].value();
    let compare_stack_pointers = stack_pointer_0.cmp(&stack_pointer_1);

    let clk_0 = row_0[MainColumn::CLK.main_index()].value();
    let clk_1 = row_1[MainColumn::CLK.main_index()].value();
    let compare_clocks = clk_0.cmp(&clk_1);

    compare_stack_pointers.then(compare_clocks)
}

/// The clock jump differences between consecutive rows with equal stack
/// pointers, given every row's stack pointer and clock. See also
/// [`par_sort_rows_into`].
fn clock_jump_differences(sort_keys: &[[u64; 2]]) -> Vec<BFieldElement> {
    sort_keys
        .par_windows(2)
        .filter(|rows| rows[0][0] == rows[1][0])
        .map(|rows| BFieldElement::new(rows[1][1]) - BFieldElement::new(rows[0][1]))
        .collect()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use assert2::assert;
    use isa::op_stack::OpStackElement;
    use itertools::Itertools;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;

    use super::*;
    use crate::ndarray_helper::ROW_AXIS;
    use crate::tests::proptest;
    use crate::tests::test;

    #[macro_rules_attr::apply(proptest)]
    fn op_stack_table_entry_either_shrinks_stack_or_grows_stack(
        #[strategy(arb())] entry: OpStackTableEntry,
    ) {
        let shrinks_stack = entry.shrinks_stack();
        let grows_stack = entry.grows_stack();
        assert!(shrinks_stack ^ grows_stack);
    }

    /// What an instruction does to the underflow memory can be recorded as
    /// it happens, or be told from how the instruction has changed the
    /// height of the stack. Both must give the same entries.
    #[macro_rules_attr::apply(proptest)]
    fn entries_for_height_change_are_those_of_the_recorded_underflow_io(
        clk: u32,
        #[strategy(vec(arb(), 0..40))] initial_elements: Vec<BFieldElement>,
        #[strategy(vec(arb(), 0..=OpStackElement::COUNT))] pushed_elements: Vec<BFieldElement>,
        #[strategy(0..=#initial_elements.len().min(OpStackElement::COUNT))] num_pops: usize,
    ) {
        let mut op_stack = isa::op_stack::OpStack::new(Digest::default());
        for element in initial_elements {
            op_stack.push(element);
        }

        // An instruction's net effect is to either shrink or grow the stack.
        let previous_len = op_stack.len();
        op_stack.start_recording_underflow_io_sequence();
        if num_pops > 0 {
            for _ in 0..num_pops {
                op_stack.pop().unwrap();
            }
        } else {
            for element in pushed_elements {
                op_stack.push(element);
            }
        }
        let underflow_io = op_stack.stop_recording_underflow_io_sequence();
        let expected_entries =
            OpStackTableEntry::from_underflow_io_sequence(clk, op_stack.pointer(), underflow_io);

        let mut entries = vec![];
        let entry = |entry| entries.push(entry);
        OpStackTableEntry::for_height_change(clk, &op_stack.stack, previous_len, entry);
        prop_assert_eq!(expected_entries, entries);
    }

    #[macro_rules_attr::apply(proptest)]
    fn op_stack_pointer_in_sequence_of_op_stack_table_entries(
        clk: u32,
        #[strategy(OpStackElement::COUNT..1024)] stack_pointer: usize,
        #[strategy(vec(arb(), ..OpStackElement::COUNT))] base_field_elements: Vec<BFieldElement>,
        sequence_of_writes: bool,
    ) {
        let sequence_length = u64::try_from(base_field_elements.len()).unwrap();
        let stack_pointer = u64::try_from(stack_pointer).unwrap();

        let underflow_io_operation = match sequence_of_writes {
            true => UnderflowIO::Write,
            false => UnderflowIO::Read,
        };
        let underflow_io = base_field_elements
            .into_iter()
            .map(underflow_io_operation)
            .collect();

        let op_stack_pointer = stack_pointer.into();
        let entries =
            OpStackTableEntry::from_underflow_io_sequence(clk, op_stack_pointer, underflow_io);
        let op_stack_pointers = entries
            .iter()
            .map(|entry| entry.op_stack_pointer.value())
            .sorted()
            .collect_vec();

        let expected_stack_pointer_range = match sequence_of_writes {
            true => stack_pointer - sequence_length..stack_pointer,
            false => stack_pointer..stack_pointer + sequence_length,
        };
        let expected_op_stack_pointers = expected_stack_pointer_range.collect_vec();
        prop_assert_eq!(expected_op_stack_pointers, op_stack_pointers);
    }

    #[macro_rules_attr::apply(proptest)]
    fn clk_stays_same_in_sequence_of_op_stack_table_entries(
        clk: u32,
        #[strategy(OpStackElement::COUNT..1024)] stack_pointer: usize,
        #[strategy(vec(arb(), ..OpStackElement::COUNT))] base_field_elements: Vec<BFieldElement>,
        sequence_of_writes: bool,
    ) {
        let underflow_io_operation = match sequence_of_writes {
            true => UnderflowIO::Write,
            false => UnderflowIO::Read,
        };
        let underflow_io = base_field_elements
            .into_iter()
            .map(underflow_io_operation)
            .collect();

        let op_stack_pointer = u64::try_from(stack_pointer).unwrap().into();
        let entries =
            OpStackTableEntry::from_underflow_io_sequence(clk, op_stack_pointer, underflow_io);
        let clk_values = entries.iter().map(|entry| entry.clk).collect_vec();
        let all_clk_values_are_clk = clk_values.iter().all(|&c| c == clk);
        prop_assert!(all_clk_values_are_clk);
    }

    /// The original, sequential fill algorithm, kept as a reference.
    fn reference_fill(
        mut op_stack_table: ArrayViewMut2<BFieldElement>,
        aet: &AlgebraicExecutionTrace,
    ) -> Vec<BFieldElement> {
        let sorted_rows = aet
            .op_stack_underflow_trace
            .rows()
            .into_iter()
            .sorted_by(|row_0, row_1| compare_rows(row_0.view(), row_1.view()));
        for (row_index, row) in sorted_rows.enumerate() {
            op_stack_table.row_mut(row_index).assign(&row);
        }

        let mut clock_jump_differences = vec![];
        for consecutive_rows in op_stack_table.axis_windows(ROW_AXIS, 2) {
            let current_row = consecutive_rows.row(0);
            let next_row = consecutive_rows.row(1);
            let current_stack_pointer = current_row[MainColumn::StackPointer.main_index()];
            let next_stack_pointer = next_row[MainColumn::StackPointer.main_index()];
            if current_stack_pointer == next_stack_pointer {
                let current_clk = current_row[MainColumn::CLK.main_index()];
                let next_clk = next_row[MainColumn::CLK.main_index()];
                clock_jump_differences.push(next_clk - current_clk);
            }
        }
        clock_jump_differences
    }

    #[macro_rules_attr::apply(test)]
    fn parallel_fill_agrees_with_reference_fill() {
        let crate::shared_tests::TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = crate::stark::tests::program_executing_every_instruction();
        let (aet, _) =
            crate::vm::VM::trace_execution(program, public_input, non_determinism).unwrap();
        let height = aet.height_of_table(TableId::OpStack);

        let mut table = Array2::zeros((height, MainColumn::COUNT).f());
        let clock_jump_differences = OpStackTable::fill(table.view_mut(), &aet, ());
        let mut reference_table = Array2::zeros((height, MainColumn::COUNT).f());
        let reference_clock_jump_differences = reference_fill(reference_table.view_mut(), &aet);

        assert_eq!(reference_clock_jump_differences, clock_jump_differences);
        assert_eq!(reference_table, table);
    }

    #[macro_rules_attr::apply(proptest)]
    fn compare_rows_with_unequal_stack_pointer_and_equal_clk(
        stack_pointer_0: u64,
        stack_pointer_1: u64,
        clk: u64,
    ) {
        let mut row_0 = Array1::zeros(MainColumn::COUNT);
        row_0[MainColumn::StackPointer.main_index()] = stack_pointer_0.into();
        row_0[MainColumn::CLK.main_index()] = clk.into();

        let mut row_1 = Array1::zeros(MainColumn::COUNT);
        row_1[MainColumn::StackPointer.main_index()] = stack_pointer_1.into();
        row_1[MainColumn::CLK.main_index()] = clk.into();

        let stack_pointer_comparison = stack_pointer_0.cmp(&stack_pointer_1);
        let row_comparison = compare_rows(row_0.view(), row_1.view());

        prop_assert_eq!(stack_pointer_comparison, row_comparison);
    }

    #[macro_rules_attr::apply(proptest)]
    fn compare_rows_with_equal_stack_pointer_and_unequal_clk(
        stack_pointer: u64,
        clk_0: u64,
        clk_1: u64,
    ) {
        let mut row_0 = Array1::zeros(MainColumn::COUNT);
        row_0[MainColumn::StackPointer.main_index()] = stack_pointer.into();
        row_0[MainColumn::CLK.main_index()] = clk_0.into();

        let mut row_1 = Array1::zeros(MainColumn::COUNT);
        row_1[MainColumn::StackPointer.main_index()] = stack_pointer.into();
        row_1[MainColumn::CLK.main_index()] = clk_1.into();

        let clk_comparison = clk_0.cmp(&clk_1);
        let row_comparison = compare_rows(row_0.view(), row_1.view());

        prop_assert_eq!(clk_comparison, row_comparison);
    }
}
