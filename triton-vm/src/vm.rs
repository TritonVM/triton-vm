use std::collections::HashMap;
use std::collections::VecDeque;
use std::fmt::Display;
use std::fmt::Formatter;
use std::fmt::Result as FmtResult;
use std::ops::Deref;
use std::ops::Range;

use air::table::hash::PermutationTrace;
use air::table::processor::NUM_HELPER_VARIABLE_REGISTERS;
use air::table_column::MasterMainColumn;
use air::table_column::ProcessorMainColumn;
use arbitrary::Arbitrary;
use isa::error::AssertionError;
use isa::error::InstructionError;
use isa::error::OpStackError;
use isa::instruction::Instruction;
use isa::op_stack::NumberOfWords;
use isa::op_stack::OpStack;
use isa::op_stack::OpStackElement;
use isa::program::Program;
use itertools::Itertools;
use ndarray::Array1;
use num_traits::ConstOne;
use num_traits::ConstZero;
use num_traits::Zero;
use rayon::prelude::*;
use serde::Deserialize;
use serde::Serialize;
use strum::EnumCount;
use twenty_first::math::x_field_element::EXTENSION_DEGREE;
use twenty_first::prelude::*;
use twenty_first::util_types::sponge;

use crate::aet::AlgebraicExecutionTrace;
use crate::aet::CascadeEntryIndexCache;
use crate::aet::segments::LimbMultiplicities;
use crate::aet::segments::SegmentRecorder;
use crate::aet::segments::TableRows;
use crate::aet::segments::TraceLen;
use crate::error::VMError;
use crate::execution_trace_profiler::ExecutionTraceProfile;
use crate::execution_trace_profiler::ExecutionTraceProfiler;
use crate::profiler::profiler;
use crate::table::bfe_from_len;
use crate::table::bfe_from_u32;
use crate::table::op_stack::OpStackTableEntry;
use crate::table::ram::RamTableCall;
use crate::table::u32::U32TableEntry;
use crate::vm::fast_forward::FastForward;

mod fast_forward;

type VMResult<T> = Result<T, VMError>;
type InstructionResult<T> = Result<T, InstructionError>;

/// The result of something the processor does on the way to its next state.
type StepResult<T> = Result<T, StepError>;

/// An [`InstructionError`] that is not in the way.
///
/// Whether an instruction has failed is checked for every single one of them,
/// and hardly any ever does. The error is large, and so would be the
/// result of every instruction. With the error out of the way, such a
/// result fits in a register.
#[derive(Debug)]
struct StepError(Box<InstructionError>);

impl From<InstructionError> for StepError {
    #[cold]
    fn from(error: InstructionError) -> Self {
        Self(Box::new(error))
    }
}

impl From<OpStackError> for StepError {
    #[cold]
    fn from(error: OpStackError) -> Self {
        InstructionError::OpStackError(error).into()
    }
}

impl From<StepError> for InstructionError {
    fn from(StepError(error): StepError) -> Self {
        *error
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize, Arbitrary)]
pub struct VM;

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize, Arbitrary)]
pub struct VMState {
    /// The **program memory** stores the instructions (and their arguments) of
    /// the program currently being executed by Triton VM. It is read-only.
    pub program: Program,

    /// A list of [`BFieldElement`]s the program can read from using instruction
    /// `read_io`.
    pub public_input: VecDeque<BFieldElement>,

    /// A list of [`BFieldElement`]s the program can write to using instruction
    /// `write_io`.
    pub public_output: Vec<BFieldElement>,

    /// A list of [`BFieldElement`]s the program can read from using instruction
    /// `divine`.
    pub secret_individual_tokens: VecDeque<BFieldElement>,

    /// A list of [`Digest`]s the program can use for instruction `merkle_step`.
    pub secret_digests: VecDeque<Digest>,

    /// The read-write **random-access memory** allows Triton VM to store
    /// arbitrary data.
    pub ram: HashMap<BFieldElement, BFieldElement>,

    /// Always empty. Calls to the RAM Table go to the [`Environment`] of the
    /// machine; the field only remains because it is part of the form in
    /// which states are serialized.
    ram_calls: Vec<RamTableCall>,

    /// The **Op-stack memory** stores Triton VM's entire operational stack.
    pub op_stack: OpStack,

    /// The **Jump-stack memory** stores the entire jump stack.
    pub jump_stack: Vec<(BFieldElement, BFieldElement)>,

    /// Number of cycles the program has been running for
    pub cycle_count: u32,

    /// Current instruction's address in program memory
    pub instruction_pointer: usize,

    /// The current state of the one, global [`Sponge`] that can be manipulated
    /// using instructions [`SpongeInit`][init], [`SpongeAbsorb`][absorb],
    /// [`SpongeAbsorbMem`][absorb_mem], and [`SpongeSqueeze`][squeeze].
    /// Instruction [`SpongeInit`][init] resets the Sponge.
    ///
    /// Note that this is the _full_ state, including capacity. The capacity
    /// should never be exposed outside the VM.
    ///
    /// [init]: Instruction::SpongeInit
    /// [absorb]: Instruction::SpongeAbsorb
    /// [absorb_mem]: Instruction::SpongeAbsorbMem
    /// [squeeze]: Instruction::SpongeSqueeze
    pub sponge: Option<Tip5>,

    /// Indicates whether the terminating instruction `halt` has been executed.
    pub halting: bool,
}

/// A call from the main processor to one of the coprocessors, including the
/// trace for that coprocessor or enough information to deduce the trace.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum CoProcessorCall {
    SpongeStateReset,

    /// Trace of the state registers for hash coprocessor table when executing
    /// instruction `hash` or one of the Sponge instructions `sponge_absorb`,
    /// `sponge_absorb_mem`, and `sponge_squeeze`.
    ///
    /// One row per round in the Tip5 permutation.
    Tip5Trace(Instruction, Box<PermutationTrace>),

    U32(U32TableEntry),

    OpStack(OpStackTableEntry),

    Ram(RamTableCall),
}

impl VM {
    /// The number of steps that are recorded in one go when the execution of
    /// a program is traced; see [`Self::trace_execution_of_state_in_segments`].
    /// Recording a lot fewer steps is not worth a thread's while.
    const SEGMENT_LEN: usize = 1 << 12;

    /// Many more segments than threads make for an even load.
    const MAX_NUM_SEGMENTS: usize = 1 << 10;

    /// Hashing a program that is shorter than this takes less time than
    /// getting another thread to do it.
    const MIN_PARALLEL_PROGRAM_LEN: usize = 1 << 11;

    /// Run Triton VM on the [`Program`] with the given public input and
    /// non-determinism. If an error is encountered, the returned
    /// [`VMError`] contains the [`VMState`] at the point of execution
    /// failure.
    ///
    /// See also [`trace_execution`][trace_execution] and [`profile`][profile].
    ///
    /// [trace_execution]: Self::trace_execution
    /// [profile]: Self::profile
    pub fn run(
        program: Program,
        public_input: PublicInput,
        non_determinism: NonDeterminism,
    ) -> VMResult<Vec<BFieldElement>> {
        let mut state = VMState::new(program, public_input, non_determinism);
        let mut fast_forward = FastForward::new(&state.ram);
        if let Err(err) = state.run_in(&mut fast_forward) {
            fast_forward.write_modified_ram_to(&mut state.ram);
            return Err(VMError::new(err.into(), state));
        }

        // no one gets to see the RAM
        Ok(state.public_output)
    }

    /// Trace the execution of a [`Program`]. That is, [`run`][run] the
    /// [`Program`] and additionally record that part of every encountered
    /// state that is necessary for proving correct execution. If execution
    /// succeeds, returns
    /// 1. an [`AlgebraicExecutionTrace`], and
    /// 1. the output of the program.
    ///
    /// See also [`run`][run] and [`profile`][profile].
    ///
    /// [run]: Self::run
    /// [profile]: Self::profile
    pub fn trace_execution(
        program: Program,
        public_input: PublicInput,
        non_determinism: NonDeterminism,
    ) -> VMResult<(AlgebraicExecutionTrace, Vec<BFieldElement>)> {
        profiler!(start "trace execution" ("gen"));
        let state = VMState::new(program, public_input, non_determinism);

        // no one gets to see the RAM
        let restore_ram = false;
        let (aet, terminal_state) = Self::trace_execution_of_state_in_segments(
            state,
            Self::SEGMENT_LEN,
            Self::MAX_NUM_SEGMENTS,
            restore_ram,
        )?;
        profiler!(stop "trace execution");
        Ok((aet, terminal_state.public_output))
    }

    /// Trace the execution of a [`Program`] from a given [`VMState`]. Consider
    /// using [`trace_execution`][Self::trace_execution], unless you know this
    /// is what you want.
    ///
    /// Returns the [`AlgebraicExecutionTrace`] and the terminal [`VMState`] if
    /// execution succeeds.
    pub fn trace_execution_of_state(
        state: VMState,
    ) -> VMResult<(AlgebraicExecutionTrace, VMState)> {
        let restore_ram = true;
        Self::trace_execution_of_state_in_segments(
            state,
            Self::SEGMENT_LEN,
            Self::MAX_NUM_SEGMENTS,
            restore_ram,
        )
    }

    /// Trace the execution one step after the other, recording every step
    /// the moment it is taken. This is what the trace is by definition.
    #[cfg(test)]
    fn trace_execution_of_state_sequentially(
        mut state: VMState,
    ) -> VMResult<(AlgebraicExecutionTrace, VMState)> {
        let mut aet = AlgebraicExecutionTrace::new(state.program.clone());
        let mut cascade_entry_indices = CascadeEntryIndexCache::new();
        while !state.halting {
            if let Err(err) = aet.record_state(&state) {
                return Err(VMError::new(err, state));
            };
            let co_processor_calls = match state.step() {
                Ok(calls) => calls,
                Err(err) => return Err(VMError::new(err, state)),
            };
            for call in co_processor_calls {
                aet.record_co_processor_call(call, &mut cascade_entry_indices);
            }
        }

        Ok((aet, state))
    }

    /// Trace the execution in two passes, the second of which is parallel.
    /// The trace is the same as if every step had been recorded the moment
    /// it was taken.
    ///
    /// Recording what the machine does takes a lot longer than the machine
    /// takes to do it, and the latter cannot be done in parallel, while the
    /// former can: The machine first runs [as fast as it can][FastForward],
    /// and nothing is recorded, except for its state every so often, the
    /// words it reads from its RAM, and how long the trace is at every one of
    /// those states. Then, the segments between those states are executed
    /// again, in parallel, and [recorded][SegmentRecorder]; all rows go
    /// straight to where they belong.
    ///
    /// The machine's RAM is not part of the recorded states, as it can be
    /// large. A segment's execution only depends on the words it reads, and
    /// those are known.
    ///
    /// A segment ends when it has as many steps as `segment_len` says, where
    /// a permutation of Tip5 counts as several steps, such that all segments
    /// take about equally long to record. When there are `max_num_segments`
    /// segments, every other state is forgotten, and segments become twice
    /// as long from then on.
    ///
    /// If `restore_ram` is not set, the RAM of the returned state is the one
    /// of the given state, which spares the effort for whoever is not
    /// interested in the state.
    fn trace_execution_of_state_in_segments(
        mut state: VMState,
        mut segment_len: usize,
        max_num_segments: usize,
        restore_ram: bool,
    ) -> VMResult<(AlgebraicExecutionTrace, VMState)> {
        /// What recording a row of the Hash Table costs, in terms of what
        /// recording a step of the processor costs.
        const HASH_TABLE_ROW_COST: usize = 3;

        assert!(segment_len > 0 && max_num_segments > 0);
        let inputs = SegmentInputs {
            public_input: state.public_input.iter().copied().collect(),
            secret_individual_tokens: state.secret_individual_tokens.iter().copied().collect(),
            secret_digests: state.secret_digests.iter().copied().collect(),
        };

        // The machines of all segments run the same program.
        let program = state.program.clone();
        let all_instructions = std::mem::take(&mut state.program.instructions);
        let instructions = all_instructions.as_slice();

        let mut fast_forward = FastForward::recording_words_read(&state.ram);
        let mut instruction_multiplicities = vec![0_u32; instructions.len()];
        let mut checkpoints = vec![];
        let run = || {
            let mut num_steps = 0;
            let mut segment_end = 0;
            while !state.halting {
                let len = num_steps + HASH_TABLE_ROW_COST * fast_forward.num_hash_table_rows();
                if len >= segment_end {
                    if checkpoints.len() == max_num_segments {
                        // segments become twice as long
                        let mut index = 0;
                        checkpoints.retain(|_| {
                            index += 1;
                            index % 2 == 1
                        });
                        segment_len *= 2;
                    }
                    if checkpoints.len() < max_num_segments {
                        let progress = Progress::new(&state, &inputs, &fast_forward, num_steps);
                        checkpoints.push(Checkpoint::new(&state, progress));
                    }
                    segment_end = len + segment_len;
                }

                // the errors are those of recording every step as it is taken
                let Some(multiplicity) =
                    instruction_multiplicities.get_mut(state.instruction_pointer)
                else {
                    return Err(InstructionError::InstructionPointerOverflow.into());
                };
                *multiplicity += 1;
                state.step_through(instructions, &mut fast_forward)?;
                num_steps += 1;
            }

            Ok(Progress::new(&state, &inputs, &fast_forward, num_steps))
        };

        // While the machine runs, the program is hashed, which is the one
        // part of the trace that does not depend on the execution.
        let is_long_program = instructions.len() >= Self::MIN_PARALLEL_PROGRAM_LEN;
        let hash_program = || AlgebraicExecutionTrace::new(program);
        let (aet, end) = join_if(is_long_program, hash_program, run);
        state.program.instructions = all_instructions;
        let instructions = state.program.instructions.as_slice();
        let end = match end {
            Ok(end) => end,
            Err::<_, StepError>(err) => {
                fast_forward.write_modified_ram_to(&mut state.ram);
                return Err(VMError::new(err.into(), state));
            }
        };

        let ends = checkpoints.iter().skip(1).map(|next| next.progress);
        let ends = ends.chain([end]).collect_vec();
        let mut rows = TableRows::new(end.trace_len);
        let segments_rows = rows.segments(ends.iter().map(|end| end.trace_len));
        let segments = checkpoints.into_iter().zip(ends).zip(segments_rows);
        let segments = segments.collect_vec();

        // A single segment is recorded right here.
        let is_parallel = segments.len() > 1;
        let limb_multiplicities = LimbMultiplicities::default();
        let record_segments = || {
            let record = |((checkpoint, end), rows): ((Checkpoint, Progress), _)| {
                let start = checkpoint.progress;
                let words_read = fast_forward.words_read();
                let words_read = &words_read[start.num_words_read..end.num_words_read];
                let mut state = checkpoint.into_state(&inputs, end);
                let mut recorder = SegmentRecorder::new(rows, words_read, &limb_multiplicities);
                for _ in start.trace_len.processor..end.trace_len.processor {
                    let word_read = |_, index| recorder.word_about_to_be_read(index);
                    let row = state.processor_row_of(instructions, word_read);
                    recorder.record_processor_row(&row);
                    state
                        .step_through(instructions, &mut recorder)
                        .expect("the execution must be reproducible");
                }
                recorder.finish()
            };
            match is_parallel {
                true => segments.into_par_iter().map(record).collect::<Vec<_>>(),
                false => segments.into_iter().map(record).collect(),
            }
        };
        let restore_ram = || {
            if restore_ram {
                fast_forward.write_modified_ram_to(&mut state.ram);
            }
        };
        let (segments, ()) = join_if(is_parallel, record_segments, restore_ram);

        // SAFETY: Every segment's recorder has finished.
        let rows = unsafe { rows.assume_init() };
        let mut aet = aet;
        aet.instruction_multiplicities = instruction_multiplicities;
        aet.merge_segments(rows, segments, limb_multiplicities);

        Ok((aet, state))
    }

    /// Run Triton VM with the given public and secret input, recording the
    /// influence of a callable block of instructions on the
    /// [`AlgebraicExecutionTrace`]. For example, this can be used to identify
    /// the number of clock cycles spent in some block of instructions, or
    /// how many rows that block of instructions contributes to the U32 Table.
    ///
    /// See also [`run`][run] and [`trace_execution`][trace_execution].
    ///
    /// [run]: Self::run
    /// [trace_execution]: Self::trace_execution
    pub fn profile(
        program: Program,
        public_input: PublicInput,
        non_determinism: NonDeterminism,
    ) -> VMResult<(Vec<BFieldElement>, ExecutionTraceProfile)> {
        let mut profiler = ExecutionTraceProfiler::new();
        let mut state = VMState::new(program.clone(), public_input, non_determinism);
        let mut previous_jump_stack_len = state.jump_stack.len();
        let mut aet = AlgebraicExecutionTrace::new(state.program.clone());
        let mut cascade_entry_indices = CascadeEntryIndexCache::new();
        while !state.halting {
            if let Err(err) = aet.record_state(&state) {
                return Err(VMError::new(err, state));
            };
            if let Ok(Instruction::Call(address)) = state.current_instruction() {
                let label = program.label_for_address(address.value());
                profiler.enter_span(label, &aet);
            }

            let co_processor_calls = match state.step() {
                Ok(calls) => calls,
                Err(err) => return Err(VMError::new(err, state)),
            };
            for call in co_processor_calls {
                aet.record_co_processor_call(call, &mut cascade_entry_indices);
            }

            if state.jump_stack.len() < previous_jump_stack_len {
                profiler.exit_span(&aet);
            }
            previous_jump_stack_len = state.jump_stack.len();
        }

        Ok((state.public_output, profiler.finish(&aet)))
    }
}

/// Like [`rayon::join`] if `is_parallel` is set. Else, the closures are called
/// one after the other, on this thread: for little work, getting another
/// thread involved takes longer than the work.
fn join_if<A, B>(
    is_parallel: bool,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B)
where
    A: Send,
    B: Send,
{
    match is_parallel {
        true => rayon::join(a, b),
        false => (a(), b()),
    }
}

/// The surroundings of Triton VM's processor: the RAM and the co-processors.
///
/// The processor does the same in all environments. What differs is how much
/// of what it does is remembered: the co-processors exist to prove that the
/// processor's execution is correct, and they are not needed to execute a
/// program.
pub(crate) trait Environment {
    /// The word at the given address, which the processor reads in the
    /// given cycle. If the environment has no memory of its own, the word is
    /// in the given RAM, which is that of the [`VMState`].
    fn read_ram(
        &mut self,
        ram: &HashMap<BFieldElement, BFieldElement>,
        clk: u32,
        pointer: BFieldElement,
    ) -> BFieldElement;

    /// See [`Self::read_ram`].
    fn write_ram(
        &mut self,
        ram: &mut HashMap<BFieldElement, BFieldElement>,
        clk: u32,
        pointer: BFieldElement,
        value: BFieldElement,
    );

    /// Apply the permutation of Tip5 on behalf of the given instruction,
    /// which is either [`Hash`](Instruction::Hash), for everything that is
    /// about hashing, or one of the Sponge instructions
    /// [`SpongeAbsorb`](Instruction::SpongeAbsorb) and
    /// [`SpongeSqueeze`](Instruction::SpongeSqueeze).
    fn permute(&mut self, instruction: Instruction, tip5: &mut Tip5);

    /// The processor has reset its Sponge.
    fn reset_sponge(&mut self);

    /// The processor wants the U32 Table to vouch for the given entry.
    fn call_u32(&mut self, entry: impl FnOnce() -> U32TableEntry);

    /// The processor has finished the instruction of the given cycle, before
    /// which the stack had the given length.
    fn change_op_stack_height(&mut self, clk: u32, stack: &[BFieldElement], previous_len: usize);
}

/// The [`Environment`] of a machine that takes one [step](VMState::step) at
/// a time: the RAM is that of the machine, and whoever asked for the step
/// gets to see all [`CoProcessorCall`]s.
struct CoProcessorCalls<'a> {
    calls: &'a mut Vec<CoProcessorCall>,
}

impl Environment for CoProcessorCalls<'_> {
    fn read_ram(
        &mut self,
        ram: &HashMap<BFieldElement, BFieldElement>,
        clk: u32,
        ram_pointer: BFieldElement,
    ) -> BFieldElement {
        let ram_value = ram
            .get(&ram_pointer)
            .copied()
            .unwrap_or(BFieldElement::ZERO);
        self.calls.push(CoProcessorCall::Ram(RamTableCall {
            clk,
            ram_pointer,
            ram_value,
            is_write: false,
        }));

        ram_value
    }

    fn write_ram(
        &mut self,
        ram: &mut HashMap<BFieldElement, BFieldElement>,
        clk: u32,
        ram_pointer: BFieldElement,
        ram_value: BFieldElement,
    ) {
        ram.insert(ram_pointer, ram_value);
        self.calls.push(CoProcessorCall::Ram(RamTableCall {
            clk,
            ram_pointer,
            ram_value,
            is_write: true,
        }));
    }

    fn permute(&mut self, instruction: Instruction, tip5: &mut Tip5) {
        let trace = Box::new(tip5.trace());
        self.calls
            .push(CoProcessorCall::Tip5Trace(instruction, trace));
    }

    fn reset_sponge(&mut self) {
        self.calls.push(CoProcessorCall::SpongeStateReset);
    }

    fn call_u32(&mut self, entry: impl FnOnce() -> U32TableEntry) {
        self.calls.push(CoProcessorCall::U32(entry()));
    }

    fn change_op_stack_height(&mut self, clk: u32, stack: &[BFieldElement], previous_len: usize) {
        OpStackTableEntry::for_height_change(clk, stack, previous_len, |entry| {
            self.calls.push(CoProcessorCall::OpStack(entry));
        });
    }
}

/// The inputs of the machine at the time its execution started to be traced,
/// see [`VM::trace_execution_of_state_in_segments`].
struct SegmentInputs {
    public_input: Vec<BFieldElement>,
    secret_individual_tokens: Vec<BFieldElement>,
    secret_digests: Vec<Digest>,
}

/// How far the machine has come since its execution started to be traced,
/// see [`VM::trace_execution_of_state_in_segments`].
#[derive(Debug, Copy, Clone)]
struct Progress {
    /// The number of rows of every table that grows with the execution.
    trace_len: TraceLen,

    /// The number of words read from RAM.
    num_words_read: usize,

    num_public_input_words_read: usize,
    num_secret_individual_tokens_read: usize,
    num_secret_digests_read: usize,
}

impl Progress {
    fn new(
        state: &VMState,
        inputs: &SegmentInputs,
        fast_forward: &FastForward,
        num_steps: usize,
    ) -> Self {
        let trace_len = TraceLen {
            processor: num_steps,
            ..fast_forward.trace_len()
        };
        let num_secret_individual_tokens_read =
            inputs.secret_individual_tokens.len() - state.secret_individual_tokens.len();

        Self {
            trace_len,
            num_words_read: fast_forward.words_read().len(),
            num_public_input_words_read: inputs.public_input.len() - state.public_input.len(),
            num_secret_individual_tokens_read,
            num_secret_digests_read: inputs.secret_digests.len() - state.secret_digests.len(),
        }
    }
}

/// The state of the machine at the start of a segment of its execution, see
/// [`VM::trace_execution_of_state_in_segments`], without what is large and
/// known otherwise: the program, the RAM, and the inputs and the output.
struct Checkpoint {
    op_stack: OpStack,
    jump_stack: Vec<(BFieldElement, BFieldElement)>,
    cycle_count: u32,
    instruction_pointer: usize,
    sponge: Option<Tip5>,
    progress: Progress,
}

impl Checkpoint {
    fn new(state: &VMState, progress: Progress) -> Self {
        Self {
            op_stack: state.op_stack.clone(),
            jump_stack: state.jump_stack.clone(),
            cycle_count: state.cycle_count,
            instruction_pointer: state.instruction_pointer,
            sponge: state.sponge.clone(),
            progress,
        }
    }

    /// The state of the machine at the start of the segment that ends at
    /// the given point, as far as the segment is concerned: The machine has
    /// neither a program nor RAM, as its instructions and all words it reads
    /// are known. Of the inputs, it only has what the segment reads, and
    /// its output lacks what was written before.
    fn into_state(self, inputs: &SegmentInputs, end: Progress) -> VMState {
        let start = self.progress;
        let public_input = &inputs.public_input
            [start.num_public_input_words_read..end.num_public_input_words_read];
        let secret_individual_tokens = &inputs.secret_individual_tokens
            [start.num_secret_individual_tokens_read..end.num_secret_individual_tokens_read];
        let secret_digests =
            &inputs.secret_digests[start.num_secret_digests_read..end.num_secret_digests_read];

        VMState {
            program: Program::new(&[]),
            public_input: public_input.iter().copied().collect(),
            public_output: vec![],
            secret_individual_tokens: secret_individual_tokens.iter().copied().collect(),
            secret_digests: secret_digests.iter().copied().collect(),
            ram: HashMap::new(),
            ram_calls: vec![],
            op_stack: self.op_stack,
            jump_stack: self.jump_stack,
            cycle_count: self.cycle_count,
            instruction_pointer: self.instruction_pointer,
            sponge: self.sponge,
            halting: false,
        }
    }
}

impl VMState {
    /// Create initial `VMState` for a given `program`.
    pub fn new(
        program: Program,
        public_input: PublicInput,
        non_determinism: NonDeterminism,
    ) -> Self {
        let program_digest = program.hash();

        Self {
            program,
            public_input: public_input.individual_tokens.into(),
            public_output: vec![],
            secret_individual_tokens: non_determinism.individual_tokens.into(),
            secret_digests: non_determinism.digests.into(),
            ram: non_determinism.ram,
            ram_calls: vec![],
            op_stack: OpStack::new(program_digest),
            jump_stack: vec![],
            cycle_count: 0,
            instruction_pointer: 0,
            sponge: None,
            halting: false,
        }
    }

    pub fn derive_helper_variables(&self) -> [BFieldElement; NUM_HELPER_VARIABLE_REGISTERS] {
        let ram_read = |address, _| self.ram.get(&address).copied().unwrap_or_else(|| bfe!(0));
        self.derive_helper_variables_of(&self.program.instructions, ram_read)
    }

    /// Like [`Self::derive_helper_variables`], for a machine whose program
    /// and RAM are kept somewhere else, like when its execution is [recorded
    /// in segments](VM::trace_execution_of_state_in_segments).
    ///
    /// The helper variables hold some of the words that the current
    /// instruction is about to read from RAM. The function `ram_read` gets
    /// the address of such a word as well as the number of words the
    /// instruction reads before it, and returns the word.
    #[inline]
    fn derive_helper_variables_of(
        &self,
        instructions: &[Instruction],
        ram_read: impl Fn(BFieldElement, usize) -> BFieldElement,
    ) -> [BFieldElement; NUM_HELPER_VARIABLE_REGISTERS] {
        let mut hvs = bfe_array![0; NUM_HELPER_VARIABLE_REGISTERS];
        let Some(&current_instruction) = instructions.get(self.instruction_pointer) else {
            return hvs;
        };

        let decompose_arg = |a: u64| [0, 1, 2, 3].map(|bit| bfe_from_u32(((a >> bit) & 1) as u32));

        match current_instruction {
            Instruction::Pop(_)
            | Instruction::Divine(_)
            | Instruction::Pick(_)
            | Instruction::Place(_)
            | Instruction::Dup(_)
            | Instruction::Swap(_)
            | Instruction::ReadMem(_)
            | Instruction::WriteMem(_)
            | Instruction::ReadIo(_)
            | Instruction::WriteIo(_) => {
                let arg = current_instruction.arg().unwrap().value();
                hvs[..4].copy_from_slice(&decompose_arg(arg));
            }
            Instruction::Skiz => {
                let st0 = self.op_stack[0];
                hvs[0] = st0.inverse_or_zero();
                let next_opcode = self.next_instruction_or_argument(instructions).value();
                let decomposition = Self::decompose_opcode_for_instruction_skiz(next_opcode);
                hvs[1..6].copy_from_slice(&decomposition);
            }
            Instruction::RecurseOrReturn => {
                hvs[0] = (self.op_stack[6] - self.op_stack[5]).inverse_or_zero()
            }
            Instruction::SpongeAbsorbMem => {
                hvs[0] = ram_read(self.op_stack[0] + bfe!(4), 4);
                hvs[1] = ram_read(self.op_stack[0] + bfe!(5), 5);
                hvs[2] = ram_read(self.op_stack[0] + bfe!(6), 6);
                hvs[3] = ram_read(self.op_stack[0] + bfe!(7), 7);
                hvs[4] = ram_read(self.op_stack[0] + bfe!(8), 8);
                hvs[5] = ram_read(self.op_stack[0] + bfe!(9), 9);
            }
            Instruction::MerkleStep => {
                let divined_digest = self.secret_digests.front().copied().unwrap_or_default();
                let node_index = self.op_stack[5].value();
                hvs[..5].copy_from_slice(&divined_digest.values());
                hvs[5] = bfe!(node_index % 2);
            }
            Instruction::MerkleStepMem => {
                let node_index = self.op_stack[5].value();
                let ram_pointer = self.op_stack[7];
                hvs[0] = ram_read(ram_pointer, 0);
                hvs[1] = ram_read(ram_pointer + bfe!(1), 1);
                hvs[2] = ram_read(ram_pointer + bfe!(2), 2);
                hvs[3] = ram_read(ram_pointer + bfe!(3), 3);
                hvs[4] = ram_read(ram_pointer + bfe!(4), 4);
                hvs[5] = bfe!(node_index % 2);
            }
            Instruction::Split => {
                let top_of_stack = self.op_stack[0].value();
                let lo = bfe!(top_of_stack & 0xffff_ffff);
                let hi = bfe!(top_of_stack >> 32);
                if !lo.is_zero() {
                    let max_val_of_hi = bfe!(2_u64.pow(32) - 1);
                    hvs[0] = (hi - max_val_of_hi).inverse_or_zero();
                }
            }
            Instruction::Eq => hvs[0] = (self.op_stack[1] - self.op_stack[0]).inverse_or_zero(),
            Instruction::XxDotStep => {
                hvs[0] = ram_read(self.op_stack[0], 0);
                hvs[1] = ram_read(self.op_stack[0] + bfe!(1), 2);
                hvs[2] = ram_read(self.op_stack[0] + bfe!(2), 4);
                hvs[3] = ram_read(self.op_stack[1], 1);
                hvs[4] = ram_read(self.op_stack[1] + bfe!(1), 3);
                hvs[5] = ram_read(self.op_stack[1] + bfe!(2), 5);
            }
            Instruction::XbDotStep => {
                hvs[0] = ram_read(self.op_stack[0], 0);
                hvs[1] = ram_read(self.op_stack[1], 1);
                hvs[2] = ram_read(self.op_stack[1] + bfe!(1), 2);
                hvs[3] = ram_read(self.op_stack[1] + bfe!(2), 3);
            }
            _ => (),
        }

        hvs
    }

    fn decompose_opcode_for_instruction_skiz(opcode: u64) -> [BFieldElement; 5] {
        bfe_array![
            opcode % 2,
            (opcode >> 1) % 4,
            (opcode >> 3) % 4,
            (opcode >> 5) % 4,
            opcode >> 7,
        ]
    }

    /// Perform the state transition as a mutable operation on `self`.
    pub fn step(&mut self) -> InstructionResult<Vec<CoProcessorCall>> {
        let mut co_processor_calls = vec![];
        self.step_into(&mut co_processor_calls)?;
        Ok(co_processor_calls)
    }

    /// Like [`Self::step`], except that the co-processor calls are appended
    /// to the given ones: who takes many steps and does not keep the calls
    /// can use the same vector for all of them, which spares every step the
    /// allocation of a new one.
    pub(crate) fn step_into(
        &mut self,
        co_processor_calls: &mut Vec<CoProcessorCall>,
    ) -> InstructionResult<()> {
        let num_previous_calls = co_processor_calls.len();
        let instruction = self.current_instruction();
        let mut environment = CoProcessorCalls {
            calls: co_processor_calls,
        };
        if let Err(err) = self.step_in(&mut environment) {
            co_processor_calls.truncate(num_previous_calls);
            return Err(err.into());
        }

        // The calls are in the order in which the instruction made them,
        // except for this instruction, whose RAM calls have always been last.
        if instruction == Ok(Instruction::MerkleStepMem) {
            co_processor_calls[num_previous_calls..].rotate_left(Digest::LEN);
        }

        Ok(())
    }

    /// Perform the state transition in the given [`Environment`], which is
    /// what makes the same machine fast when nobody is watching, and thorough
    /// when its execution is being recorded.
    fn step_in<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let instructions = std::mem::take(&mut self.program.instructions);
        let result = self.step_through(&instructions, environment);
        self.program.instructions = instructions;
        result
    }

    /// Like [`Self::step_in`], for a machine whose program is kept somewhere
    /// else, like when its execution is [recorded in
    /// segments](VM::trace_execution_of_state_in_segments): the machine does
    /// not look at its own program, which may be any program, and executes
    /// the given instructions.
    #[inline]
    fn step_through<E: Environment>(
        &mut self,
        instructions: &[Instruction],
        environment: &mut E,
    ) -> StepResult<()> {
        if self.halting {
            return Err(InstructionError::MachineHalted.into());
        }

        let Some(&current_instruction) = instructions.get(self.instruction_pointer) else {
            return Err(InstructionError::InstructionPointerOverflow.into());
        };

        // Instructions that shrink the stack check for themselves that the
        // stack stays tall enough. All of them do so first thing, such
        // that a failing instruction does not change the machine's state.
        let previous_op_stack_len = self.op_stack.len();
        if previous_op_stack_len < OpStackElement::COUNT {
            return Err(OpStackError::TooShallow.into());
        }
        match current_instruction {
            Instruction::Pop(n) => self.pop(n)?,
            Instruction::Push(field_element) => self.push(field_element),
            Instruction::Divine(n) => self.divine(n)?,
            Instruction::Pick(stack_element) => self.pick(stack_element),
            Instruction::Place(stack_element) => self.place(stack_element)?,
            Instruction::Dup(stack_element) => self.dup(stack_element),
            Instruction::Swap(stack_element) => self.swap(stack_element),
            Instruction::Halt => self.halt(),
            Instruction::Nop => self.nop(),
            Instruction::Skiz => self.skiz(instructions)?,
            Instruction::Call(address) => self.call(address),
            Instruction::Return => self.return_from_call()?,
            Instruction::Recurse => self.recurse()?,
            Instruction::RecurseOrReturn => self.recurse_or_return()?,
            Instruction::Assert => self.assert()?,
            Instruction::ReadMem(n) => self.read_mem(environment, n)?,
            Instruction::WriteMem(n) => self.write_mem(environment, n)?,
            Instruction::Hash => self.hash(environment)?,
            Instruction::SpongeInit => self.sponge_init(environment),
            Instruction::SpongeAbsorb => self.sponge_absorb(environment)?,
            Instruction::SpongeAbsorbMem => self.sponge_absorb_mem(environment)?,
            Instruction::SpongeSqueeze => self.sponge_squeeze(environment)?,
            Instruction::AssertVector => self.assert_vector()?,
            Instruction::Add => self.add()?,
            Instruction::AddI(field_element) => self.addi(field_element),
            Instruction::Mul => self.mul()?,
            Instruction::Invert => self.invert()?,
            Instruction::Eq => self.eq()?,
            Instruction::Split => self.split(environment)?,
            Instruction::Lt => self.lt(environment)?,
            Instruction::And => self.and(environment)?,
            Instruction::Xor => self.xor(environment)?,
            Instruction::Log2Floor => self.log_2_floor(environment)?,
            Instruction::Pow => self.pow(environment)?,
            Instruction::DivMod => self.div_mod(environment)?,
            Instruction::PopCount => self.pop_count(environment)?,
            Instruction::XxAdd => self.xx_add()?,
            Instruction::XxMul => self.xx_mul()?,
            Instruction::XInvert => self.x_invert()?,
            Instruction::XbMul => self.xb_mul()?,
            Instruction::WriteIo(n) => self.write_io(n)?,
            Instruction::ReadIo(n) => self.read_io(n)?,
            Instruction::MerkleStep => self.merkle_step_non_determinism(environment)?,
            Instruction::MerkleStepMem => self.merkle_step_mem(environment)?,
            Instruction::XxDotStep => self.xx_dot_step(environment)?,
            Instruction::XbDotStep => self.xb_dot_step(environment)?,
        };
        debug_assert_eq!(
            Ok(self.op_stack.len()),
            usize::try_from(
                previous_op_stack_len as i64
                    + i64::from(current_instruction.op_stack_size_influence())
            ),
        );
        environment.change_op_stack_height(
            self.cycle_count,
            &self.op_stack.stack,
            previous_op_stack_len,
        );

        self.cycle_count += 1;

        Ok(())
    }

    /// Put an element on top of the stack.
    ///
    /// Unlike [`OpStack::push`], this does not keep a record of the stack's
    /// underflow memory being written to. The same goes for all methods that
    /// are about the stack and not about an instruction: what an instruction
    /// does to the underflow memory follows from how it has changed the
    /// height of the stack, see [`OpStackTableEntry::for_height_change`].
    #[inline]
    fn stack_push(&mut self, element: BFieldElement) {
        self.op_stack.stack.push(element);
    }

    #[inline]
    fn stack_pop(&mut self) -> StepResult<BFieldElement> {
        let element = self.op_stack.stack.pop();
        element.ok_or_else(|| OpStackError::TooShallow.into())
    }

    #[inline]
    fn stack_pop_multiple<const N: usize>(&mut self) -> StepResult<[BFieldElement; N]> {
        let mut elements = bfe_array![0; N];
        for element in &mut elements {
            *element = self.stack_pop()?;
        }
        Ok(elements)
    }

    #[inline]
    fn stack_pop_u32(&mut self) -> StepResult<u32> {
        let element = self.stack_pop()?;
        let failed_conversion = |_| OpStackError::FailedU32Conversion(element);
        Ok(element.try_into().map_err(failed_conversion)?)
    }

    #[inline]
    fn stack_push_extension_field_element(&mut self, element: XFieldElement) {
        for coefficient in element.coefficients.into_iter().rev() {
            self.stack_push(coefficient);
        }
    }

    #[inline]
    fn stack_pop_extension_field_element(&mut self) -> StepResult<XFieldElement> {
        let coefficients = self.stack_pop_multiple()?;
        Ok(xfe!(coefficients))
    }

    /// Fails if removing the given number of elements from the stack would
    /// leave fewer elements than the stack has registers.
    #[inline]
    fn ensure_stack_can_shrink_by(&self, num_elements: usize) -> StepResult<()> {
        if self.op_stack.len() < OpStackElement::COUNT + num_elements {
            return Err(OpStackError::TooShallow.into());
        }
        Ok(())
    }

    #[inline]
    fn pop(&mut self, n: NumberOfWords) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(n.num_words())?;
        let len = self.op_stack.len() - n.num_words();
        self.op_stack.stack.truncate(len);

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn push(&mut self, element: BFieldElement) {
        self.stack_push(element);

        self.instruction_pointer += 2;
    }

    #[inline]
    fn divine(&mut self, n: NumberOfWords) -> StepResult<()> {
        let input_len = self.secret_individual_tokens.len();
        if input_len < n.num_words() {
            return Err(InstructionError::EmptySecretInput(input_len).into());
        }
        for _ in 0..n.num_words() {
            let element = self.secret_individual_tokens.pop_front().unwrap();
            self.stack_push(element);
        }

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn pick(&mut self, stack_register: OpStackElement) {
        let top_of_stack = self.op_stack.len() - 1;
        let index = top_of_stack - usize::from(stack_register);
        let element = self.op_stack.stack.remove(index);
        self.stack_push(element);

        self.instruction_pointer += 2;
    }

    #[inline]
    fn place(&mut self, stack_register: OpStackElement) -> StepResult<()> {
        let element = self.stack_pop()?;
        let index = self.op_stack.len() - usize::from(stack_register);
        self.op_stack.stack.insert(index, element);

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn dup(&mut self, stack_register: OpStackElement) {
        let element = self.op_stack[stack_register];
        self.stack_push(element);

        self.instruction_pointer += 2;
    }

    #[inline]
    fn swap(&mut self, st: OpStackElement) {
        (self.op_stack[0], self.op_stack[st]) = (self.op_stack[st], self.op_stack[0]);
        self.instruction_pointer += 2;
    }

    #[inline]
    fn nop(&mut self) {
        self.instruction_pointer += 1;
    }

    #[inline]
    fn skiz(&mut self, instructions: &[Instruction]) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        let top_of_stack = self.stack_pop()?;
        let mut num_skipped_words = 1;
        if top_of_stack.is_zero() {
            let Some(next_instruction) = instructions.get(self.instruction_pointer + 1) else {
                return Err(InstructionError::InstructionPointerOverflow.into());
            };
            num_skipped_words += next_instruction.size();
        }
        self.instruction_pointer += num_skipped_words;
        Ok(())
    }

    #[inline]
    fn call(&mut self, call_destination: BFieldElement) {
        let size_of_instruction_call = 2;
        let call_origin = (self.instruction_pointer as u32 + size_of_instruction_call).into();
        let jump_stack_entry = (call_origin, call_destination);
        self.jump_stack.push(jump_stack_entry);

        self.instruction_pointer = call_destination.value().try_into().unwrap();
    }

    #[inline]
    fn return_from_call(&mut self) -> StepResult<()> {
        let (call_origin, _) = self.jump_stack_pop()?;
        self.instruction_pointer = call_origin.value().try_into().unwrap();
        Ok(())
    }

    #[inline]
    fn recurse(&mut self) -> StepResult<()> {
        let (_, call_destination) = self.jump_stack_peek()?;
        self.instruction_pointer = call_destination.value().try_into().unwrap();
        Ok(())
    }

    #[inline]
    fn recurse_or_return(&mut self) -> StepResult<()> {
        if self.jump_stack.is_empty() {
            return Err(InstructionError::JumpStackIsEmpty.into());
        }

        let new_ip = if self.op_stack[5] == self.op_stack[6] {
            let (call_origin, _) = self.jump_stack_pop()?;
            call_origin
        } else {
            let (_, call_destination) = self.jump_stack_peek()?;
            call_destination
        };

        self.instruction_pointer = new_ip.value().try_into().unwrap();

        Ok(())
    }

    #[inline]
    fn assert(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        let actual = self.op_stack[0];
        let expected = BFieldElement::ONE;
        if actual != expected {
            let error = self.contextualized_assertion_error(expected, actual);
            return Err(InstructionError::AssertionFailed(error).into());
        }
        let _ = self.stack_pop()?;

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn halt(&mut self) {
        self.halting = true;
        self.instruction_pointer += 1;
    }

    #[inline]
    fn read_mem<E: Environment>(
        &mut self,
        environment: &mut E,
        n: NumberOfWords,
    ) -> StepResult<()> {
        let mut ram_pointer = self.stack_pop()?;
        for _ in 0..n.num_words() {
            let ram_value = environment.read_ram(&self.ram, self.cycle_count, ram_pointer);
            self.stack_push(ram_value);
            ram_pointer.decrement();
        }
        self.stack_push(ram_pointer);

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn write_mem<E: Environment>(
        &mut self,
        environment: &mut E,
        n: NumberOfWords,
    ) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(n.num_words())?;
        let mut ram_pointer = self.stack_pop()?;
        for _ in 0..n.num_words() {
            let ram_value = self.stack_pop()?;
            environment.write_ram(&mut self.ram, self.cycle_count, ram_pointer, ram_value);
            ram_pointer.increment();
        }
        self.stack_push(ram_pointer);

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn hash<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(Digest::LEN)?;
        let to_hash = self.stack_pop_multiple::<{ tip5::RATE }>()?;

        let mut tip5 = Tip5::new(sponge::Domain::FixedLength);
        tip5.state[..tip5::RATE].copy_from_slice(&to_hash);
        environment.permute(Instruction::Hash, &mut tip5);

        for i in (0..Digest::LEN).rev() {
            self.stack_push(tip5.state[i]);
        }

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn sponge_init<E: Environment>(&mut self, environment: &mut E) {
        self.sponge = Some(Tip5::init());
        environment.reset_sponge();
        self.instruction_pointer += 1;
    }

    #[inline]
    fn sponge_absorb<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(tip5::RATE)?;
        if self.sponge.is_none() {
            return Err(InstructionError::SpongeNotInitialized.into());
        }
        let to_absorb = self.stack_pop_multiple::<{ tip5::RATE }>()?;
        let Some(ref mut sponge) = self.sponge else {
            unreachable!("the Sponge was just seen to be initialized");
        };
        sponge.state[..tip5::RATE].copy_from_slice(&to_absorb);
        environment.permute(Instruction::SpongeAbsorb, sponge);

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn sponge_absorb_mem<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let Some(mut sponge) = self.sponge.take() else {
            return Err(InstructionError::SpongeNotInitialized.into());
        };

        // Recording the execution relies on the order of these words: the
        // k-th helper variable is the (k+4)-th word read.
        let mut mem_pointer = self.stack_pop()?;
        for i in 0..tip5::RATE {
            let element = environment.read_ram(&self.ram, self.cycle_count, mem_pointer);
            mem_pointer.increment();
            sponge.state[i] = element;

            // not enough helper variables – overwrite part of the stack :(
            if i < tip5::RATE - NUM_HELPER_VARIABLE_REGISTERS {
                self.op_stack[i] = element;
            }
        }
        self.stack_push(mem_pointer);

        environment.permute(Instruction::SpongeAbsorb, &mut sponge);
        self.sponge = Some(sponge);

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn sponge_squeeze<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let Some(mut sponge) = self.sponge.take() else {
            return Err(InstructionError::SpongeNotInitialized.into());
        };
        for i in (0..tip5::RATE).rev() {
            self.stack_push(sponge.state[i]);
        }
        environment.permute(Instruction::SpongeSqueeze, &mut sponge);
        self.sponge = Some(sponge);

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn assert_vector(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(Digest::LEN)?;
        for i in 0..Digest::LEN {
            let expected = self.op_stack[i];
            let actual = self.op_stack[i + Digest::LEN];
            if expected != actual {
                let error = self.contextualized_assertion_error(expected, actual);
                return Err(InstructionError::VectorAssertionFailed(i, error).into());
            }
        }
        self.stack_pop_multiple::<{ Digest::LEN }>()?;
        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn add(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        let lhs = self.stack_pop()?;
        let rhs = self.stack_pop()?;
        self.stack_push(lhs + rhs);

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn addi(&mut self, i: BFieldElement) {
        self.op_stack[0] += i;
        self.instruction_pointer += 2;
    }

    #[inline]
    fn mul(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        let lhs = self.stack_pop()?;
        let rhs = self.stack_pop()?;
        self.stack_push(lhs * rhs);

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn invert(&mut self) -> StepResult<()> {
        let top_of_stack = self.op_stack[0];
        if top_of_stack.is_zero() {
            return Err(InstructionError::InverseOfZero.into());
        }
        let _ = self.stack_pop()?;
        self.stack_push(top_of_stack.inverse());
        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn eq(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        let lhs = self.stack_pop()?;
        let rhs = self.stack_pop()?;
        let eq: u32 = (lhs == rhs).into();
        self.stack_push(bfe_from_u32(eq));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn split<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let top_of_stack = self.stack_pop()?.value();
        let lo = bfe_from_u32((top_of_stack & 0xffff_ffff) as u32);
        let hi = bfe_from_u32((top_of_stack >> 32) as u32);
        self.stack_push(hi);
        self.stack_push(lo);

        environment.call_u32(|| U32TableEntry::new(Instruction::Split, lo, hi));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn lt<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        self.op_stack.is_u32(OpStackElement::ST0)?;
        self.op_stack.is_u32(OpStackElement::ST1)?;
        let lhs = self.stack_pop_u32()?;
        let rhs = self.stack_pop_u32()?;
        let lt: u32 = (lhs < rhs).into();
        self.stack_push(bfe_from_u32(lt));

        environment.call_u32(|| U32TableEntry::new(Instruction::Lt, lhs, rhs));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn and<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        self.op_stack.is_u32(OpStackElement::ST0)?;
        self.op_stack.is_u32(OpStackElement::ST1)?;
        let lhs = self.stack_pop_u32()?;
        let rhs = self.stack_pop_u32()?;
        let and = lhs & rhs;
        self.stack_push(bfe_from_u32(and));

        environment.call_u32(|| U32TableEntry::new(Instruction::And, lhs, rhs));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn xor<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        self.op_stack.is_u32(OpStackElement::ST0)?;
        self.op_stack.is_u32(OpStackElement::ST1)?;
        let lhs = self.stack_pop_u32()?;
        let rhs = self.stack_pop_u32()?;
        let xor = lhs ^ rhs;
        self.stack_push(bfe_from_u32(xor));

        // Triton VM uses the following equality to compute the results of both
        // the `and` and `xor` instruction using the u32 coprocessor's `and`
        // capability: a ^ b = a + b - 2 · (a & b)
        environment.call_u32(|| U32TableEntry::new(Instruction::And, lhs, rhs));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn log_2_floor<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.op_stack.is_u32(OpStackElement::ST0)?;
        let top_of_stack = self.op_stack[0];
        if top_of_stack.is_zero() {
            return Err(InstructionError::LogarithmOfZero.into());
        }
        let top_of_stack = self.stack_pop_u32()?;
        let log_2_floor = top_of_stack.ilog2();
        self.stack_push(bfe_from_u32(log_2_floor));

        environment.call_u32(|| U32TableEntry::new(Instruction::Log2Floor, top_of_stack, 0));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn pow<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        self.op_stack.is_u32(OpStackElement::ST1)?;
        let base = self.stack_pop()?;
        let exponent = self.stack_pop_u32()?;
        let base_pow_exponent = base.mod_pow(exponent.into());
        self.stack_push(base_pow_exponent);

        environment.call_u32(|| U32TableEntry::new(Instruction::Pow, base, exponent));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn div_mod<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.op_stack.is_u32(OpStackElement::ST0)?;
        self.op_stack.is_u32(OpStackElement::ST1)?;
        let denominator = self.op_stack[1];
        if denominator.is_zero() {
            return Err(InstructionError::DivisionByZero.into());
        }

        let numerator = self.stack_pop_u32()?;
        let denominator = self.stack_pop_u32()?;
        let quotient = numerator / denominator;
        let remainder = numerator % denominator;

        self.stack_push(bfe_from_u32(quotient));
        self.stack_push(bfe_from_u32(remainder));

        // remainder is less than denominator
        environment.call_u32(|| U32TableEntry::new(Instruction::Lt, remainder, denominator));

        // range check of numerator and quotient
        environment.call_u32(|| U32TableEntry::new(Instruction::Split, numerator, quotient));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn pop_count<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.op_stack.is_u32(OpStackElement::ST0)?;
        let top_of_stack = self.stack_pop_u32()?;
        let pop_count = top_of_stack.count_ones();
        self.stack_push(bfe_from_u32(pop_count));

        environment.call_u32(|| U32TableEntry::new(Instruction::PopCount, top_of_stack, 0));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn xx_add(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(EXTENSION_DEGREE)?;
        let lhs = self.stack_pop_extension_field_element()?;
        let rhs = self.stack_pop_extension_field_element()?;
        self.stack_push_extension_field_element(lhs + rhs);
        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn xx_mul(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(EXTENSION_DEGREE)?;
        let lhs = self.stack_pop_extension_field_element()?;
        let rhs = self.stack_pop_extension_field_element()?;
        self.stack_push_extension_field_element(lhs * rhs);
        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn x_invert(&mut self) -> StepResult<()> {
        let top_of_stack = self.op_stack.peek_at_top_extension_field_element();
        if top_of_stack.is_zero() {
            return Err(InstructionError::InverseOfZero.into());
        }
        let inverse = top_of_stack.inverse();
        let _ = self.stack_pop_extension_field_element()?;
        self.stack_push_extension_field_element(inverse);
        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn xb_mul(&mut self) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(1)?;
        let lhs = self.stack_pop()?;
        let rhs = self.stack_pop_extension_field_element()?;
        self.stack_push_extension_field_element(lhs.lift() * rhs);

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn write_io(&mut self, n: NumberOfWords) -> StepResult<()> {
        self.ensure_stack_can_shrink_by(n.num_words())?;
        for _ in 0..n.num_words() {
            let top_of_stack = self.stack_pop()?;
            self.public_output.push(top_of_stack);
        }

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn read_io(&mut self, n: NumberOfWords) -> StepResult<()> {
        let input_len = self.public_input.len();
        if input_len < n.num_words() {
            return Err(InstructionError::EmptyPublicInput(input_len).into());
        }
        for _ in 0..n.num_words() {
            let read_element = self.public_input.pop_front().unwrap();
            self.stack_push(read_element);
        }

        self.instruction_pointer += 2;
        Ok(())
    }

    #[inline]
    fn merkle_step_non_determinism<E: Environment>(
        &mut self,
        environment: &mut E,
    ) -> StepResult<()> {
        self.op_stack.is_u32(OpStackElement::ST5)?;
        let sibling_digest = self.pop_secret_digest()?;
        self.merkle_step(environment, sibling_digest)
    }

    #[inline]
    fn merkle_step_mem<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        self.op_stack.is_u32(OpStackElement::ST5)?;

        // Recording the execution relies on the order of these words: the
        // k-th helper variable is the k-th word read.
        let mut ram_pointer = self.op_stack[7];
        let Digest(mut sibling_digest) = Digest::default();
        for digest_element in &mut sibling_digest {
            *digest_element = environment.read_ram(&self.ram, self.cycle_count, ram_pointer);
            ram_pointer.increment();
        }
        self.op_stack[7] = ram_pointer;

        self.merkle_step(environment, sibling_digest)
    }

    #[inline]
    fn merkle_step<E: Environment>(
        &mut self,
        environment: &mut E,
        sibling_digest: [BFieldElement; Digest::LEN],
    ) -> StepResult<()> {
        let node_index = self.op_stack.get_u32(OpStackElement::ST5)?;
        let parent_node_index = node_index / 2;

        let accumulator_digest = self.stack_pop_multiple::<{ Digest::LEN }>()?;
        let (left_sibling, right_sibling) = match node_index % 2 {
            0 => (accumulator_digest, sibling_digest),
            1 => (sibling_digest, accumulator_digest),
            _ => unreachable!(),
        };

        let mut tip5 = Tip5::new(sponge::Domain::FixedLength);
        tip5.state[..Digest::LEN].copy_from_slice(&left_sibling);
        tip5.state[Digest::LEN..2 * Digest::LEN].copy_from_slice(&right_sibling);
        environment.permute(Instruction::Hash, &mut tip5);

        for i in (0..Digest::LEN).rev() {
            self.stack_push(tip5.state[i]);
        }
        self.op_stack[5] = bfe_from_u32(parent_node_index);

        // the indices are u32s
        environment
            .call_u32(|| U32TableEntry::new(Instruction::Split, node_index, parent_node_index));

        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn xx_dot_step<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let mut rhs_address = self.stack_pop()?;
        let mut lhs_address = self.stack_pop()?;
        let mut rhs = xfe!(0);
        let mut lhs = xfe!(0);

        // Recording the execution relies on the order of these words: the
        // helper variables are the 0th, 2nd, 4th, 1st, 3rd, and 5th word read.
        for i in 0..EXTENSION_DEGREE {
            rhs.coefficients[i] = environment.read_ram(&self.ram, self.cycle_count, rhs_address);
            rhs_address.increment();
            lhs.coefficients[i] = environment.read_ram(&self.ram, self.cycle_count, lhs_address);
            lhs_address.increment();
        }
        let accumulator = self.stack_pop_extension_field_element()? + rhs * lhs;
        self.stack_push_extension_field_element(accumulator);
        self.stack_push(lhs_address);
        self.stack_push(rhs_address);
        self.instruction_pointer += 1;
        Ok(())
    }

    #[inline]
    fn xb_dot_step<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let mut rhs_address = self.stack_pop()?;
        let mut lhs_address = self.stack_pop()?;

        // Recording the execution relies on the order of these words: the
        // k-th helper variable is the k-th word read.
        let rhs = environment.read_ram(&self.ram, self.cycle_count, rhs_address);
        rhs_address.increment();
        let mut lhs = xfe!(0);
        for i in 0..EXTENSION_DEGREE {
            lhs.coefficients[i] = environment.read_ram(&self.ram, self.cycle_count, lhs_address);
            lhs_address.increment();
        }
        let accumulator = self.stack_pop_extension_field_element()? + rhs * lhs;
        self.stack_push_extension_field_element(accumulator);
        self.stack_push(lhs_address);
        self.stack_push(rhs_address);
        self.instruction_pointer += 1;
        Ok(())
    }

    pub fn to_processor_row(&self) -> Array1<BFieldElement> {
        Array1::from(self.processor_row().to_vec())
    }

    /// Like [`Self::to_processor_row`], without allocating memory.
    pub(crate) fn processor_row(&self) -> [BFieldElement; ProcessorMainColumn::COUNT] {
        let ram_read = |address, _| self.ram.get(&address).copied().unwrap_or_else(|| bfe!(0));
        self.processor_row_of(&self.program.instructions, ram_read)
    }

    /// Like [`Self::processor_row`], for a machine whose program and RAM are
    /// kept somewhere else; see [`Self::derive_helper_variables_of`].
    #[inline]
    fn processor_row_of(
        &self,
        instructions: &[Instruction],
        ram_read: impl Fn(BFieldElement, usize) -> BFieldElement,
    ) -> [BFieldElement; ProcessorMainColumn::COUNT] {
        use ProcessorMainColumn as Col;
        use isa::instruction::InstructionBit;

        assert!(
            self.op_stack.len() >= OpStackElement::COUNT,
            "unrecoverable internal error: Triton VM's stack is too shallow",
        );

        let mut row = [bfe!(0); Col::COUNT];
        row[Col::CLK.main_index()] = bfe_from_u32(self.cycle_count);
        row[Col::IP.main_index()] = bfe_from_u32(self.instruction_pointer as u32);

        // Like `Instruction::ib`, with the opcode at hand.
        let current_instruction = instructions.get(self.instruction_pointer);
        let current_instruction = current_instruction.copied().unwrap_or(Instruction::Nop);
        let opcode = current_instruction.opcode();
        let ib = |bit: InstructionBit| bfe_from_u32((opcode >> usize::from(bit)) & 1);
        row[Col::CI.main_index()] = bfe_from_u32(opcode);
        row[Col::NIA.main_index()] = self.next_instruction_or_argument(instructions);
        row[Col::IB0.main_index()] = ib(InstructionBit::IB0);
        row[Col::IB1.main_index()] = ib(InstructionBit::IB1);
        row[Col::IB2.main_index()] = ib(InstructionBit::IB2);
        row[Col::IB3.main_index()] = ib(InstructionBit::IB3);
        row[Col::IB4.main_index()] = ib(InstructionBit::IB4);
        row[Col::IB5.main_index()] = ib(InstructionBit::IB5);
        row[Col::IB6.main_index()] = ib(InstructionBit::IB6);

        row[Col::JSP.main_index()] = self.jump_stack_pointer();
        row[Col::JSO.main_index()] = self.jump_stack_origin();
        row[Col::JSD.main_index()] = self.jump_stack_destination();
        row[Col::ST0.main_index()] = self.op_stack[0];
        row[Col::ST1.main_index()] = self.op_stack[1];
        row[Col::ST2.main_index()] = self.op_stack[2];
        row[Col::ST3.main_index()] = self.op_stack[3];
        row[Col::ST4.main_index()] = self.op_stack[4];
        row[Col::ST5.main_index()] = self.op_stack[5];
        row[Col::ST6.main_index()] = self.op_stack[6];
        row[Col::ST7.main_index()] = self.op_stack[7];
        row[Col::ST8.main_index()] = self.op_stack[8];
        row[Col::ST9.main_index()] = self.op_stack[9];
        row[Col::ST10.main_index()] = self.op_stack[10];
        row[Col::ST11.main_index()] = self.op_stack[11];
        row[Col::ST12.main_index()] = self.op_stack[12];
        row[Col::ST13.main_index()] = self.op_stack[13];
        row[Col::ST14.main_index()] = self.op_stack[14];
        row[Col::ST15.main_index()] = self.op_stack[15];
        row[Col::OpStackPointer.main_index()] = bfe_from_len(self.op_stack.len());

        let helper_variables = self.derive_helper_variables_of(instructions, ram_read);
        row[Col::HV0.main_index()] = helper_variables[0];
        row[Col::HV1.main_index()] = helper_variables[1];
        row[Col::HV2.main_index()] = helper_variables[2];
        row[Col::HV3.main_index()] = helper_variables[3];
        row[Col::HV4.main_index()] = helper_variables[4];
        row[Col::HV5.main_index()] = helper_variables[5];

        row
    }

    /// The “next instruction or argument” (NIA) is
    /// - the argument of the current instruction if it has one, or
    /// - the opcode of the next instruction otherwise.
    ///
    /// If the current instruction has no argument and there is no next
    /// instruction, the NIA is 1 to account for the hash-input padding
    /// separator of the program.
    ///
    /// If the instruction pointer is out of bounds, the returned NIA is 0.
    fn next_instruction_or_argument(&self, instructions: &[Instruction]) -> BFieldElement {
        let Some(current_instruction) = instructions.get(self.instruction_pointer) else {
            return bfe!(0);
        };
        if let Some(argument) = current_instruction.arg() {
            return argument;
        }
        let next_instruction_pointer = self.instruction_pointer + current_instruction.size();
        match instructions.get(next_instruction_pointer) {
            Some(next_instruction) => bfe_from_u32(next_instruction.opcode()),
            None => bfe!(1),
        }
    }

    fn jump_stack_pointer(&self) -> BFieldElement {
        bfe_from_len(self.jump_stack.len())
    }

    fn jump_stack_origin(&self) -> BFieldElement {
        let maybe_origin = self.jump_stack.last().map(|(o, _d)| *o);
        maybe_origin.unwrap_or_else(BFieldElement::zero)
    }

    fn jump_stack_destination(&self) -> BFieldElement {
        let maybe_destination = self.jump_stack.last().map(|(_o, d)| *d);
        maybe_destination.unwrap_or_else(BFieldElement::zero)
    }

    pub fn current_instruction(&self) -> InstructionResult<Instruction> {
        let instructions = &self.program.instructions;
        let maybe_current_instruction = instructions.get(self.instruction_pointer).copied();
        maybe_current_instruction.ok_or(InstructionError::InstructionPointerOverflow)
    }

    /// Return the next instruction on the tape, skipping arguments.
    ///
    /// Note that this is not necessarily the next instruction to execute, since
    /// the current instruction could be a jump, but it is either
    /// `program.instructions[ip + 1]` or `program.instructions[ip + 2]`,
    /// depending on whether the current instruction takes an argument.
    pub fn next_instruction(&self) -> InstructionResult<Instruction> {
        let current_instruction = self.current_instruction()?;
        let next_instruction_pointer = self.instruction_pointer + current_instruction.size();
        let instructions = &self.program.instructions;
        let maybe_next_instruction = instructions.get(next_instruction_pointer).copied();
        maybe_next_instruction.ok_or(InstructionError::InstructionPointerOverflow)
    }

    #[inline]
    fn jump_stack_pop(&mut self) -> StepResult<(BFieldElement, BFieldElement)> {
        let entry = self.jump_stack.pop();
        entry.ok_or_else(|| InstructionError::JumpStackIsEmpty.into())
    }

    #[inline]
    fn jump_stack_peek(&mut self) -> StepResult<(BFieldElement, BFieldElement)> {
        let entry = self.jump_stack.last().copied();
        entry.ok_or_else(|| InstructionError::JumpStackIsEmpty.into())
    }

    #[inline]
    fn pop_secret_digest(&mut self) -> StepResult<[BFieldElement; Digest::LEN]> {
        let Some(digest) = self.secret_digests.pop_front() else {
            return Err(InstructionError::EmptySecretDigestInput.into());
        };
        Ok(digest.values())
    }

    /// Run Triton VM on this state to completion, or until an error occurs.
    pub fn run(&mut self) -> InstructionResult<()> {
        let mut fast_forward = FastForward::new(&self.ram);
        let result = self.run_in(&mut fast_forward);
        fast_forward.write_modified_ram_to(&mut self.ram);
        Ok(result?)
    }

    /// Like [`Self::run`], in the given [`Environment`].
    fn run_in<E: Environment>(&mut self, environment: &mut E) -> StepResult<()> {
        let instructions = std::mem::take(&mut self.program.instructions);
        let mut result = Ok(());
        while !self.halting && result.is_ok() {
            result = self.step_through(&instructions, environment);
        }
        self.program.instructions = instructions;
        result
    }

    fn contextualized_assertion_error(
        &self,
        expected: BFieldElement,
        actual: BFieldElement,
    ) -> AssertionError {
        let current_address =
            u64::try_from(self.instruction_pointer).expect("usize should fit in u64");

        let error = AssertionError::new(expected, actual);
        if let Some(context) = self.program.assertion_context_at(current_address) {
            error.with_context(context)
        } else {
            error
        }
    }
}

impl Display for VMState {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        use ProcessorMainColumn as ProcCol;

        let display_instruction = |instruction: Instruction| {
            if let Instruction::Call(address) = instruction {
                format!("call {}", self.program.label_for_address(address.value()))
            } else {
                instruction.to_string()
            }
        };

        let instruction = self
            .current_instruction()
            .map_or_else(|_| "--".to_string(), display_instruction)
            .chars()
            .take(54)
            .collect::<String>();

        let total_width = 103;
        let tab_width = instruction.chars().count().max(8);
        let clk_width = 17;
        let register_width = 20;
        let buffer_width = total_width - tab_width - clk_width - 7;

        let print_row = |f: &mut Formatter, s: String| writeln!(f, "│ {s: <total_width$} │");
        let print_blank_row = |f: &mut Formatter| print_row(f, String::new());
        let print_section_separator = |f: &mut Formatter| writeln!(f, "├─{:─<total_width$}─┤", "");

        let row = self.to_processor_row();

        let register =
            |col: ProcCol| format!("{:>register_width$}", row[col.main_index()].to_string());
        let multi_register = |regs: [_; 4]| regs.map(register).join(" | ");

        writeln!(f)?;
        writeln!(f, " ╭─{:─<tab_width$}─╮", "")?;
        writeln!(f, " │ {instruction: <tab_width$} │")?;
        writeln!(
            f,
            "╭┴─{:─<tab_width$}─┴─{:─<buffer_width$}─┬─{:─>clk_width$}─╮",
            "", "", ""
        )?;

        let ip = register(ProcCol::IP);
        let ci = register(ProcCol::CI);
        let nia = register(ProcCol::NIA);
        let jsp = register(ProcCol::JSP);
        let jso = register(ProcCol::JSO);
        let jsd = register(ProcCol::JSD);
        let osp = register(ProcCol::OpStackPointer);
        let clk = row[ProcCol::CLK.main_index()].to_string();
        let clk = clk.trim_start_matches('0');

        let first_line = format!("ip:   {ip} ╷ ci:   {ci} ╷ nia: {nia} │ {clk: >clk_width$}");
        print_row(f, first_line)?;
        writeln!(
            f,
            "│ jsp:  {jsp} │ jso:  {jso} │ jsd: {jsd} ╰─{:─>clk_width$}─┤",
            "",
        )?;
        print_row(f, format!("osp:  {osp} ╵"))?;
        print_blank_row(f)?;

        let st_00_03 = multi_register([ProcCol::ST0, ProcCol::ST1, ProcCol::ST2, ProcCol::ST3]);
        let st_04_07 = multi_register([ProcCol::ST4, ProcCol::ST5, ProcCol::ST6, ProcCol::ST7]);
        let st_08_11 = multi_register([ProcCol::ST8, ProcCol::ST9, ProcCol::ST10, ProcCol::ST11]);
        let st_12_15 = multi_register([ProcCol::ST12, ProcCol::ST13, ProcCol::ST14, ProcCol::ST15]);

        print_row(f, format!("st0-3:    [ {st_00_03} ]"))?;
        print_row(f, format!("st4-7:    [ {st_04_07} ]"))?;
        print_row(f, format!("st8-11:   [ {st_08_11} ]"))?;
        print_row(f, format!("st12-15:  [ {st_12_15} ]"))?;
        print_blank_row(f)?;

        let hv_00_03_line = format!(
            "hv0-3:    [ {} ]",
            multi_register([ProcCol::HV0, ProcCol::HV1, ProcCol::HV2, ProcCol::HV3])
        );
        let hv_04_05_line = format!(
            "hv4-5:    [ {} | {} ]",
            register(ProcCol::HV4),
            register(ProcCol::HV5),
        );
        print_row(f, hv_00_03_line)?;
        print_row(f, hv_04_05_line)?;

        let ib_registers = [
            ProcCol::IB6,
            ProcCol::IB5,
            ProcCol::IB4,
            ProcCol::IB3,
            ProcCol::IB2,
            ProcCol::IB1,
            ProcCol::IB0,
        ]
        .map(|reg| row[reg.main_index()])
        .map(|bfe| format!("{bfe:>2}"))
        .join(" | ");
        print_row(f, format!("ib6-0:    [ {ib_registers} ]"))?;

        print_section_separator(f)?;
        if let Some(ref sponge) = self.sponge {
            let sponge_state_slice = |idxs: Range<usize>| {
                idxs.map(|i| sponge.state[i].value())
                    .map(|ss| format!("{ss:>register_width$}"))
                    .join(" | ")
            };

            print_row(f, format!("sp0-3:    [ {} ]", sponge_state_slice(0..4)))?;
            print_row(f, format!("sp4-7:    [ {} ]", sponge_state_slice(4..8)))?;
            print_row(f, format!("sp8-11:   [ {} ]", sponge_state_slice(8..12)))?;
            print_row(f, format!("sp12-15:  [ {} ]", sponge_state_slice(12..16)))?;
        } else {
            let uninit_msg = format!("{:^total_width$}", "-- sponge is not initialized --");
            print_row(f, uninit_msg)?;
        };

        print_section_separator(f)?;
        if self.jump_stack.is_empty() {
            print_row(f, format!("{:^total_width$}", "-- jump stack is empty --"))?;
        } else {
            let idx_width = 3;
            let max_label_width = total_width - idx_width - 2; // for `: `

            for (idx, &(_, address)) in self.jump_stack.iter().rev().enumerate() {
                let label = self.program.label_for_address(address.value());
                let label = label.chars().take(max_label_width).collect::<String>();
                print_row(f, format!("{idx:>idx_width$}: {label}"))?;
                print_row(f, format!("        at {address}"))?;
            }
        }

        if self.halting {
            print_section_separator(f)?;
            print_row(f, format!("{:^total_width$}", "! halting !"))?;
        }

        writeln!(f, "╰─{:─<total_width$}─╯", "")
    }
}

#[derive(Debug, Default, Clone, Eq, PartialEq, BFieldCodec, Arbitrary)]
pub struct PublicInput {
    pub individual_tokens: Vec<BFieldElement>,
}

impl From<Vec<BFieldElement>> for PublicInput {
    fn from(individual_tokens: Vec<BFieldElement>) -> Self {
        Self::new(individual_tokens)
    }
}

impl From<PublicInput> for Vec<BFieldElement> {
    fn from(value: PublicInput) -> Self {
        value.individual_tokens
    }
}

impl From<&Vec<BFieldElement>> for PublicInput {
    fn from(tokens: &Vec<BFieldElement>) -> Self {
        Self::new(tokens.to_owned())
    }
}

impl<const N: usize> From<[BFieldElement; N]> for PublicInput {
    fn from(tokens: [BFieldElement; N]) -> Self {
        Self::new(tokens.to_vec())
    }
}

impl From<&[BFieldElement]> for PublicInput {
    fn from(tokens: &[BFieldElement]) -> Self {
        Self::new(tokens.to_vec())
    }
}

impl Deref for PublicInput {
    type Target = [BFieldElement];

    fn deref(&self) -> &Self::Target {
        &self.individual_tokens
    }
}

impl PublicInput {
    pub fn new(individual_tokens: Vec<BFieldElement>) -> Self {
        Self { individual_tokens }
    }
}

/// All sources of non-determinism for a program. This includes elements that
/// can be read using instruction `divine`, digests that can be read using
/// instruction `merkle_step`, and an initial state of random-access memory.
#[derive(Debug, Default, Clone, Eq, PartialEq, Serialize, Deserialize, Arbitrary)]
pub struct NonDeterminism {
    pub individual_tokens: Vec<BFieldElement>,
    pub digests: Vec<Digest>,
    pub ram: HashMap<BFieldElement, BFieldElement>,
}

impl From<Vec<BFieldElement>> for NonDeterminism {
    fn from(tokens: Vec<BFieldElement>) -> Self {
        Self::new(tokens)
    }
}

impl From<&Vec<BFieldElement>> for NonDeterminism {
    fn from(tokens: &Vec<BFieldElement>) -> Self {
        Self::new(tokens.to_owned())
    }
}

impl<const N: usize> From<[BFieldElement; N]> for NonDeterminism {
    fn from(tokens: [BFieldElement; N]) -> Self {
        Self::new(tokens.to_vec())
    }
}

impl From<&[BFieldElement]> for NonDeterminism {
    fn from(tokens: &[BFieldElement]) -> Self {
        Self::new(tokens.to_vec())
    }
}

impl NonDeterminism {
    pub fn new<V: Into<Vec<BFieldElement>>>(individual_tokens: V) -> Self {
        Self {
            individual_tokens: individual_tokens.into(),
            digests: vec![],
            ram: HashMap::new(),
        }
    }

    #[must_use]
    pub fn with_digests<V: Into<Vec<Digest>>>(mut self, digests: V) -> Self {
        self.digests = digests.into();
        self
    }

    #[must_use]
    pub fn with_ram<H: Into<HashMap<BFieldElement, BFieldElement>>>(mut self, ram: H) -> Self {
        self.ram = ram.into();
        self
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use std::ops::BitAnd;
    use std::ops::BitXor;

    use assert2::assert;
    use assert2::let_assert;
    use isa::instruction::ALL_INSTRUCTIONS;
    use isa::instruction::AnInstruction;
    use isa::instruction::LabelledInstruction;
    use isa::op_stack::NUM_OP_STACK_REGISTERS;
    use isa::program::Program;
    use isa::triton_asm;
    use isa::triton_instr;
    use isa::triton_program;
    use itertools::izip;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;
    use rand::Rng;
    use rand::RngExt;
    use rand::rngs::ThreadRng;
    use strum::EnumCount;
    use strum::EnumIter;
    use twenty_first::math::other::random_elements;

    use super::*;
    use crate::shared_tests::LeavedMerkleTreeTestData;
    use crate::shared_tests::TestableProgram;
    use crate::stark::Stark;
    use crate::stark::tests::program_executing_every_instruction;
    use crate::tests::proptest;
    use crate::tests::test;

    #[macro_rules_attr::apply(test)]
    fn instructions_act_on_op_stack_as_indicated() {
        for test_instruction in ALL_INSTRUCTIONS {
            let (program, stack_size_before_test_instruction) =
                construct_test_program_for_instruction(test_instruction);
            let public_input = PublicInput::from(bfe_array![0]);
            let mock_digests = [Digest::default()];
            let non_determinism = NonDeterminism::from(bfe_array![0]).with_digests(mock_digests);

            let mut vm_state = VMState::new(program, public_input, non_determinism);
            let_assert!(Ok(()) = vm_state.run());
            let stack_size_after_test_instruction = vm_state.op_stack.len();

            let stack_size_difference = (stack_size_after_test_instruction as i32)
                - (stack_size_before_test_instruction as i32);
            assert!(
                test_instruction.op_stack_size_influence() == stack_size_difference,
                "{test_instruction}"
            );
        }
    }

    /// The only instructions for which the stack can be too shallow are those
    /// that shrink it. They must not change anything if it is.
    #[macro_rules_attr::apply(test)]
    fn instructions_fail_on_too_shallow_stack_without_changing_the_state() {
        // a call's destination cannot be written as an address
        let is_no_call = |instruction: &Instruction| !matches!(instruction, Instruction::Call(_));
        for test_instruction in ALL_INSTRUCTIONS.into_iter().filter(is_no_call) {
            for num_push_instructions in 0..=tip5::RATE {
                let push_instructions = triton_asm![push 1; num_push_instructions];
                let program = triton_program!(sponge_init {&push_instructions} {test_instruction});
                let public_input = PublicInput::from(bfe_array![0; 5]);
                let non_determinism =
                    NonDeterminism::from(bfe_array![0; 5]).with_digests([Digest::default()]);

                let mut vm_state = VMState::new(program, public_input, non_determinism);
                for _ in 0..=num_push_instructions {
                    let_assert!(Ok(_) = vm_state.step());
                }
                let state_before_test_instruction = vm_state.clone();
                let is_too_shallow = matches!(
                    vm_state.step(),
                    Err(InstructionError::OpStackError(OpStackError::TooShallow))
                );

                let stack_size_influence = test_instruction.op_stack_size_influence();
                let must_be_too_shallow = num_push_instructions as i32 + stack_size_influence < 0;
                assert!(
                    must_be_too_shallow == is_too_shallow,
                    "{test_instruction} after {num_push_instructions} push instructions"
                );
                if is_too_shallow {
                    assert!(
                        state_before_test_instruction == vm_state,
                        "{test_instruction}"
                    );
                }
            }
        }
    }

    #[macro_rules_attr::apply(test)]
    fn co_processor_calls_of_merkle_step_mem_come_in_the_usual_order() {
        let TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = test_program_for_merkle_step_mem_right_sibling();
        let mut vm_state = VMState::new(program, public_input, non_determinism);
        while vm_state.current_instruction() != Ok(Instruction::MerkleStepMem) {
            let_assert!(Ok(_) = vm_state.step());
        }

        let_assert!(Ok(co_processor_calls) = vm_state.step());
        let_assert!(
            [
                CoProcessorCall::Tip5Trace(Instruction::Hash, _),
                CoProcessorCall::U32(_),
                ram_calls @ ..
            ] = &co_processor_calls[..]
        );
        assert!(Digest::LEN == ram_calls.len());
        for (i, ram_call) in ram_calls.iter().enumerate() {
            let_assert!(CoProcessorCall::Ram(ram_call) = ram_call);
            assert!(bfe!(1337 + i as u64) == ram_call.ram_pointer);
            assert!(!ram_call.is_write);
        }
    }

    fn construct_test_program_for_instruction(
        instruction: AnInstruction<BFieldElement>,
    ) -> (Program, usize) {
        if matches!(
            instruction,
            Instruction::Call(_)
                | Instruction::Return
                | Instruction::Recurse
                | Instruction::RecurseOrReturn
        ) {
            // need jump stack setup
            let program = test_program_for_call_recurse_return().program;
            let stack_size = NUM_OP_STACK_REGISTERS;
            (program, stack_size)
        } else {
            let num_push_instructions = 10;
            let push_instructions = triton_asm![push 1; num_push_instructions];
            let program = triton_program!(sponge_init {&push_instructions} {instruction} nop halt);

            let stack_size_when_reaching_test_instruction =
                NUM_OP_STACK_REGISTERS + num_push_instructions;
            (program, stack_size_when_reaching_test_instruction)
        }
    }

    #[macro_rules_attr::apply(proptest)]
    fn from_various_types_to_public_input(#[strategy(arb())] tokens: Vec<BFieldElement>) {
        let public_input = PublicInput::new(tokens.clone());

        assert!(public_input == tokens.clone().into());
        assert!(public_input == (&tokens).into());
        assert!(public_input == tokens[..].into());
        assert!(public_input == (&tokens[..]).into());
        assert!(tokens == <Vec<_>>::from(public_input));

        assert!(PublicInput::new(vec![]) == [].into());
    }

    #[macro_rules_attr::apply(proptest)]
    fn from_various_types_to_non_determinism(#[strategy(arb())] tokens: Vec<BFieldElement>) {
        let non_determinism = NonDeterminism::new(tokens.clone());

        assert!(non_determinism == tokens.clone().into());
        assert!(non_determinism == tokens[..].into());
        assert!(non_determinism == (&tokens[..]).into());

        assert!(NonDeterminism::new(vec![]) == [].into());
    }

    #[macro_rules_attr::apply(test)]
    fn initialise_table() {
        let program = crate::example_programs::GREATEST_COMMON_DIVISOR.clone();
        let stdin = PublicInput::from([42, 56].map(|b| bfe!(b)));
        let secret_in = NonDeterminism::default();
        VM::trace_execution(program, stdin, secret_in).unwrap();
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_gcd() {
        let program = crate::example_programs::GREATEST_COMMON_DIVISOR.clone();
        let stdin = PublicInput::from([42, 56].map(|b| bfe!(b)));
        let secret_in = NonDeterminism::default();
        let_assert!(Ok(stdout) = VM::run(program, stdin, secret_in));

        let output = stdout.iter().map(|o| format!("{o}")).join(", ");
        println!("VM output: [{output}]");

        assert!(bfe!(14) == stdout[0]);
    }

    #[macro_rules_attr::apply(test)]
    fn crash_triton_vm_and_print_vm_error() {
        let crashing_program = triton_program!(push 2 assert halt);
        let_assert!(Err(err) = VM::run(crashing_program, [].into(), [].into()));
        println!("{err}");
    }

    #[macro_rules_attr::apply(test)]
    fn crash_triton_vm_with_non_empty_jump_stack_and_print_vm_error() {
        let crashing_program = triton_program! {
            call foo halt
            foo: call bar return
            bar: push 2 assert return
        };
        let_assert!(Err(err) = VM::run(crashing_program, [].into(), [].into()));
        let err_str = err.to_string();

        let_assert!(Some(bar_pos) = err_str.find("bar"));
        let_assert!(Some(foo_pos) = err_str.find("foo"));
        assert!(bar_pos < foo_pos, "deeper call must be listed higher");

        println!("{err_str}");
    }

    #[macro_rules_attr::apply(test)]
    fn print_various_vm_states() {
        let TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = program_executing_every_instruction();
        let mut state = VMState::new(program, public_input, non_determinism);
        while !state.halting {
            println!("{state}");
            state.step().unwrap();
        }
    }

    #[macro_rules_attr::apply(test)]
    fn print_vm_state_with_long_jump_stack() {
        let labels = [
            "astraldropper_",
            "bongoquest_",
            "cloudmother_",
            "daydream_",
            "essence_",
            "flowerflight_",
            "groovesister_",
            "highride_",
            "meadowdream_",
            "naturesounds_",
            "opaldancer_",
            "peacespirit_",
            "quyhrmfields_",
        ]
        .map(|s| s.repeat(15));

        let crashing_program = triton_program! {
            call {labels[0]}
            {labels[0]}:  call {labels[1]}
            {labels[1]}:  call {labels[2]}
            {labels[2]}:  call {labels[3]}
            {labels[3]}:  call {labels[4]}
            {labels[4]}:  call {labels[5]}
            {labels[5]}:  call {labels[6]}
            {labels[6]}:  call {labels[7]}
            {labels[7]}:  call {labels[8]}
            {labels[8]}:  call {labels[9]}
            {labels[9]}:  call {labels[10]}
            {labels[10]}: call {labels[11]}
            {labels[11]}: call {labels[12]}
            {labels[12]}: nop
        };

        let_assert!(Err(err) = VM::run(crashing_program, [].into(), [].into()));
        println!("{err}");
    }

    pub(crate) fn test_program_hash_nop_nop_lt() -> TestableProgram {
        let push_5_zeros = triton_asm![push 0; 5];
        let program = triton_program! {
            {&push_5_zeros} hash
            nop
            {&push_5_zeros} hash
            nop nop
            {&push_5_zeros} hash
            push 3 push 2 lt assert
            halt
        };
        TestableProgram::new(program)
    }

    pub(crate) fn test_program_for_halt() -> TestableProgram {
        TestableProgram::new(triton_program!(halt))
    }

    pub(crate) fn test_program_for_push_pop_dup_swap_nop() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 1 push 2 pop 1 assert
            push 1 dup  0 assert assert
            push 1 push 2 swap 1 assert pop 1
            nop nop nop halt
        ))
    }

    pub(crate) fn test_program_for_divine() -> TestableProgram {
        TestableProgram::new(triton_program!(divine 1 assert halt)).with_non_determinism([bfe!(1)])
    }

    pub(crate) fn test_program_for_skiz() -> TestableProgram {
        TestableProgram::new(triton_program!(push 1 skiz push 0 skiz assert push 1 skiz halt))
    }

    pub(crate) fn test_program_for_call_recurse_return() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 2
            call label
            pop 1 halt
            label:
                push -1 add dup 0
                skiz
                    recurse
                return
        ))
    }

    pub(crate) fn test_program_for_recurse_or_return() -> TestableProgram {
        TestableProgram::new(triton_program! {
            push 5 swap 5
            push 0 swap 5
            call label
            halt
            label:
                swap 5
                push 1 add
                swap 5
                recurse_or_return
        })
    }

    /// Test helper for property testing instruction `recurse_or_return`.
    ///
    /// The [assembled](Self::assemble) program
    /// - sets up a loop counter,
    /// - populates ST6 with some “iteration terminator”,
    /// - reads successive elements from standard input, and
    /// - compares them to the iteration terminator using `recurse_or_return`.
    ///
    /// The program halts after the loop has run for the expected number of
    /// iterations, crashing the VM if the number of iterations does not match
    /// expectations.
    #[derive(Debug, Clone, Eq, PartialEq, test_strategy::Arbitrary)]
    pub struct ProgramForRecurseOrReturn {
        #[strategy(arb())]
        iteration_terminator: BFieldElement,

        #[strategy(arb())]
        #[filter(#other_iterator_values.iter().all(|&v| v != #iteration_terminator))]
        other_iterator_values: Vec<BFieldElement>,
    }

    impl ProgramForRecurseOrReturn {
        pub fn assemble(self) -> TestableProgram {
            let expected_num_iterations = self.other_iterator_values.len() + 1;

            let program = triton_program! {
                // set up iteration counter
                push 0 hint iteration_counter = stack[0]

                // set up termination condition
                push {self.iteration_terminator}
                swap 6

                call iteration_loop

                // check iteration counter
                push {expected_num_iterations}
                eq assert
                halt

                iteration_loop:
                    // increment iteration counter
                    push 1 add

                    // check loop termination
                    swap 5
                    pop 1
                    read_io 1
                    swap 5
                    recurse_or_return
            };

            let mut input = self.other_iterator_values;
            input.push(self.iteration_terminator);
            TestableProgram::new(program).with_input(input)
        }
    }

    #[macro_rules_attr::apply(proptest)]
    fn property_based_recurse_or_return_program_sanity_check(program: ProgramForRecurseOrReturn) {
        program.assemble().run()?;
    }

    #[macro_rules_attr::apply(test)]
    fn vm_crashes_when_executing_recurse_or_return_with_empty_jump_stack() {
        let program = triton_program!(recurse_or_return halt);
        let_assert!(Err(err) = VM::run(program, PublicInput::default(), NonDeterminism::default()));
        assert!(InstructionError::JumpStackIsEmpty == err.source);
    }

    pub(crate) fn test_program_for_write_mem_read_mem() -> TestableProgram {
        TestableProgram::new(triton_program! {
            push 3 push 1 push 2    // _ 3 1 2
            push 7                  // _ 3 1 2 7
            write_mem 3             // _ 10
            push -1 add             // _ 9
            read_mem 2              // _ 3 1 7
            pop 1                   // _ 3 1
            assert halt             // _ 3
        })
    }

    pub(crate) fn test_program_for_hash() -> TestableProgram {
        let program = triton_program!(
            push 0 // filler to keep the OpStack large enough throughout the program
            push 0 push 0 push 1 push 2 push 3
            hash
            read_io 1 eq assert halt
        );
        let hash_input = bfe_array![3, 2, 1, 0, 0, 0, 0, 0, 0, 0];
        let digest = Tip5::hash_10(&hash_input);
        TestableProgram::new(program).with_input(&digest[..=0])
    }

    /// Helper function that returns code to push a digest to the top of the
    /// stack
    fn push_digest_to_stack_tasm(Digest([d0, d1, d2, d3, d4]): Digest) -> Vec<LabelledInstruction> {
        triton_asm!(push {d4} push {d3} push {d2} push {d1} push {d0})
    }

    pub(crate) fn test_program_for_merkle_step_right_sibling() -> TestableProgram {
        let accumulator_digest = Digest::new(bfe_array![2, 12, 22, 32, 42]);
        let divined_digest = Digest::new(bfe_array![10, 11, 12, 13, 14]);
        let expected_digest = Tip5::hash_pair(divined_digest, accumulator_digest);
        let merkle_tree_node_index = 3;
        let program = triton_program!(
            push {merkle_tree_node_index}
            {&push_digest_to_stack_tasm(accumulator_digest)}
            merkle_step

            {&push_digest_to_stack_tasm(expected_digest)}
            assert_vector pop 5
            assert halt
        );

        let non_determinism = NonDeterminism::default().with_digests(vec![divined_digest]);
        TestableProgram::new(program).with_non_determinism(non_determinism)
    }

    pub(crate) fn test_program_for_merkle_step_left_sibling() -> TestableProgram {
        let accumulator_digest = Digest::new(bfe_array![2, 12, 22, 32, 42]);
        let divined_digest = Digest::new(bfe_array![10, 11, 12, 13, 14]);
        let expected_digest = Tip5::hash_pair(accumulator_digest, divined_digest);
        let merkle_tree_node_index = 2;
        let program = triton_program!(
            push {merkle_tree_node_index}
            {&push_digest_to_stack_tasm(accumulator_digest)}
            merkle_step

            {&push_digest_to_stack_tasm(expected_digest)}
            assert_vector pop 5
            assert halt
        );

        let non_determinism = NonDeterminism::default().with_digests(vec![divined_digest]);
        TestableProgram::new(program).with_non_determinism(non_determinism)
    }

    pub(crate) fn test_program_for_merkle_step_mem_right_sibling() -> TestableProgram {
        let accumulator_digest = Digest::new(bfe_array![2, 12, 22, 32, 42]);
        let sibling_digest = Digest::new(bfe_array![10, 11, 12, 13, 14]);
        let expected_digest = Tip5::hash_pair(sibling_digest, accumulator_digest);
        let auth_path_address = 1337;
        let merkle_tree_node_index = 3;
        let program = triton_program!(
            push {auth_path_address}
            push 0 // dummy
            push {merkle_tree_node_index}
            {&push_digest_to_stack_tasm(accumulator_digest)}
            merkle_step_mem

            {&push_digest_to_stack_tasm(expected_digest)}
            assert_vector pop 5
            assert halt
        );

        let ram = (auth_path_address..)
            .map(BFieldElement::new)
            .zip(sibling_digest.values())
            .collect::<HashMap<_, _>>();
        let non_determinism = NonDeterminism::default().with_ram(ram);
        TestableProgram::new(program).with_non_determinism(non_determinism)
    }

    pub(crate) fn test_program_for_merkle_step_mem_left_sibling() -> TestableProgram {
        let accumulator_digest = Digest::new(bfe_array![2, 12, 22, 32, 42]);
        let sibling_digest = Digest::new(bfe_array![10, 11, 12, 13, 14]);
        let expected_digest = Tip5::hash_pair(accumulator_digest, sibling_digest);
        let auth_path_address = 1337;
        let merkle_tree_node_index = 2;
        let program = triton_program!(
            push {auth_path_address}
            push 0 // dummy
            push {merkle_tree_node_index}
            {&push_digest_to_stack_tasm(accumulator_digest)}
            merkle_step_mem

            {&push_digest_to_stack_tasm(expected_digest)}
            assert_vector pop 5
            assert halt
        );

        let ram = (auth_path_address..)
            .map(BFieldElement::new)
            .zip(sibling_digest.values())
            .collect::<HashMap<_, _>>();
        let non_determinism = NonDeterminism::default().with_ram(ram);
        TestableProgram::new(program).with_non_determinism(non_determinism)
    }

    /// Test helper for property-testing instruction `merkle_step_mem` in a
    /// meaningful context, namely, using
    /// [`MERKLE_TREE_UPDATE`](crate::example_programs::MERKLE_TREE_UPDATE).
    #[derive(Debug, Clone, test_strategy::Arbitrary)]
    pub struct ProgramForMerkleTreeUpdate {
        leaved_merkle_tree: LeavedMerkleTreeTestData,

        #[strategy(0..#leaved_merkle_tree.revealed_indices.len())]
        #[map(|i| #leaved_merkle_tree.revealed_indices[i])]
        revealed_leafs_index: usize,

        #[strategy(arb())]
        new_leaf: Digest,

        #[strategy(arb())]
        auth_path_address: BFieldElement,
    }

    impl ProgramForMerkleTreeUpdate {
        pub fn assemble(self) -> TestableProgram {
            let auth_path = self.authentication_path();
            let leaf_index = self.revealed_leafs_index;
            let merkle_tree = self.leaved_merkle_tree.merkle_tree;

            let ram = (self.auth_path_address.value()..)
                .map(BFieldElement::new)
                .zip(auth_path.iter().flat_map(|digest| digest.values()))
                .collect::<HashMap<_, _>>();
            let non_determinism = NonDeterminism::default().with_ram(ram);

            let old_leaf = Digest::from(self.leaved_merkle_tree.leaves[leaf_index]);
            let old_root = merkle_tree.root();
            let mut public_input =
                bfe_vec![self.auth_path_address, leaf_index, merkle_tree.height()];
            public_input.extend(old_leaf.reversed().values());
            public_input.extend(old_root.reversed().values());
            public_input.extend(self.new_leaf.reversed().values());

            TestableProgram::new(crate::example_programs::MERKLE_TREE_UPDATE.clone())
                .with_input(public_input)
                .with_non_determinism(non_determinism)
        }

        /// Checks whether the [`TestableProgram`] generated through
        /// [`Self::assemble`] can
        /// - be executed without crashing the VM, and
        /// - produces the correct output.
        #[must_use]
        pub fn is_integral(&self) -> bool {
            let inclusion_proof = MerkleTreeInclusionProof {
                tree_height: self.leaved_merkle_tree.merkle_tree.height(),
                indexed_leafs: vec![(self.revealed_leafs_index, self.new_leaf)],
                authentication_structure: self.authentication_path(),
            };

            let new_root = self.clone().assemble().run().unwrap();
            let new_root = Digest(new_root.try_into().unwrap());
            inclusion_proof.verify(new_root)
        }

        /// The authentication path for the leaf at `self.revealed_leafs_index`.
        /// Independent of the leaf's value, _i.e._, is up to date even one the
        /// leaf has been updated.
        fn authentication_path(&self) -> Vec<Digest> {
            self.leaved_merkle_tree
                .merkle_tree
                .authentication_structure(&[self.revealed_leafs_index])
                .unwrap()
        }
    }

    pub(crate) fn test_program_for_assert_vector() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 1 push 2 push 3 push 4 push 5
            push 1 push 2 push 3 push 4 push 5
            assert_vector halt
        ))
    }

    pub(crate) fn test_program_for_sponge_instructions() -> TestableProgram {
        let push_10_zeros = triton_asm![push 0; 10];
        TestableProgram::new(triton_program!(
            sponge_init
            {&push_10_zeros} sponge_absorb
            {&push_10_zeros} sponge_absorb
            sponge_squeeze halt
        ))
    }

    pub(crate) fn test_program_for_sponge_instructions_2() -> TestableProgram {
        let push_5_zeros = triton_asm![push 0; 5];
        let program = triton_program! {
            sponge_init
            sponge_squeeze sponge_absorb
            {&push_5_zeros} hash
            sponge_squeeze sponge_absorb
            halt
        };
        TestableProgram::new(program)
    }

    pub(crate) fn test_program_for_many_sponge_instructions() -> TestableProgram {
        let push_5_zeros = triton_asm![push 0; 5];
        let push_10_zeros = triton_asm![push 0; 10];
        let program = triton_program! {         //  elements on stack
            sponge_init                         //  0
            sponge_squeeze sponge_absorb        //  0
            {&push_10_zeros} sponge_absorb      //  0
            {&push_10_zeros} sponge_absorb      //  0
            sponge_squeeze sponge_squeeze       // 20
            sponge_squeeze sponge_absorb        // 20
            sponge_init sponge_init sponge_init // 20
            sponge_absorb                       // 10
            sponge_init                         // 10
            sponge_squeeze sponge_squeeze       // 30
            sponge_init sponge_squeeze          // 40
            {&push_5_zeros} hash sponge_absorb  // 30
            {&push_5_zeros} hash sponge_squeeze // 40
            {&push_5_zeros} hash sponge_absorb  // 30
            {&push_5_zeros} hash sponge_squeeze // 40
            sponge_init                         // 40
            sponge_absorb sponge_absorb         // 20
            sponge_absorb sponge_absorb         //  0
            {&push_10_zeros} sponge_absorb      //  0
            {&push_10_zeros} sponge_absorb      //  0
            {&push_10_zeros} sponge_absorb      //  0
            halt
        };
        TestableProgram::new(program)
    }

    pub(crate) fn property_based_test_program_for_assert_vector() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let st: [BFieldElement; 5] = rng.random();

        let program = triton_program!(
            push {st[0]} push {st[1]} push {st[2]} push {st[3]} push {st[4]}
            read_io 5 assert_vector halt
        );

        TestableProgram::new(program).with_input(st)
    }

    /// Test helper for [`ProgramForSpongeAndHashInstructions`].
    #[derive(Debug, Copy, Clone, Eq, PartialEq, EnumCount, EnumIter, test_strategy::Arbitrary)]
    enum SpongeAndHashInstructions {
        SpongeInit,
        SpongeAbsorb(#[strategy(arb())] [BFieldElement; tip5::RATE]),
        SpongeAbsorbMem(#[strategy(arb())] BFieldElement),
        SpongeSqueeze,
        Hash(#[strategy(arb())] [BFieldElement; tip5::RATE]),
    }

    impl SpongeAndHashInstructions {
        fn to_vm_instruction_sequence(self) -> Vec<Instruction> {
            let push_array =
                |a: [_; tip5::RATE]| a.into_iter().rev().map(Instruction::Push).collect_vec();

            match self {
                Self::SpongeInit => vec![Instruction::SpongeInit],
                Self::SpongeAbsorb(input) => {
                    [push_array(input), vec![Instruction::SpongeAbsorb]].concat()
                }
                Self::SpongeAbsorbMem(ram_pointer) => {
                    vec![Instruction::Push(ram_pointer), Instruction::SpongeAbsorbMem]
                }
                Self::SpongeSqueeze => vec![Instruction::SpongeSqueeze],
                Self::Hash(input) => [push_array(input), vec![Instruction::Hash]].concat(),
            }
        }

        fn execute(self, sponge: &mut Tip5, ram: &HashMap<BFieldElement, BFieldElement>) {
            let ram_read = |p| ram.get(&p).copied().unwrap_or_else(|| bfe!(0));
            let ram_read_array = |p| {
                let ram_reads = (0..tip5::RATE as u32).map(|i| ram_read(p + bfe!(i)));
                ram_reads.collect_vec().try_into().unwrap()
            };

            match self {
                Self::SpongeInit => *sponge = Tip5::init(),
                Self::SpongeAbsorb(input) => sponge.absorb(input),
                Self::SpongeAbsorbMem(ram_pointer) => sponge.absorb(ram_read_array(ram_pointer)),
                Self::SpongeSqueeze => _ = sponge.squeeze(),
                Self::Hash(_) => (), // no effect on Sponge
            }
        }
    }

    /// Test helper for arbitrary sequences of hashing-related instructions.
    #[derive(Debug, Clone, Eq, PartialEq, test_strategy::Arbitrary)]
    pub struct ProgramForSpongeAndHashInstructions {
        instructions: Vec<SpongeAndHashInstructions>,

        #[strategy(arb())]
        ram: HashMap<BFieldElement, BFieldElement>,
    }

    impl ProgramForSpongeAndHashInstructions {
        pub fn assemble(self) -> TestableProgram {
            let mut sponge = Tip5::init();
            for instruction in &self.instructions {
                instruction.execute(&mut sponge, &self.ram);
            }
            let expected_rate = sponge.squeeze();
            let non_determinism = NonDeterminism::default().with_ram(self.ram);

            let sponge_and_hash_instructions = self
                .instructions
                .into_iter()
                .flat_map(|i| i.to_vm_instruction_sequence())
                .collect_vec();
            let output_equality_assertions =
                vec![triton_asm![read_io 1 eq assert]; tip5::RATE].concat();

            let program = triton_program! {
                sponge_init
                {&sponge_and_hash_instructions}
                sponge_squeeze
                {&output_equality_assertions}
                halt
            };

            TestableProgram::new(program)
                .with_input(expected_rate)
                .with_non_determinism(non_determinism)
        }
    }

    #[macro_rules_attr::apply(proptest)]
    fn property_based_sponge_and_hash_instructions_program_sanity_check(
        program: ProgramForSpongeAndHashInstructions,
    ) {
        program.assemble().run()?;
    }

    pub(crate) fn test_program_for_add_mul_invert() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push  2 push -1 add assert
            push -1 push -1 mul assert
            push  5 addi -4 assert
            push  3 dup 0 invert mul assert
            halt
        ))
    }

    pub(crate) fn property_based_test_program_for_split() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let st0 = rng.next_u64() % BFieldElement::P;
        let hi = st0 >> 32;
        let lo = st0 & 0xffff_ffff;

        let program =
            triton_program!(push {st0} split read_io 1 eq assert read_io 1 eq assert halt);
        TestableProgram::new(program).with_input(bfe_array![lo, hi])
    }

    pub(crate) fn test_program_for_eq() -> TestableProgram {
        let input = bfe_array![42];
        TestableProgram::new(triton_program!(read_io 1 divine 1 eq assert halt))
            .with_input(input)
            .with_non_determinism(input)
    }

    pub(crate) fn property_based_test_program_for_eq() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let st0 = rng.next_u64() % BFieldElement::P;
        let input = bfe_array![st0];

        let program =
            triton_program!(push {st0} dup 0 read_io 1 eq assert dup 0 divine 1 eq assert halt);
        TestableProgram::new(program)
            .with_input(input)
            .with_non_determinism(input)
    }

    pub(crate) fn test_program_for_lsb() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 3 call lsb assert assert halt
            lsb:
                push 2 swap 1 div_mod return
        ))
    }

    pub(crate) fn property_based_test_program_for_lsb() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let st0 = rng.next_u32();
        let lsb = st0 % 2;
        let st0_shift_right = st0 >> 1;

        let program = triton_program!(
            push {st0} call lsb read_io 1 eq assert read_io 1 eq assert halt
            lsb:
                push 2 swap 1 div_mod return
        );
        TestableProgram::new(program).with_input([lsb, st0_shift_right].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_0_lt_0() -> TestableProgram {
        TestableProgram::new(triton_program!(push 0 push 0 lt halt))
    }

    pub(crate) fn test_program_for_lt() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 5 push 2 lt assert push 2 push 5 lt push 0 eq assert halt
        ))
    }

    pub(crate) fn property_based_test_program_for_lt() -> TestableProgram {
        let mut rng = ThreadRng::default();

        let st1_0 = rng.next_u32();
        let st0_0 = rng.next_u32();
        let result_0 = match st0_0 < st1_0 {
            true => 1,
            false => 0,
        };

        let st1_1 = rng.next_u32();
        let st0_1 = rng.next_u32();
        let result_1 = match st0_1 < st1_1 {
            true => 1,
            false => 0,
        };

        let program = triton_program!(
            push {st1_0} push {st0_0} lt read_io 1 eq assert
            push {st1_1} push {st0_1} lt read_io 1 eq assert halt
        );
        TestableProgram::new(program).with_input([result_0, result_1].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_for_and() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 5 push 3 and assert push 12 push 5 and push 4 eq assert halt
        ))
    }

    pub(crate) fn property_based_test_program_for_and() -> TestableProgram {
        let mut rng = ThreadRng::default();

        let st1_0 = rng.next_u32();
        let st0_0 = rng.next_u32();
        let result_0 = st0_0.bitand(st1_0);

        let st1_1 = rng.next_u32();
        let st0_1 = rng.next_u32();
        let result_1 = st0_1.bitand(st1_1);

        let program = triton_program!(
            push {st1_0} push {st0_0} and read_io 1 eq assert
            push {st1_1} push {st0_1} and read_io 1 eq assert halt
        );
        TestableProgram::new(program).with_input([result_0, result_1].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_for_xor() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 7 push 6 xor assert push 5 push 12 xor push 9 eq assert halt
        ))
    }

    pub(crate) fn property_based_test_program_for_xor() -> TestableProgram {
        let mut rng = ThreadRng::default();

        let st1_0 = rng.next_u32();
        let st0_0 = rng.next_u32();
        let result_0 = st0_0.bitxor(st1_0);

        let st1_1 = rng.next_u32();
        let st0_1 = rng.next_u32();
        let result_1 = st0_1.bitxor(st1_1);

        let program = triton_program!(
            push {st1_0} push {st0_0} xor read_io 1 eq assert
            push {st1_1} push {st0_1} xor read_io 1 eq assert halt
        );
        TestableProgram::new(program).with_input([result_0, result_1].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_for_log2floor() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push  1 log_2_floor push  0 eq assert
            push  2 log_2_floor push  1 eq assert
            push  3 log_2_floor push  1 eq assert
            push  4 log_2_floor push  2 eq assert
            push  7 log_2_floor push  2 eq assert
            push  8 log_2_floor push  3 eq assert
            push 15 log_2_floor push  3 eq assert
            push 16 log_2_floor push  4 eq assert
            push 31 log_2_floor push  4 eq assert
            push 32 log_2_floor push  5 eq assert
            push 33 log_2_floor push  5 eq assert
            push 4294967295 log_2_floor push 31 eq assert halt
        ))
    }

    pub(crate) fn property_based_test_program_for_log2floor() -> TestableProgram {
        let mut rng = ThreadRng::default();

        let st0_0 = rng.next_u32();
        let l2f_0 = st0_0.ilog2();

        let st0_1 = rng.next_u32();
        let l2f_1 = st0_1.ilog2();

        let program = triton_program!(
            push {st0_0} log_2_floor read_io 1 eq assert
            push {st0_1} log_2_floor read_io 1 eq assert halt
        );
        TestableProgram::new(program).with_input([l2f_0, l2f_1].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_for_pow() -> TestableProgram {
        TestableProgram::new(triton_program!(
            // push [exponent] push [base] pow push [result] eq assert
            push  0 push 0 pow push    1 eq assert
            push  0 push 1 pow push    1 eq assert
            push  0 push 2 pow push    1 eq assert
            push  1 push 0 pow push    0 eq assert
            push  2 push 0 pow push    0 eq assert
            push  2 push 5 pow push   25 eq assert
            push  5 push 2 pow push   32 eq assert
            push 10 push 2 pow push 1024 eq assert
            push  3 push 3 pow push   27 eq assert
            push  3 push 5 pow push  125 eq assert
            push  9 push 7 pow push 40353607 eq assert
            push 3040597274 push 05218640216028681988 pow push 11160453713534536216 eq assert
            push 2378067562 push 13711477740065654150 pow push 06848017529532358230 eq assert
            push  129856251 push 00218966585049330803 pow push 08283208434666229347 eq assert
            push 1657936293 push 04999758396092641065 pow push 11426020017566937356 eq assert
            push 3474149688 push 05702231339458623568 pow push 02862889945380025510 eq assert
            push 2243935791 push 09059335263701504667 pow push 04293137302922963369 eq assert
            push 1783029319 push 00037306102533222534 pow push 10002149917806048099 eq assert
            push 3608140376 push 17716542154416103060 pow push 11885601801443303960 eq assert
            push 1220084884 push 07207865095616988291 pow push 05544378138345942897 eq assert
            push 3539668245 push 13491612301110950186 pow push 02612675697712040250 eq assert
            halt
        ))
    }

    pub(crate) fn property_based_test_program_for_pow() -> TestableProgram {
        let mut rng = ThreadRng::default();

        let base_0: BFieldElement = rng.random();
        let exp_0 = rng.next_u32();
        let result_0 = base_0.mod_pow_u32(exp_0);

        let base_1: BFieldElement = rng.random();
        let exp_1 = rng.next_u32();
        let result_1 = base_1.mod_pow_u32(exp_1);

        let program = triton_program!(
            push {exp_0} push {base_0} pow read_io 1 eq assert
            push {exp_1} push {base_1} pow read_io 1 eq assert halt
        );
        TestableProgram::new(program).with_input([result_0, result_1])
    }

    pub(crate) fn test_program_for_div_mod() -> TestableProgram {
        TestableProgram::new(triton_program!(push 2 push 3 div_mod assert assert halt))
    }

    pub(crate) fn property_based_test_program_for_div_mod() -> TestableProgram {
        let mut rng = ThreadRng::default();

        let denominator = rng.next_u32();
        let numerator = rng.next_u32();
        let quotient = numerator / denominator;
        let remainder = numerator % denominator;

        let program = triton_program!(
            push {denominator} push {numerator} div_mod read_io 1 eq assert read_io 1 eq assert halt
        );
        TestableProgram::new(program).with_input([remainder, quotient].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_for_starting_with_pop_count() -> TestableProgram {
        TestableProgram::new(triton_program!(pop_count dup 0 push 0 eq assert halt))
    }

    pub(crate) fn test_program_for_pop_count() -> TestableProgram {
        TestableProgram::new(triton_program!(push 10 pop_count push 2 eq assert halt))
    }

    pub(crate) fn property_based_test_program_for_pop_count() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let st0 = rng.next_u32();
        let pop_count = st0.count_ones();
        let program = triton_program!(push {st0} pop_count read_io 1 eq assert halt);
        TestableProgram::new(program).with_input(bfe_array![pop_count])
    }

    pub(crate) fn property_based_test_program_for_is_u32() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let st0_u32 = rng.next_u32();
        let st0_not_u32 = (u64::from(rng.next_u32()) << 32) + u64::from(rng.next_u32());
        let program = triton_program!(
            push {st0_u32} call is_u32 assert
            push {st0_not_u32} call is_u32 push 0 eq assert halt
            is_u32:
                 split pop 1 push 0 eq return
        );
        TestableProgram::new(program)
    }

    pub(crate) fn property_based_test_program_for_random_ram_access() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let num_memory_accesses = rng.random_range(10..50);
        let memory_addresses: Vec<BFieldElement> = random_elements(num_memory_accesses);
        let mut memory_values: Vec<BFieldElement> = random_elements(num_memory_accesses);
        let mut instructions = vec![];

        // Read some memory before first write to ensure that the memory is
        // initialized with 0s. Not all addresses are read to have different
        // access patterns:
        // - Some addresses are read before written to.
        // - Other addresses are written to before read.
        for address in memory_addresses.iter().take(num_memory_accesses / 4) {
            instructions.extend(triton_asm!(push {address} read_mem 1 pop 1 push 0 eq assert));
        }

        // Write everything to RAM.
        for (address, value) in memory_addresses.iter().zip_eq(memory_values.iter()) {
            instructions.extend(triton_asm!(push {value} push {address} write_mem 1 pop 1));
        }

        // Read back in random order and check that the values did not change.
        let mut reading_permutation = (0..num_memory_accesses).collect_vec();
        for i in 0..num_memory_accesses {
            let j = rng.random_range(0..num_memory_accesses);
            reading_permutation.swap(i, j);
        }
        for idx in reading_permutation {
            let address = memory_addresses[idx];
            let value = memory_values[idx];
            instructions
                .extend(triton_asm!(push {address} read_mem 1 pop 1 push {value} eq assert));
        }

        // Overwrite half the values with new ones.
        let mut writing_permutation = (0..num_memory_accesses).collect_vec();
        for i in 0..num_memory_accesses {
            let j = rng.random_range(0..num_memory_accesses);
            writing_permutation.swap(i, j);
        }
        for idx in 0..num_memory_accesses / 2 {
            let address = memory_addresses[writing_permutation[idx]];
            let new_memory_value = rng.random();
            memory_values[writing_permutation[idx]] = new_memory_value;
            instructions
                .extend(triton_asm!(push {new_memory_value} push {address} write_mem 1 pop 1));
        }

        // Read back all, i.e., unchanged and overwritten values in (different
        // from before) random order and check that the values did not change.
        let mut reading_permutation = (0..num_memory_accesses).collect_vec();
        for i in 0..num_memory_accesses {
            let j = rng.random_range(0..num_memory_accesses);
            reading_permutation.swap(i, j);
        }
        for idx in reading_permutation {
            let address = memory_addresses[idx];
            let value = memory_values[idx];
            instructions
                .extend(triton_asm!(push {address} read_mem 1 pop 1 push {value} eq assert));
        }

        let program = triton_program! { { &instructions } halt };
        TestableProgram::new(program)
    }

    /// Sanity check for the relatively complex property-based test for random
    /// RAM access.
    #[macro_rules_attr::apply(test)]
    fn run_dont_prove_property_based_test_for_random_ram_access() {
        let program = property_based_test_program_for_random_ram_access();
        program.run().unwrap();
    }

    #[macro_rules_attr::apply(test)]
    fn can_compute_dot_product_from_uninitialized_ram() {
        let program = triton_program!(xx_dot_step xb_dot_step halt);
        VM::run(program, PublicInput::default(), NonDeterminism::default()).unwrap();
    }

    pub(crate) fn property_based_test_program_for_xx_dot_step() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let n = rng.random_range(0..10);

        let push_xfe = |xfe: XFieldElement| {
            let [c_0, c_1, c_2] = xfe.coefficients;
            triton_asm! { push {c_2} push {c_1} push {c_0} }
        };
        let push_and_write_xfe = |xfe| {
            let push_xfe = push_xfe(xfe);
            triton_asm! {
                {&push_xfe}
                dup 3
                write_mem 3
                swap 1
                pop 1
            }
        };
        let into_write_instructions = |elements: Vec<_>| {
            elements
                .into_iter()
                .flat_map(push_and_write_xfe)
                .collect_vec()
        };

        let vector_one = (0..n).map(|_| rng.random()).collect_vec();
        let vector_two = (0..n).map(|_| rng.random()).collect_vec();
        let inner_product = vector_one
            .iter()
            .zip(&vector_two)
            .map(|(&a, &b)| a * b)
            .sum();
        let push_inner_product = push_xfe(inner_product);

        let push_and_write_vector_one = into_write_instructions(vector_one);
        let push_and_write_vector_two = into_write_instructions(vector_two);
        let many_dotsteps = (0..n).map(|_| triton_instr!(xx_dot_step)).collect_vec();

        let code = triton_program! {
            push 0
            {&push_and_write_vector_one}
            dup 0
            {&push_and_write_vector_two}
            pop 1
            push 0

            {&many_dotsteps}
            pop 2
            push 0 push 0

            {&push_inner_product}
            push 0 push 0
            assert_vector
            halt
        };
        TestableProgram::new(code)
    }

    /// Sanity check
    #[macro_rules_attr::apply(test)]
    fn run_dont_prove_property_based_test_program_for_xx_dot_step() {
        let program = property_based_test_program_for_xx_dot_step();
        program.run().unwrap();
    }

    pub(crate) fn property_based_test_program_for_xb_dot_step() -> TestableProgram {
        let mut rng = ThreadRng::default();
        let n = rng.random_range(0..10);
        let push_xfe = |x: XFieldElement| {
            triton_asm! {
                push {x.coefficients[2]}
                push {x.coefficients[1]}
                push {x.coefficients[0]}
            }
        };
        let push_and_write_xfe = |x: XFieldElement| {
            triton_asm! {
                push {x.coefficients[2]}
                push {x.coefficients[1]}
                push {x.coefficients[0]}
                dup 3
                write_mem 3
                swap 1
                pop 1
            }
        };
        let push_and_write_bfe = |x: BFieldElement| {
            triton_asm! {
                push {x}
                dup 1
                write_mem 1
                swap 1
                pop 1
            }
        };
        let vector_one = (0..n).map(|_| rng.random::<XFieldElement>()).collect_vec();
        let vector_two = (0..n).map(|_| rng.random::<BFieldElement>()).collect_vec();
        let inner_product = vector_one
            .iter()
            .zip(vector_two.iter())
            .map(|(&a, &b)| a * b)
            .sum::<XFieldElement>();
        let push_and_write_vector_one = (0..n)
            .flat_map(|i| push_and_write_xfe(vector_one[i]))
            .collect_vec();
        let push_and_write_vector_two = (0..n)
            .flat_map(|i| push_and_write_bfe(vector_two[i]))
            .collect_vec();
        let push_inner_product = push_xfe(inner_product);
        let many_dotsteps = (0..n).map(|_| triton_instr!(xb_dot_step)).collect_vec();
        let code = triton_program! {
            push 0
            {&push_and_write_vector_one}
            dup 0
            {&push_and_write_vector_two}
            pop 1
            push 0
            swap 1
            {&many_dotsteps}
            pop 1
            pop 1
            push 0
            push 0
            {&push_inner_product}
            push 0
            push 0
            assert_vector
            halt
        };
        TestableProgram::new(code)
    }

    /// Sanity check
    #[macro_rules_attr::apply(test)]
    fn run_dont_prove_property_based_test_program_for_xb_dot_step() {
        let program = property_based_test_program_for_xb_dot_step();
        program.run().unwrap();
    }

    #[macro_rules_attr::apply(proptest)]
    fn negative_property_is_u32(
        #[strategy(arb())]
        #[filter(#st0.value() > u64::from(u32::MAX))]
        st0: BFieldElement,
    ) {
        let program = triton_program!(
            push {st0} call is_u32 assert halt
            is_u32:
                split pop 1 push 0 eq return
        );
        let program = TestableProgram::new(program);
        let_assert!(Err(err) = program.run());
        let_assert!(InstructionError::AssertionFailed(_) = err.source);
    }

    pub(crate) fn test_program_for_split() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push -2 split push 4294967295 eq assert push 4294967294 eq assert
            push -1 split push 0 eq assert push 4294967295 eq assert
            push  0 split push 0 eq assert push 0 eq assert
            push  1 split push 1 eq assert push 0 eq assert
            push  2 split push 2 eq assert push 0 eq assert
            push 4294967297 split assert assert
            halt
        ))
    }

    pub(crate) fn test_program_for_xx_add() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 5 push 6 push 7 push 8 push 9 push 10 xx_add halt
        ))
    }

    pub(crate) fn test_program_for_xx_mul() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 5 push 6 push 7 push 8 push 9 push 10 xx_mul halt
        ))
    }

    pub(crate) fn test_program_for_x_invert() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 5 push 6 push 7 x_invert halt
        ))
    }

    pub(crate) fn test_program_for_xb_mul() -> TestableProgram {
        TestableProgram::new(triton_program!(
            push 5 push 6 push 7 push 8 xb_mul halt
        ))
    }

    pub(crate) fn test_program_for_read_io_write_io() -> TestableProgram {
        let program = triton_program!(
            read_io 1 assert read_io 2 dup 1 dup 1 add write_io 1 mul push 5 write_io 2 halt
        );
        TestableProgram::new(program).with_input([1, 3, 14].map(|b| bfe!(b)))
    }

    pub(crate) fn test_program_claim_in_ram_corresponds_to_currently_running_program()
    -> TestableProgram {
        let program = triton_program! {
            dup 15 dup 15 dup 15 dup 15 dup 15  // _ [own_digest]
            push 4 read_mem 5 pop 1             // _ [own_digest] [claim_digest]
            assert_vector                       // _ [own_digest]
            halt
        };

        let program_digest = program.hash();
        let enumerated_digest_elements = program_digest.values().into_iter().enumerate();
        let initial_ram = enumerated_digest_elements
            .map(|(address, d)| (bfe!(u64::try_from(address).unwrap()), d))
            .collect::<HashMap<_, _>>();
        let non_determinism = NonDeterminism::default().with_ram(initial_ram);

        TestableProgram::new(program).with_non_determinism(non_determinism)
    }

    #[macro_rules_attr::apply(proptest)]
    fn xx_add(
        #[strategy(arb())] left_operand: XFieldElement,
        #[strategy(arb())] right_operand: XFieldElement,
    ) {
        let program = triton_program!(
            push {right_operand.coefficients[2]}
            push {right_operand.coefficients[1]}
            push {right_operand.coefficients[0]}
            push {left_operand.coefficients[2]}
            push {left_operand.coefficients[1]}
            push {left_operand.coefficients[0]}
            xx_add
            write_io 3
            halt
        );
        let actual_stdout = VM::run(program, [].into(), [].into())?;
        let expected_stdout = (left_operand + right_operand).coefficients.to_vec();
        prop_assert_eq!(expected_stdout, actual_stdout);
    }

    #[macro_rules_attr::apply(proptest)]
    fn xx_mul(
        #[strategy(arb())] left_operand: XFieldElement,
        #[strategy(arb())] right_operand: XFieldElement,
    ) {
        let program = triton_program!(
            push {right_operand.coefficients[2]}
            push {right_operand.coefficients[1]}
            push {right_operand.coefficients[0]}
            push {left_operand.coefficients[2]}
            push {left_operand.coefficients[1]}
            push {left_operand.coefficients[0]}
            xx_mul
            write_io 3
            halt
        );
        let actual_stdout = VM::run(program, [].into(), [].into())?;
        let expected_stdout = (left_operand * right_operand).coefficients.to_vec();
        prop_assert_eq!(expected_stdout, actual_stdout);
    }

    #[macro_rules_attr::apply(proptest)]
    fn xinv(
        #[strategy(arb())]
        #[filter(!#operand.is_zero())]
        operand: XFieldElement,
    ) {
        let program = triton_program!(
            push {operand.coefficients[2]}
            push {operand.coefficients[1]}
            push {operand.coefficients[0]}
            x_invert
            write_io 3
            halt
        );
        let actual_stdout = VM::run(program, [].into(), [].into())?;
        let expected_stdout = operand.inverse().coefficients.to_vec();
        prop_assert_eq!(expected_stdout, actual_stdout);
    }

    #[macro_rules_attr::apply(proptest)]
    fn xb_mul(#[strategy(arb())] scalar: BFieldElement, #[strategy(arb())] operand: XFieldElement) {
        let program = triton_program!(
            push {operand.coefficients[2]}
            push {operand.coefficients[1]}
            push {operand.coefficients[0]}
            push {scalar}
            xb_mul
            write_io 3
            halt
        );
        let actual_stdout = VM::run(program, [].into(), [].into())?;
        let expected_stdout = (scalar * operand).coefficients.to_vec();
        prop_assert_eq!(expected_stdout, actual_stdout);
    }

    #[macro_rules_attr::apply(proptest)]
    fn pseudo_sub(
        #[strategy(arb())] minuend: BFieldElement,
        #[strategy(arb())] subtrahend: BFieldElement,
    ) {
        let program = triton_program!(
            push {subtrahend} push {minuend} call sub write_io 1 halt
            sub:
                swap 1 push -1 mul add return
        );
        let actual_stdout = TestableProgram::new(program).run()?;
        let expected_stdout = vec![minuend - subtrahend];

        prop_assert_eq!(expected_stdout, actual_stdout);
    }

    // compile-time assertion
    const _OP_STACK_IS_BIG_ENOUGH: () = std::assert!(2 * Digest::LEN <= OpStackElement::COUNT);

    #[macro_rules_attr::apply(test)]
    fn run_tvm_hello_world() {
        let program = triton_program!(
            push  10 // \n
            push  33 // !
            push 100 // d
            push 108 // l
            push 114 // r
            push 111 // o
            push  87 // W
            push  32 //
            push  44 // ,
            push 111 // o
            push 108 // l
            push 108 // l
            push 101 // e
            push  72 // H
            write_io 5 write_io 5 write_io 4
            halt
        );
        let mut vm_state = VMState::new(program, [].into(), [].into());
        let_assert!(Ok(()) = vm_state.run());
        assert!(BFieldElement::ZERO == vm_state.op_stack[0]);
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_merkle_step_right_sibling() {
        let program = test_program_for_merkle_step_right_sibling();
        let_assert!(Ok(_) = program.run());
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_merkle_step_left_sibling() {
        let program = test_program_for_merkle_step_left_sibling();
        let_assert!(Ok(_) = program.run());
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_merkle_step_mem_right_sibling() {
        let program = test_program_for_merkle_step_mem_right_sibling();
        let_assert!(Ok(_) = program.run());
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_merkle_step_mem_left_sibling() {
        let program = test_program_for_merkle_step_mem_left_sibling();
        let_assert!(Ok(_) = program.run());
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_halt_then_do_stuff() {
        let program = triton_program!(halt push 1 push 2 add invert write_io 5);
        let_assert!(Ok((aet, _)) = VM::trace_execution(program, [].into(), [].into()));

        let_assert!(Some(last_processor_row) = aet.processor_trace.rows().into_iter().next_back());
        let clk_count = last_processor_row[ProcessorMainColumn::CLK.main_index()];
        assert!(BFieldElement::ZERO == clk_count);

        let last_instruction = last_processor_row[ProcessorMainColumn::CI.main_index()];
        assert!(Instruction::Halt.opcode_b() == last_instruction);

        println!("{last_processor_row}");
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_basic_ram_read_write() {
        let program = triton_program!(
            push  8 push  5 write_mem 1 pop 1   // write  8 to address  5
            push 18 push 15 write_mem 1 pop 1   // write 18 to address 15
            push  5         read_mem  1 pop 2   // read from address  5
            push 15         read_mem  1 pop 2   // read from address 15
            push  7 push  5 write_mem 1 pop 1   // write  7 to address  5
            push 15         read_mem  1         // _ 18 14
            push  5         read_mem  1         // _ 18 14 7 4
            halt
        );

        let mut vm_state = VMState::new(program, [].into(), [].into());
        let_assert!(Ok(()) = vm_state.run());
        assert!(4 == vm_state.op_stack[0].value());
        assert!(7 == vm_state.op_stack[1].value());
        assert!(14 == vm_state.op_stack[2].value());
        assert!(18 == vm_state.op_stack[3].value());
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_edgy_ram_writes() {
        let program = triton_program!(
                        //       ┌ stack cannot shrink beyond this point
                        //       ↓
                        // _ 0 0 |
            push 0      // _ 0 0 | 0
            write_mem 1 // _ 0 1 |
            push 5      // _ 0 1 | 5
            swap 1      // _ 0 5 | 1
            push 3      // _ 0 5 | 1 3
            swap 1      // _ 0 5 | 3 1
            pop 1       // _ 0 5 | 3
            write_mem 1 // _ 0 4 |
            push -1 add // _ 0 3 |
            read_mem 1  // _ 0 5 | 2
            swap 2      // _ 2 5 | 0
            pop 1       // _ 2 5 |
            swap 1      // _ 5 2 |
            push 1      // _ 5 2 | 1
            add         // _ 5 3 |
            read_mem 1  // _ 5 5 | 2
            halt
        );

        let mut vm_state = VMState::new(program, [].into(), [].into());
        let_assert!(Ok(()) = vm_state.run());
        assert!(2_u64 == vm_state.op_stack[0].value());
        assert!(5_u64 == vm_state.op_stack[1].value());
        assert!(5_u64 == vm_state.op_stack[2].value());
    }

    #[macro_rules_attr::apply(proptest)]
    fn triton_assembly_merkle_tree_authentication_path_verification(
        leaved_merkle_tree: LeavedMerkleTreeTestData,
    ) {
        let merkle_tree = &leaved_merkle_tree.merkle_tree;
        let auth_path = |&i| merkle_tree.authentication_structure(&[i]).unwrap();

        let revealed_indices = &leaved_merkle_tree.revealed_indices;
        let num_authentication_paths = revealed_indices.len();

        let auth_paths = revealed_indices.iter().flat_map(auth_path).collect_vec();
        let non_determinism = NonDeterminism::default().with_digests(auth_paths);

        let mut public_input = vec![(num_authentication_paths as u64).into()];
        public_input.extend(leaved_merkle_tree.root().reversed().values());
        for &leaf_index in revealed_indices {
            let node_index = (leaf_index + leaved_merkle_tree.num_leaves()) as u64;
            public_input.push(node_index.into());
            let revealed_leaf = leaved_merkle_tree.leaves_as_digests[leaf_index];
            public_input.extend(revealed_leaf.reversed().values());
        }

        let program = crate::example_programs::MERKLE_TREE_AUTHENTICATION_PATH_VERIFY.clone();
        assert!(let Ok(_) = VM::run(program, public_input.into(), non_determinism));
    }

    #[macro_rules_attr::apply(proptest)]
    fn merkle_tree_updating_program_correctly_updates_a_merkle_tree(
        program_for_merkle_tree_update: ProgramForMerkleTreeUpdate,
    ) {
        prop_assert!(program_for_merkle_tree_update.is_integral());
    }

    #[macro_rules_attr::apply(proptest(cases = 10))]
    fn prove_verify_merkle_tree_update(
        program_for_merkle_tree_update: ProgramForMerkleTreeUpdate,
        #[strategy(1_usize..=4)] log_2_fri_expansion_factor: usize,
    ) {
        let stark = Stark::new(Stark::LOW_SECURITY_LEVEL, log_2_fri_expansion_factor);
        program_for_merkle_tree_update
            .assemble()
            .use_stark(stark)
            .prove_and_verify();
    }

    #[macro_rules_attr::apply(proptest)]
    fn run_tvm_get_collinear_y(
        #[strategy(arb())] p0: (BFieldElement, BFieldElement),
        #[strategy(arb())]
        #[filter(#p0.0 != #p1.0)]
        p1: (BFieldElement, BFieldElement),
        #[strategy(arb())] p2_x: BFieldElement,
    ) {
        let p2_y = Polynomial::get_colinear_y(p0, p1, p2_x);

        let get_collinear_y_program = triton_program!(
            read_io 5                       // p0 p1 p2_x
            swap 3 push -1 mul dup 1 add    // dy = p0_y - p1_y
            dup 3 push -1 mul dup 5 add mul // dy·(p2_x - p0_x)
            dup 3 dup 3 push -1 mul add     // dx = p0_x - p1_x
            invert mul add                  // compute result
            swap 3 pop 3                    // leave a clean stack
            write_io 1 halt
        );

        let public_input = vec![p2_x, p1.1, p1.0, p0.1, p0.0];
        let_assert!(Ok(output) = VM::run(get_collinear_y_program, public_input.into(), [].into()));
        prop_assert_eq!(p2_y, output[0]);
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_countdown_from_10() {
        let countdown_program = triton_program!(
            push 10
            call loop

            loop:
                dup 0
                write_io 1
                push -1
                add
                dup 0
                skiz
                  recurse
                write_io 1
                halt
        );

        let_assert!(Ok(standard_out) = VM::run(countdown_program, [].into(), [].into()));
        let expected = (0..=10).map(BFieldElement::new).rev().collect_vec();
        assert!(expected == standard_out);
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_fibonacci() {
        for (input, expected_output) in [(0, 1), (7, 21), (11, 144)] {
            let program = TestableProgram::new(crate::example_programs::FIBONACCI_SEQUENCE.clone())
                .with_input(bfe_array![input]);
            let_assert!(Ok(output) = program.run());
            let_assert!(&[output] = &output[..]);
            assert!(expected_output == output.value(), "input was: {input}");
        }
    }

    #[macro_rules_attr::apply(test)]
    fn run_tvm_swap() {
        let program = triton_program!(push 1 push 2 swap 1 assert write_io 1 halt);
        let_assert!(Ok(standard_out) = VM::run(program, [].into(), [].into()));
        assert!(bfe!(2) == standard_out[0]);
    }

    #[macro_rules_attr::apply(test)]
    fn swap_st0_is_like_no_op() {
        let program = triton_program!(push 42 swap 0 write_io 1 halt);
        let_assert!(Ok(standard_out) = VM::run(program, [].into(), [].into()));
        assert!(bfe!(42) == standard_out[0]);
    }

    #[macro_rules_attr::apply(test)]
    fn read_mem_uninitialized() {
        let program = triton_program!(read_mem 3 halt);
        let_assert!(Ok((aet, _)) = VM::trace_execution(program, [].into(), [].into()));
        assert!(2 == aet.processor_trace.nrows());
    }

    #[macro_rules_attr::apply(test)]
    fn read_non_deterministically_initialized_ram_at_address_0() {
        let program = triton_program!(push 0 read_mem 1 pop 1 write_io 1 halt);

        let mut initial_ram = HashMap::new();
        initial_ram.insert(bfe!(0), bfe!(42));
        let non_determinism = NonDeterminism::default().with_ram(initial_ram);
        let program = TestableProgram::new(program).with_non_determinism(non_determinism);

        let_assert!(Ok(public_output) = program.clone().run());
        let_assert!(&[output] = &public_output[..]);
        assert!(42 == output.value());

        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(proptest(cases = 10))]
    fn read_non_deterministically_initialized_ram_at_random_address(
        #[strategy(arb())] uninitialized_address: BFieldElement,
        #[strategy(arb())]
        #[filter(#uninitialized_address != #initialized_address)]
        initialized_address: BFieldElement,
        #[strategy(arb())] value: BFieldElement,
    ) {
        let program = triton_program!(
            push {uninitialized_address} read_mem 1 pop 1 write_io 1
            push {initialized_address} read_mem 1 pop 1 write_io 1
            halt
        );

        let mut initial_ram = HashMap::new();
        initial_ram.insert(initialized_address, value);
        let non_determinism = NonDeterminism::default().with_ram(initial_ram);
        let program = TestableProgram::new(program).with_non_determinism(non_determinism);

        let_assert!(Ok(public_output) = program.clone().run());
        let_assert!(&[uninit_value, init_value] = &public_output[..]);
        assert!(0 == uninit_value.value());
        assert!(value == init_value);

        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(proptest(cases = 3))]
    fn prove_verify_many_ram_accesses(
        #[strategy(arb())] regions: [BFieldElement; 4],
        #[strategy(vec((any::<bool>(), 0..4_usize, 0..16_usize, arb(), arb()), 4..50))]
        accesses: Vec<(bool, usize, usize, NumberOfWords, [BFieldElement; 5])>,
    ) {
        let mut ram = HashMap::new();
        let mut expected_output = vec![];
        let mut instructions = vec![];
        for (is_write, region, offset, n, values) in accesses {
            let pointer = regions[region] + bfe!(offset);
            if is_write {
                // `write_mem` stores stack element i at address `pointer + i`
                for (i, &value) in values[..n.num_words()].iter().enumerate().rev() {
                    ram.insert(pointer + bfe!(i), value);
                    instructions.extend(triton_asm!(push { value }));
                }
                instructions.extend(triton_asm!(push {pointer} write_mem {n} pop 1));
            } else {
                // `write_io` outputs the value read from the lowest address first
                for i in (0..n.num_words()).rev() {
                    let value = ram.get(&(pointer - bfe!(i))).copied();
                    expected_output.push(value.unwrap_or_default());
                }
                instructions.extend(triton_asm!(push {pointer} read_mem {n} pop 1 write_io {n}));
            }
        }

        let program = triton_program!({&instructions} halt);
        let program = TestableProgram::new(program).use_stark(Stark::low_security());
        let_assert!(Ok(output) = program.clone().run());
        prop_assert_eq!(expected_output, output);
        program.prove_and_verify();
    }

    #[macro_rules_attr::apply(test)]
    fn program_without_halt() {
        let program = triton_program!(nop);
        let_assert!(Err(err) = VM::trace_execution(program, [].into(), [].into()));
        let_assert!(InstructionError::InstructionPointerOverflow = err.source);
    }

    #[macro_rules_attr::apply(test)]
    fn verify_sudoku() {
        let program = crate::example_programs::VERIFY_SUDOKU.clone();
        let sudoku = [
            8, 5, 9, /*  */ 7, 6, 1, /*  */ 4, 2, 3, //
            4, 2, 6, /*  */ 8, 5, 3, /*  */ 7, 9, 1, //
            7, 1, 3, /*  */ 9, 2, 4, /*  */ 8, 5, 6, //
            /************************************ */
            9, 6, 1, /*  */ 5, 3, 7, /*  */ 2, 8, 4, //
            2, 8, 7, /*  */ 4, 1, 9, /*  */ 6, 3, 5, //
            3, 4, 5, /*  */ 2, 8, 6, /*  */ 1, 7, 9, //
            /************************************ */
            5, 3, 4, /*  */ 6, 7, 8, /*  */ 9, 1, 2, //
            6, 7, 2, /*  */ 1, 9, 5, /*  */ 3, 4, 8, //
            1, 9, 8, /*  */ 3, 4, 2, /*  */ 5, 6, 7, //
        ];

        let std_in = PublicInput::from(sudoku.map(|b| bfe!(b)));
        let secret_in = NonDeterminism::default();
        assert!(let Ok(_) = VM::trace_execution(program.clone(), std_in, secret_in));

        // rows and columns adhere to Sudoku rules, boxes do not
        let bad_sudoku = [
            1, 2, 3, /*  */ 4, 5, 7, /*  */ 8, 9, 6, //
            4, 3, 1, /*  */ 5, 2, 9, /*  */ 6, 7, 8, //
            2, 7, 9, /*  */ 6, 1, 3, /*  */ 5, 8, 4, //
            /************************************ */
            7, 6, 5, /*  */ 3, 4, 8, /*  */ 9, 2, 1, //
            5, 1, 4, /*  */ 9, 8, 6, /*  */ 7, 3, 2, //
            6, 8, 2, /*  */ 7, 9, 4, /*  */ 1, 5, 3, //
            /************************************ */
            3, 5, 6, /*  */ 8, 7, 2, /*  */ 4, 1, 9, //
            9, 4, 8, /*  */ 1, 3, 5, /*  */ 2, 6, 7, //
            8, 9, 7, /*  */ 2, 6, 1, /*  */ 3, 4, 5, //
        ];
        let bad_std_in = PublicInput::from(bad_sudoku.map(|b| bfe!(b)));
        let secret_in = NonDeterminism::default();
        let_assert!(Err(err) = VM::trace_execution(program, bad_std_in, secret_in));
        let_assert!(InstructionError::AssertionFailed(_) = err.source);
    }

    fn instruction_does_not_change_vm_state_when_crashing_vm(
        program: TestableProgram,
        num_preparatory_steps: usize,
    ) {
        let mut vm_state = VMState::new(
            program.program,
            program.public_input,
            program.non_determinism,
        );
        for i in 0..num_preparatory_steps {
            assert!(let Ok(_) = vm_state.step(), "failed during step {i}");
        }
        let pre_crash_state = vm_state.clone();
        assert!(let Err(_) = vm_state.step());
        assert!(pre_crash_state == vm_state);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_pop_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { push 0 pop 2 halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_divine_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { divine 1 halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 0);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_assert_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { push 0 assert halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_merkle_step_does_not_change_vm_state_when_crashing_vm_invalid_node_index() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} swap 5 merkle_step halt };
        let nondeterminism = NonDeterminism::default().with_digests([Digest::default()]);
        let program = TestableProgram::new(program).with_non_determinism(nondeterminism);
        instruction_does_not_change_vm_state_when_crashing_vm(program, 2);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_merkle_step_does_not_change_vm_state_when_crashing_vm_no_nd_digests() {
        let valid_u32 = u64::from(u32::MAX);
        let program = triton_program! { push {valid_u32} swap 5 merkle_step halt };
        let program = TestableProgram::new(program);
        instruction_does_not_change_vm_state_when_crashing_vm(program, 2);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_merkle_step_mem_does_not_change_vm_state_when_crashing_vm_invalid_node_index() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} swap 5 merkle_step_mem halt };
        let program = TestableProgram::new(program);
        instruction_does_not_change_vm_state_when_crashing_vm(program, 2);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_assert_vector_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { push 0 push 1 push 0 push 0 push 0 assert_vector halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 5);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_sponge_absorb_does_not_change_vm_state_when_crashing_vm_sponge_uninit() {
        let ten_pushes = triton_asm![push 0; 10];
        let program = triton_program! { {&ten_pushes} sponge_absorb halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 10);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_sponge_absorb_does_not_change_vm_state_when_crashing_vm_stack_too_small() {
        let program = triton_program! { sponge_init sponge_absorb halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_sponge_absorb_mem_does_not_change_vm_state_when_crashing_vm_sponge_uninit() {
        let program = triton_program! { sponge_absorb_mem halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 0);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_sponge_squeeze_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { sponge_squeeze halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 0);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_invert_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { push 0 invert halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_lt_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} lt halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_and_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} and halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_xor_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} xor halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_log_2_floor_on_non_u32_operand_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} log_2_floor halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_log_2_floor_on_operand_0_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { push 0 log_2_floor halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_pow_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} push 0 pow halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 2);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_div_mod_on_non_u32_operand_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} push 0 div_mod halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 2);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_div_mod_on_denominator_0_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { push 0 push 1 div_mod halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 2);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_pop_count_does_not_change_vm_state_when_crashing_vm() {
        let non_u32 = u64::from(u32::MAX) + 1;
        let program = triton_program! { push {non_u32} pop_count halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 1);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_x_invert_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { x_invert halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 0);
    }

    #[macro_rules_attr::apply(test)]
    fn instruction_read_io_does_not_change_vm_state_when_crashing_vm() {
        let program = triton_program! { read_io 1 halt };
        instruction_does_not_change_vm_state_when_crashing_vm(TestableProgram::new(program), 0);
    }

    #[macro_rules_attr::apply(proptest)]
    fn serialize_deserialize_vm_state_to_and_from_json_is_identity(
        #[strategy(arb())] vm_state: VMState,
    ) {
        let serialized = serde_json::to_string(&vm_state).unwrap();
        let deserialized = serde_json::from_str(&serialized).unwrap();
        prop_assert_eq!(vm_state, deserialized);
    }

    #[macro_rules_attr::apply(proptest)]
    fn xx_dot_step(
        #[strategy(0_usize..=25)] n: usize,
        #[strategy(vec(arb(), #n))] lhs: Vec<XFieldElement>,
        #[strategy(vec(arb(), #n))] rhs: Vec<XFieldElement>,
        #[strategy(arb())] lhs_address: BFieldElement,
        #[strategy(arb())] rhs_address: BFieldElement,
    ) {
        let mem_region_size = (n * EXTENSION_DEGREE) as u64;
        let mem_region = |addr: BFieldElement| addr.value()..addr.value() + mem_region_size;
        let right_in_left = mem_region(lhs_address).contains(&rhs_address.value());
        let left_in_right = mem_region(rhs_address).contains(&lhs_address.value());
        if right_in_left || left_in_right {
            let reason = "storing into overlapping regions would overwrite";
            return Err(TestCaseError::Reject(reason.into()));
        }

        let lhs_flat = lhs.iter().flat_map(|&xfe| xfe.coefficients).collect_vec();
        let rhs_flat = rhs.iter().flat_map(|&xfe| xfe.coefficients).collect_vec();
        let mut ram = HashMap::new();
        for (i, &l, &r) in izip!(0.., &lhs_flat, &rhs_flat) {
            ram.insert(lhs_address + bfe!(i), l);
            ram.insert(rhs_address + bfe!(i), r);
        }

        let public_input = PublicInput::default();
        let secret_input = NonDeterminism::default().with_ram(ram);
        let many_xx_dot_steps = triton_asm![xx_dot_step; n];
        let program = triton_program! {
            push 0 push 0 push 0

            push {lhs_address}
            push {rhs_address}

            {&many_xx_dot_steps}
            halt
        };

        let mut vmstate = VMState::new(program, public_input, secret_input);
        prop_assert!(vmstate.run().is_ok());

        prop_assert_eq!(
            vmstate.op_stack.pop().unwrap(),
            rhs_address + bfe!(rhs_flat.len() as u64)
        );
        prop_assert_eq!(
            vmstate.op_stack.pop().unwrap(),
            lhs_address + bfe!(lhs_flat.len() as u64)
        );

        let observed_dot_product = vmstate.op_stack.pop_extension_field_element().unwrap();
        let expected_dot_product = lhs
            .into_iter()
            .zip(rhs)
            .map(|(l, r)| l * r)
            .sum::<XFieldElement>();
        prop_assert_eq!(expected_dot_product, observed_dot_product);
    }

    #[macro_rules_attr::apply(proptest)]
    fn xb_dot_step(
        #[strategy(0_usize..=25)] n: usize,
        #[strategy(vec(arb(), #n))] lhs: Vec<XFieldElement>,
        #[strategy(vec(arb(), #n))] rhs: Vec<BFieldElement>,
        #[strategy(arb())] lhs_address: BFieldElement,
        #[strategy(arb())] rhs_address: BFieldElement,
    ) {
        let mem_region_size_lhs = (n * EXTENSION_DEGREE) as u64;
        let mem_region_lhs = lhs_address.value()..lhs_address.value() + mem_region_size_lhs;
        let mem_region_rhs = rhs_address.value()..rhs_address.value() + n as u64;
        let right_in_left = mem_region_lhs.contains(&rhs_address.value());
        let left_in_right = mem_region_rhs.contains(&lhs_address.value());
        if right_in_left || left_in_right {
            let reason = "storing into overlapping regions would overwrite";
            return Err(TestCaseError::Reject(reason.into()));
        }

        let lhs_flat = lhs.iter().flat_map(|&xfe| xfe.coefficients).collect_vec();
        let mut ram = HashMap::new();
        for (i, &l) in (0..).zip(&lhs_flat) {
            ram.insert(lhs_address + bfe!(i), l);
        }
        for (i, &r) in (0..).zip(&rhs) {
            ram.insert(rhs_address + bfe!(i), r);
        }

        let public_input = PublicInput::default();
        let secret_input = NonDeterminism::default().with_ram(ram);
        let many_xb_dot_steps = triton_asm![xb_dot_step; n];
        let program = triton_program! {
            push 0 push 0 push 0

            push {lhs_address}
            push {rhs_address}

            {&many_xb_dot_steps}
            halt
        };

        let mut vmstate = VMState::new(program, public_input, secret_input);
        prop_assert!(vmstate.run().is_ok());

        prop_assert_eq!(
            vmstate.op_stack.pop().unwrap(),
            rhs_address + bfe!(rhs.len() as u64)
        );
        prop_assert_eq!(
            vmstate.op_stack.pop().unwrap(),
            lhs_address + bfe!(lhs_flat.len() as u64)
        );
        let observed_dot_product = vmstate.op_stack.pop_extension_field_element().unwrap();
        let expected_dot_product = lhs
            .into_iter()
            .zip(rhs)
            .map(|(l, r)| l * r)
            .sum::<XFieldElement>();
        prop_assert_eq!(expected_dot_product, observed_dot_product);
    }

    /// Trace the program's execution sequentially and in segments, for a
    /// number of ways to cut the execution into segments, and check that the
    /// results are the same in every regard.
    fn assert_tracing_in_segments_changes_nothing(program: TestableProgram) {
        fn comparable_parts(aet: &AlgebraicExecutionTrace) -> impl PartialEq + use<'_> {
            (
                &aet.instruction_multiplicities,
                [
                    &aet.processor_trace,
                    &aet.op_stack_underflow_trace,
                    &aet.ram_trace,
                    &aet.program_hash_trace,
                    &aet.hash_trace,
                    &aet.sponge_trace,
                ],
                // the order of the entries matters
                aet.u32_entries.iter().collect_vec(),
                aet.cascade_table_lookup_multiplicities.iter().collect_vec(),
                aet.lookup_table_lookup_multiplicities,
            )
        }

        let TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = program;
        let state = VMState::new(program, public_input, non_determinism);
        let expected = VM::trace_execution_of_state_sequentially(state.clone());

        // running the program changes the state in the same way
        let mut run_state = state.clone();
        match (&expected, run_state.run()) {
            (Ok((_, expected_state)), Ok(())) => assert!(*expected_state == run_state),
            (Err(expected_err), Err(actual_err)) => {
                assert!(expected_err.source == actual_err);
                assert!(*expected_err.vm_state == run_state);
            }
            (expected, actual) => panic!("results differ: {expected:?} vs {actual:?}"),
        }

        let segmentations = [
            (1, 1),
            (1, 2),
            (1, 3),
            (1, 1000),
            (2, 5),
            (3, 4),
            (5, 2),
            (17, 1000),
            (64, 8),
        ];
        for (segment_len, max_num_segments) in segmentations {
            let restore_ram = true;
            let actual = VM::trace_execution_of_state_in_segments(
                state.clone(),
                segment_len,
                max_num_segments,
                restore_ram,
            );
            match (&expected, actual) {
                (Ok((expected_aet, expected_state)), Ok((actual_aet, actual_state))) => {
                    assert!(comparable_parts(expected_aet) == comparable_parts(&actual_aet));
                    assert!(*expected_state == actual_state);
                }
                (Err(expected_err), Err(actual_err)) => assert!(*expected_err == actual_err),
                (expected, actual) => panic!("results differ: {expected:?} vs {actual:?}"),
            }
        }
    }

    #[macro_rules_attr::apply(test)]
    fn tracing_the_execution_of_a_state_gives_the_terminal_state() {
        let TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = test_program_for_write_mem_read_mem();
        let state = VMState::new(program, public_input, non_determinism);
        let mut expected_state = state.clone();
        let_assert!(Ok(()) = expected_state.run());
        assert!(!expected_state.ram.is_empty());

        let_assert!(
            Ok((expected_aet, _)) = VM::trace_execution_of_state_sequentially(state.clone())
        );
        let_assert!(Ok((aet, terminal_state)) = VM::trace_execution_of_state(state));
        assert!(expected_state == terminal_state);
        assert!(expected_aet.processor_trace == aet.processor_trace);
        assert!(expected_aet.ram_trace == aet.ram_trace);
    }

    #[macro_rules_attr::apply(test)]
    fn halted_machine_takes_no_further_step() {
        let mut state = VMState::new(triton_program!(halt), [].into(), [].into());
        let_assert!(Ok(_) = state.step());
        assert!(state.halting);

        let halted_state = state.clone();
        let_assert!(Err(InstructionError::MachineHalted) = state.step());
        assert!(halted_state == state);
    }

    #[macro_rules_attr::apply(test)]
    fn helper_variables_are_those_of_the_processor_row() {
        let TestableProgram {
            program,
            public_input,
            non_determinism,
            ..
        } = test_program_for_merkle_step_mem_right_sibling();
        let mut state = VMState::new(program, public_input, non_determinism);
        while !state.halting {
            let row = state.processor_row();
            let first_helper_variable = ProcessorMainColumn::HV0.main_index();
            let helper_variables = state.derive_helper_variables();
            assert!(row[first_helper_variable..][..helper_variables.len()] == helper_variables);
            let_assert!(Ok(_) = state.step());
        }
    }

    #[macro_rules_attr::apply(test)]
    fn tracing_in_segments_changes_nothing() {
        let programs = [
            test_program_for_halt(),
            test_program_hash_nop_nop_lt(),
            test_program_for_push_pop_dup_swap_nop(),
            test_program_for_divine(),
            test_program_for_call_recurse_return(),
            test_program_for_recurse_or_return(),
            test_program_for_write_mem_read_mem(),
            test_program_for_hash(),
            test_program_for_merkle_step_right_sibling(),
            test_program_for_merkle_step_mem_left_sibling(),
            test_program_for_sponge_instructions_2(),
            test_program_for_many_sponge_instructions(),
            test_program_for_read_io_write_io(),
            test_program_claim_in_ram_corresponds_to_currently_running_program(),
            property_based_test_program_for_random_ram_access(),
            property_based_test_program_for_xx_dot_step(),
            property_based_test_program_for_xb_dot_step(),
            property_based_test_program_for_pow(),
            property_based_test_program_for_div_mod(),
            property_based_test_program_for_and(),
            property_based_test_program_for_split(),
            program_executing_every_instruction(),
        ];
        for program in programs {
            assert_tracing_in_segments_changes_nothing(program);
        }
    }

    #[macro_rules_attr::apply(test)]
    fn tracing_a_long_execution_in_segments_changes_nothing() {
        // touches the same memory in different segments, reads memory that
        // was written in earlier segments, and uses all co-processors
        let program = triton_program! {
            sponge_init
            push 300 call spin
            halt

            // BEFORE: _ n
            // AFTER:  _ 0
            spin:
                sponge_squeeze              // _ n [_; 10]
                hash                        // _ n [_; 5]
                dup 5 push 7 mul            // _ n [_; 5] 7·n
                write_mem 5 pop 1           // _ n
                dup 0 addi 1 push 7 mul     // _ n 7·(n+1)
                read_mem 1 pop 2            // _ n
                push 3 read_mem 2 pop 3     // _ n
                dup 0 split lt pop 1        // _ n
                dup 0 push 0 eq skiz return
                addi -1 recurse
        };
        let program = TestableProgram::new(program);
        program.clone().run().unwrap();
        assert_tracing_in_segments_changes_nothing(program);
    }

    #[macro_rules_attr::apply(test)]
    fn tracing_a_failing_execution_in_segments_changes_nothing() {
        let failing_late = triton_program! {
            push 20 call count_down
            push 0 assert halt
            count_down:
                dup 0 push 0 eq skiz return
                push 5 write_mem 1 pop 1
                addi -1 recurse
        };
        let running_off_the_program = triton_program! { push 1 push 2 push 3 nop nop nop };
        for program in [failing_late, running_off_the_program] {
            let program = TestableProgram::new(program);
            assert!(program.clone().run().is_err());
            assert_tracing_in_segments_changes_nothing(program);
        }
    }

    #[macro_rules_attr::apply(test)]
    fn iterating_over_public_inputs_individual_tokens_is_easy() {
        let public_input = PublicInput::from(bfe_vec![1, 2, 3]);
        let actual = public_input.iter().join(", ");
        assert_eq!("1, 2, 3", actual);
    }
}
