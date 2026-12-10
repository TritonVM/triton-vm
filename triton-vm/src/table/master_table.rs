//! A Master Table is, in some sense, a top-level table of Triton VM. It
//! contains all the data but little logic beyond bookkeeping and presenting the
//! data in useful ways. Conversely, the individual tables contain no data but
//! all the respective logic. Master Tables are responsible for managing the
//! individual tables and for presenting the right data to the right
//! tables, serving as a clean interface between the VM and the individual
//! tables.
//!
//! As a mental model, it is perfectly fine to think of the data for the
//! individual tables as completely separate from each other. Only the
//! [cross-table arguments][cross_arg] link all tables together.
//!
//! Conceptually, there are two Master Tables: the [`MasterMainTable`], and the
//! [`MasterAuxiliaryTable`][master_aux_table]. The lifecycle of the Master
//! Tables is as follows:
//! 1. The [`MasterMainTable`] is instantiated and filled using the Algebraic
//!    Execution Trace.
//! 2. The [`MasterMainTable`] is padded using logic from the individual tables.
//! 3. The still-empty entries in the [`MasterMainTable`] are filled with random
//!    elements. This step is also known as “trace randomization.”
//! 4. If there is enough RAM, then each column of the [`MasterMainTable`] is
//!    low-degree extended. The results are stored on the [`MasterMainTable`]
//!    for quick access later. If there is not enough RAM, then the low-degree
//!    extensions of the trace columns will be computed and sometimes recomputed
//!    just-in-time, and the memory freed afterward. The caching behavior [can
//!    be forced][overwrite_cache].
//! 5. The [`MasterMainTable`] is used to derive the
//!    [`MasterAuxiliaryTable`][master_aux_table] using logic from the
//!    individual tables.
//! 6. The [`MasterAuxiliaryTable`][master_aux_table] is trace-randomized.
//! 7. Each column of the [`MasterAuxiliaryTable`][master_aux_table] is
//!    [low-degree extended][lde]. The effects are the same as for the
//!    [`MasterMainTable`].
//! 8. Using the [`MasterMainTable`] and the
//!    [`MasterAuxiliaryTable`][master_aux_table], the [quotient
//!    codeword][master_quot_table] is derived using the AIR. Each individual
//!    table defines that part of the AIR that is relevant to it.
//!
//! The following points are of note:
//! - The [`MasterAuxiliaryTable`][master_aux_table]'s rightmost columns are the
//!   randomizer codewords. These are necessary for zero-knowledge.
//! - The cross-table argument has zero width for the [`MasterMainTable`] and
//!   [`MasterAuxiliaryTable`][master_aux_table] but does induce a nonzero
//!   number of constraints and thus terms in the [quotient
//!   combination][all_quotients_combined].
//!
//! [cross_arg]: air::cross_table_argument::GrandCrossTableArg
//! [overwrite_cache]: crate::config::overwrite_lde_trace_caching_to
//! [lde]: ArithmeticDomain::low_degree_extension
//! [master_aux_table]: MasterAuxTable
//! [master_quot_table]: all_quotients_combined

use std::fmt::Debug;
use std::mem::MaybeUninit;
use std::ops::Add;
use std::ops::Mul;
use std::ops::MulAssign;
use std::ops::Range;
use std::sync::OnceLock;

use air::table::AUX_CASCADE_TABLE_END;
use air::table::AUX_CASCADE_TABLE_START;
use air::table::AUX_HASH_TABLE_END;
use air::table::AUX_HASH_TABLE_START;
use air::table::AUX_JUMP_STACK_TABLE_END;
use air::table::AUX_JUMP_STACK_TABLE_START;
use air::table::AUX_LOOKUP_TABLE_END;
use air::table::AUX_LOOKUP_TABLE_START;
use air::table::AUX_OP_STACK_TABLE_END;
use air::table::AUX_OP_STACK_TABLE_START;
use air::table::AUX_PROCESSOR_TABLE_END;
use air::table::AUX_PROCESSOR_TABLE_START;
use air::table::AUX_PROGRAM_TABLE_END;
use air::table::AUX_PROGRAM_TABLE_START;
use air::table::AUX_RAM_TABLE_END;
use air::table::AUX_RAM_TABLE_START;
use air::table::AUX_U32_TABLE_END;
use air::table::AUX_U32_TABLE_START;
use air::table::CASCADE_TABLE_END;
use air::table::CASCADE_TABLE_START;
use air::table::HASH_TABLE_END;
use air::table::HASH_TABLE_START;
use air::table::JUMP_STACK_TABLE_END;
use air::table::JUMP_STACK_TABLE_START;
use air::table::LOOKUP_TABLE_END;
use air::table::LOOKUP_TABLE_START;
use air::table::OP_STACK_TABLE_END;
use air::table::OP_STACK_TABLE_START;
use air::table::PROCESSOR_TABLE_END;
use air::table::PROCESSOR_TABLE_START;
use air::table::PROGRAM_TABLE_END;
use air::table::PROGRAM_TABLE_START;
use air::table::RAM_TABLE_END;
use air::table::RAM_TABLE_START;
use air::table::TableId;
use air::table::U32_TABLE_END;
use air::table::U32_TABLE_START;
use air::table::cascade::CascadeTable;
use air::table::hash::HashTable;
use air::table::jump_stack::JumpStackTable;
use air::table::lookup::LookupTable;
use air::table::op_stack::OpStackTable;
use air::table::processor::ProcessorTable;
use air::table::program::ProgramTable;
use air::table::ram::RamTable;
use air::table::u32::U32Table;
use itertools::EitherOrBoth;
use itertools::Itertools;
use itertools::izip;
use ndarray::Array2;
use ndarray::ArrayView2;
use ndarray::ArrayViewMut2;
use ndarray::Zip;
use ndarray::parallel::prelude::*;
use ndarray::prelude::*;
use ndarray::s;
use num_traits::ConstOne;
use num_traits::ConstZero;
use num_traits::ToBytes;
use rand::distr::StandardUniform;
use rand::prelude::*;
use rayon::prelude::*;
use strum::EnumCount;
use strum::IntoEnumIterator;
use twenty_first::math::ntt::coset_ntt_into;
use twenty_first::math::ntt::intt;
use twenty_first::math::ntt::ntt;
use twenty_first::math::traits::FiniteField;
use twenty_first::math::traits::ModPowU64;
use twenty_first::prelude::x_field_element::EXTENSION_DEGREE;
use twenty_first::prelude::*;
use twenty_first::tip5::ColumnElement;

use crate::aet::AlgebraicExecutionTrace;
use crate::arithmetic_domain::ArithmeticDomain;
use crate::challenges::Challenges;
use crate::config::CacheDecision;
use crate::error::ProvingError;
use crate::error::USIZE_TO_U64_ERR;
use crate::ndarray_helper;
use crate::ndarray_helper::COL_AXIS;
use crate::ndarray_helper::ROW_AXIS;
use crate::ndarray_helper::horizontal_multi_slice_mut;
use crate::profiler::profiler;
use crate::stark::NUM_BATCH_RANDOMIZERS;
use crate::stark::ProverDomains;
use crate::table::AuxiliaryRow;
use crate::table::MainRow;
use crate::table::TraceTable;
use crate::table::auxiliary_table::DegreeWithOrigin;
use crate::table::auxiliary_table::Evaluable;
use crate::table::auxiliary_table::all_degrees_with_origin;
use crate::table::degree_lowering::DegreeLoweringTable;
use crate::table::processor::ClkJumpDiffs;

/// Helper trait to turn a slice of either [`BFieldElement`]s or
/// [`XFieldElement`]s into a slice of [`BFieldElement`]s.
///
/// In particular, this is helpful when writing code that is generic over the
/// two fields but should also perform well, i.e., where calling
/// [`BFieldCodec::encode`] (which performs allocations) is not a good idea.
pub trait BfeSlice: FiniteField {
    fn bfe_slice(slice: &[Self]) -> &[BFieldElement];
}

impl BfeSlice for BFieldElement {
    fn bfe_slice(slice: &[Self]) -> &[BFieldElement] {
        slice
    }
}

impl BfeSlice for XFieldElement {
    fn bfe_slice(slice: &[Self]) -> &[BFieldElement] {
        x_field_element::as_flat_slice(slice)
    }
}

/// The memory for a [low-degree-extended table][lde], reserved ahead of its
/// use.
///
/// The operating system hands out freshly allocated memory lazily: a page is
/// only backed by physical memory once it is accessed for the first time. At
/// that point, the operating system also zeroes the page, because the
/// physical memory might still hold the data of another process. For tables
/// of many gigabytes, these page faults take a considerable part of the time
/// it takes to fill the table.
///
/// If the memory is reserved early, a few background threads can trigger the
/// page faults ahead of time, while the prover is busy with work that leaves
/// many cores idle; for example, when creating the tables' traces. The
/// background threads are only started where they have been observed to
/// help: on Linux, and if the thread pool is big. Everywhere else, the
/// memory is reserved but not touched.
///
/// # Invariant
///
/// While any background thread is running, the reserved memory is accessed
/// by the background threads only, and is neither moved out of this struct,
/// nor reallocated, nor freed. Any method that uses the reserved memory in
/// any way must first stop the background
/// threads. The soundness of the background threads' writes depends on this.
///
/// [lde]: MasterTable::maybe_low_degree_extend_all_columns_into
#[derive(Debug)]
pub struct LdeMemory<FF> {
    /// Off limits while any of the `threads` is running; see the
    /// [invariant](Self#invariant).
    memory: Vec<MaybeUninit<FF>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl<FF> LdeMemory<FF> {
    /// One background thread per this many threads of the thread pool.
    #[cfg(target_os = "linux")]
    const POOL_THREADS_PER_BACKGROUND_THREAD: usize = 32;

    /// Very few threads suffice to get the memory in time. More threads get
    /// it faster, but slow down the prover's concurrent work by competing
    /// for caches, memory bandwidth, and the operating system's attention.
    #[cfg(target_os = "linux")]
    const MAX_NUM_BACKGROUND_THREADS: usize = 2;

    /// The background threads claim the memory in pieces of this many bytes.
    #[cfg(target_os = "linux")]
    const BYTES_PER_CLAIM: usize = 1 << 26;

    /// The distance, in bytes, of the memory accesses of the background
    /// threads. No page is smaller on the supported platforms.
    #[cfg(target_os = "linux")]
    const PAGE_SIZE: usize = 1 << 12;

    /// Reserve memory for the given number of elements, unless the decision
    /// is to not cache the low-degree-extended table. Without a decision,
    /// the memory is reserved if that is possible.
    pub fn reserve(num_elements: usize, cache_decision: Option<CacheDecision>) -> Option<Self> {
        let mut memory = Vec::with_capacity(0);
        match cache_decision {
            Some(CacheDecision::NoCache) => return None,
            Some(CacheDecision::Cache) => memory.reserve_exact(num_elements),
            None => memory.try_reserve_exact(num_elements).ok()?,
        }
        twenty_first::memory::advise_huge_pages(memory.spare_capacity_mut());

        let mut reserved = Self {
            memory,
            stop: std::sync::Arc::default(),
            threads: vec![],
        };
        reserved.start_background_threads();

        Some(reserved)
    }

    #[cfg(target_os = "linux")]
    fn start_background_threads(&mut self) {
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        let num_threads = (rayon::current_num_threads() / Self::POOL_THREADS_PER_BACKGROUND_THREAD)
            .min(Self::MAX_NUM_BACKGROUND_THREADS);
        let num_bytes = self.memory.capacity() * size_of::<FF>();
        if num_threads == 0 || num_bytes < 2 * Self::BYTES_PER_CLAIM {
            return;
        }

        let start = self.memory.as_mut_ptr().expose_provenance();
        let next_claim = std::sync::Arc::new(AtomicUsize::new(0));
        for _ in 0..num_threads {
            let stop = self.stop.clone();
            let next_claim = next_claim.clone();
            let touch_pages = move || {
                loop {
                    let claim = next_claim.fetch_add(Self::BYTES_PER_CLAIM, Ordering::Relaxed);
                    if claim >= num_bytes {
                        return;
                    }
                    let claim_end = (claim + Self::BYTES_PER_CLAIM).min(num_bytes);
                    for offset in (claim..claim_end).step_by(Self::PAGE_SIZE) {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let byte = std::ptr::with_exposed_provenance_mut::<u8>(start + offset);

                        // SAFETY: The byte is within the allocation, which
                        // is kept alive, and not accessed in any other way,
                        // until this thread has been joined; see the
                        // invariant of `LdeMemory`. The claims of the
                        // threads are disjoint. Any bit pattern is valid for
                        // the uninitialized memory.
                        unsafe { byte.write_volatile(0) };
                    }
                }
            };
            let thread = std::thread::Builder::new()
                .name("lde-memory".to_string())
                .spawn(touch_pages);

            // not being able to spawn a thread only costs performance
            let Ok(thread) = thread else { break };
            self.threads.push(thread);
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn start_background_threads(&mut self) {}

    fn stop_background_threads(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for thread in self.threads.drain(..) {
            // the threads cannot panic
            drop(thread.join());
        }
    }

    /// The reserved memory. Its length is 0, its capacity at least the
    /// number of elements it was reserved for.
    fn into_inner(mut self) -> Vec<MaybeUninit<FF>> {
        self.stop_background_threads();
        std::mem::take(&mut self.memory)
    }
}

impl<FF> Drop for LdeMemory<FF> {
    fn drop(&mut self) {
        // The memory must outlive the threads accessing it.
        self.stop_background_threads();
    }
}

pub trait MasterTable: Sync
where
    StandardUniform: Distribution<Self::Field>,
    XFieldElement: Add<Self::Field, Output = XFieldElement>
        // _no_ clue why this is necessary
        + Add<XFieldElement, Output = XFieldElement>,
{
    type Field: BfeSlice
        + ColumnElement
        + Add<BFieldElement, Output = Self::Field>
        + MulAssign<BFieldElement>
        + From<BFieldElement>
        + BFieldCodec
        + Mul<BFieldElement, Output = Self::Field>
        + Mul<XFieldElement, Output = XFieldElement>
        + 'static;

    const NUM_COLUMNS: usize;

    /// The number of columns the AIR constrains. These are the first columns
    /// of the table.
    const NUM_CONSTRAINED_COLUMNS: usize;

    fn domains(&self) -> ProverDomains;

    /// The [`ArithmeticDomain`] to [low-degree extend] into.
    /// The larger of the [`quotient_domain`](ProverDomains::quotient) and the
    /// [`fri_domain`](ProverDomains::fri).
    ///
    /// [low-degree extend]: Self::maybe_low_degree_extend_all_columns_into
    fn evaluation_domain(&self) -> ArithmeticDomain {
        let domains = self.domains();
        if domains.quotient.len() > domains.fri.len() {
            domains.quotient
        } else {
            domains.fri
        }
    }

    /// Presents underlying trace data, excluding trace randomizers and
    /// batch randomizers.
    ///
    /// The columns hold the trace only if the trace is not
    /// [interpolated](Self::trace_is_interpolated). Otherwise, they hold the
    /// coefficients of the trace interpolants.
    fn trace_table(&self) -> ArrayView2<'_, Self::Field>;

    /// Mutably presents underlying trace data, excluding trace randomizers and
    /// batch randomizers.
    ///
    /// The columns hold the trace only if the trace is not
    /// [interpolated](Self::trace_is_interpolated). Otherwise, they hold the
    /// coefficients of the trace interpolants.
    fn trace_table_mut(&mut self) -> ArrayViewMut2<'_, Self::Field>;

    /// Whether the columns of the [trace table](Self::trace_table) currently
    /// hold the coefficients of the trace interpolants instead of the trace.
    /// See [`Self::interpolate_trace`].
    fn trace_is_interpolated(&self) -> bool;

    /// Only for [`Self::interpolate_trace`] and [`Self::restore_trace`].
    fn set_trace_is_interpolated(&mut self, trace_is_interpolated: bool);

    /// Replace every column of the trace table by the coefficients of its
    /// interpolant over the trace domain, in place. Does nothing if this has
    /// happened already.
    ///
    /// The memory-frugal code paths work with the interpolants. Any of them
    /// leaves the trace table in the form it has found it in: computations
    /// that need the trace are unaffected by default. If the trace itself is
    /// not needed anymore, interpolating it explicitly spares those code
    /// paths from transforming the table back and forth.
    ///
    /// All methods that are needed after the trace table has been committed
    /// to can deal with either form.
    fn interpolate_trace(&mut self) {
        if self.trace_is_interpolated() {
            return;
        }
        assert_eq!(BFieldElement::ONE, self.domains().trace.offset());
        self.trace_table_mut()
            .axis_iter_mut(COL_AXIS)
            .into_par_iter()
            .for_each(|mut column| intt(column.as_slice_mut().unwrap()));
        self.set_trace_is_interpolated(true);
    }

    /// The inverse of [`Self::interpolate_trace`].
    fn restore_trace(&mut self) {
        if !self.trace_is_interpolated() {
            return;
        }
        self.trace_table_mut()
            .axis_iter_mut(COL_AXIS)
            .into_par_iter()
            .for_each(|mut column| ntt(column.as_slice_mut().unwrap()));
        self.set_trace_is_interpolated(false);
    }

    /// The quotient-domain view of the cached low-degree-extended table, if
    /// 1. the table has been [low-degree extended][lde], and
    /// 2. the low-degree-extended table [has been cached][cache].
    ///
    /// [lde]: Self::maybe_low_degree_extend_all_columns_into
    /// [cache]: crate::config::overwrite_lde_trace_caching_to
    //
    // This cannot be implemented generically on the trait because it returns a
    // pointer to an array that must live somewhere and cannot live on the
    // stack. From the trait implementation we cannot access the implementing
    // object's fields.
    fn quotient_domain_table(&self) -> Option<ArrayView2<'_, Self::Field>>;

    /// Low-degree extend all columns of the trace table (including randomizers)
    /// _if_ it is to be [cached], which is the case if memory for it was
    /// [reserved](LdeMemory::reserve) ahead of time. In that case, the
    /// resulting low-degree extended columns can be accessed using
    /// [`quotient_domain_table`][table] and
    /// [`fri_domain_table`][Self::fri_domain_table]. Does nothing if no memory
    /// was reserved.
    ///
    /// [table]: Self::quotient_domain_table
    /// [cached]: crate::config::overwrite_lde_trace_caching_to
    fn maybe_low_degree_extend_all_columns_into(&mut self, memory: Option<LdeMemory<Self::Field>>) {
        let evaluation_domain = self.evaluation_domain();
        let num_rows = evaluation_domain.len();
        let num_elements = num_rows * Self::NUM_COLUMNS;
        let Some(memory) = memory else {
            return;
        };
        let mut extended_trace = memory.into_inner();

        profiler!(start "LDE" ("LDE"));
        profiler!(start "polynomial zero-initialization");
        let mut interpolation_polynomials = Array1::zeros(Self::NUM_COLUMNS);
        profiler!(stop "polynomial zero-initialization");

        profiler!(start "interpolation");
        let column_indices = Array1::from_iter(0..Self::NUM_COLUMNS);
        Zip::from(column_indices.view())
            .and(interpolation_polynomials.axis_iter_mut(ROW_AXIS))
            .par_for_each(|&col_idx, poly| {
                let column_interpolant = self.randomized_column_interpolant(col_idx);
                Array0::from_elem((), column_interpolant).move_into(poly);
            });
        profiler!(stop "interpolation");

        assert!(extended_trace.capacity() >= num_elements);
        unsafe {
            // SAFETY:
            // 1. The capacity is sufficiently large – see above `assert!`.
            // 2. The length is set to equal (or less than) the capacity.
            // 3. The elements are of type `MaybeUninit`, which has no
            //    validity requirements; uninitialized memory is a valid
            //    `MaybeUninit`.
            extended_trace.set_len(num_elements);
        }

        // The table is column-major (“`F`”): every column is a contiguous
        // codeword. This lets the (parallel, per-column) evaluation below
        // write its results without any re-arrangement of memory, which is
        // by far the fastest way to build the table. Consumers that need
        // rows, like row hashing, gather them from the columns.
        let shape = [num_rows, Self::NUM_COLUMNS].f();
        let mut extended_columns = Array2::from_shape_vec(shape, extended_trace).unwrap();

        profiler!(start "evaluation");
        // With fewer columns than threads, evaluating one column per thread
        // leaves threads idle.
        let is_parallel_within_columns = Self::NUM_COLUMNS < rayon::current_num_threads();
        Zip::from(extended_columns.axis_iter_mut(COL_AXIS))
            .and(interpolation_polynomials.axis_iter(ROW_AXIS))
            .par_for_each(|mut lde_column, interpolant| {
                // The NTT runs in place, directly in the table's column: no
                // temporary allocation, no copy.
                let lde_column = lde_column.as_slice_mut().unwrap();
                if is_parallel_within_columns {
                    evaluation_domain.par_evaluate_into(&interpolant[()], lde_column);
                } else {
                    evaluation_domain.evaluate_into(&interpolant[()], lde_column);
                }
            });
        // SAFETY: Every column of the table was written to by `evaluate_into`,
        // which initializes every element of the column. The columns
        // partition the table. Hence, every element is initialized.
        let extended_columns = unsafe { extended_columns.assume_init() };
        profiler!(stop "evaluation");
        profiler!(start "memoize");
        self.memoize_low_degree_extended_table(extended_columns);
        profiler!(stop "memoize");
        profiler!(stop "LDE");
    }

    /// Not intended for direct use, but through
    /// [`Self::maybe_low_degree_extend_all_columns_into`].
    #[doc(hidden)]
    fn memoize_low_degree_extended_table(
        &mut self,
        low_degree_extended_columns: Array2<Self::Field>,
    );

    fn clear_cache(&mut self);

    /// The working memory of the memory-frugal code paths, if it was
    /// [kept](Self::keep_working_table) earlier.
    ///
    /// Without caching the low-degree extended trace, both hashing its rows
    /// and computing the quotient need such a table. Handing it from one to
    /// the other, instead of freeing and allocating anew, guarantees that the
    /// memory is reused, whatever the allocator. It also hands over the
    /// table's content, see [`WorkingTable::coset_offset`].
    fn take_working_table(&mut self) -> Option<WorkingTable<Self::Field>>;

    /// See [`Self::take_working_table`].
    fn keep_working_table(&mut self, working_table: WorkingTable<Self::Field>);

    /// The [kept](Self::keep_working_table) working table, or a new one.
    fn working_table(&mut self) -> WorkingTable<Self::Field> {
        let num_rows = self.trace_table().nrows();
        self.take_working_table()
            .filter(|working_table| working_table.table.dim() == (num_rows, Self::NUM_COLUMNS))
            .unwrap_or_else(|| WorkingTable::new(num_rows, Self::NUM_COLUMNS))
    }

    /// Return the FRI domain view of the cached low-degree-extended table, if
    /// any.
    ///
    /// This method cannot be implemented generically on the trait because it
    /// returns a pointer to an array and that array has to live somewhere;
    /// it cannot live on stack and from the trait implementation we cannot
    /// access the implementing object's fields.
    fn fri_domain_table(&self) -> Option<ArrayView2<'_, Self::Field>>;

    /// Get one row of the table at an arbitrary index.
    ///
    /// Notably, the index does not have to be in any of the domains. In other
    /// words, can be used to compute out-of-domain rows. Does not include
    /// batch randomizers.
    /// The evaluations of all column polynomials, including their trace
    /// randomizers, in each of the given indeterminates.
    ///
    /// Uses barycentric Lagrangian evaluation – or, should the trace table
    /// [be interpolated](Self::interpolate_trace), plain evaluation –,
    /// batched in two ways. First, the weights of an indeterminate are shared
    /// across all columns. Second, the table is streamed only once, in blocks of rows,
    /// for all indeterminates and columns at once: for a table with hundreds
    /// of long columns, the memory traffic of reading the table, not the
    /// arithmetic, dominates the runtime. A block's rows of all columns and
    /// its weights for all indeterminates fit into the L2 cache.
    fn out_of_domain_rows(&self, indeterminates: &[XFieldElement]) -> Vec<Array1<XFieldElement>> {
        const ROWS_PER_BLOCK: usize = 1 << 11;

        let trace_domain = self.domains().trace;
        let domain = trace_domain.values();
        let num_rows = domain.len();

        // The value of a column's interpolant in indeterminate `z` is a
        // weighted sum of the column's elements, up to a factor.
        // - For a column of values, the weights are the barycentric weights
        //   `d / (z - d)` for every point `d` of the domain, and the factor is
        //   the inverse of their sum.
        // - For a column of coefficients, the weights are the powers of `z`.
        let (weights, weight_sum_inverses) = if self.trace_is_interpolated() {
            let weights = indeterminates
                .iter()
                .map(|&indeterminate| {
                    let mut powers = vec![XFieldElement::ONE; num_rows];
                    powers.par_chunks_mut(ROWS_PER_BLOCK).enumerate().for_each(
                        |(block_index, powers)| {
                            let first_exponent = u64::try_from(block_index * ROWS_PER_BLOCK)
                                .expect(USIZE_TO_U64_ERR);
                            let mut power = indeterminate.mod_pow_u64(first_exponent);
                            for cell in powers {
                                *cell = power;
                                power *= indeterminate;
                            }
                        },
                    );
                    powers
                })
                .collect_vec();
            (weights, vec![XFieldElement::ONE; indeterminates.len()])
        } else {
            let weights = indeterminates
                .iter()
                .map(|&indeterminate| {
                    let domain_shift = domain.par_iter().map(|&d| indeterminate - d).collect();
                    let domain_shift_inverses = XFieldElement::par_batch_inversion(domain_shift);
                    domain
                        .par_iter()
                        .zip_eq(domain_shift_inverses)
                        .map(|(&d, inv)| d * inv)
                        .collect::<Vec<_>>()
                })
                .collect_vec();
            let weight_sum_inverses = weights
                .iter()
                .map(|weights| weights.par_iter().copied().sum::<XFieldElement>().inverse())
                .collect_vec();
            (weights, weight_sum_inverses)
        };
        let zerofier_evaluations = indeterminates
            .iter()
            .map(|&indeterminate| trace_domain.evaluate_zerofier(indeterminate))
            .collect_vec();

        // `numerators[indeterminate][column] = Σ_d weight(d) · column(d)`,
        // summed block by block
        let trace_table = self.trace_table();
        let num_columns = Self::NUM_COLUMNS;
        let block_numerators = |first_row: usize| {
            let rows = first_row..(first_row + ROWS_PER_BLOCK).min(num_rows);
            let mut numerators = vec![XFieldElement::ZERO; indeterminates.len() * num_columns];
            for (column_index, column) in trace_table.columns().into_iter().enumerate() {
                let column = column.slice(s![rows.clone()]);
                let column = column.as_slice().expect("columns are contiguous");
                for (weights, numerators) in weights
                    .iter()
                    .zip_eq(numerators.chunks_exact_mut(num_columns))
                {
                    let mut sums = UnreducedProduct::ZERO;
                    sums.add_products(column, &weights[rows.clone()]);
                    numerators[column_index] = sums.reduce();
                }
            }
            numerators
        };
        let numerators = (0..num_rows)
            .into_par_iter()
            .step_by(ROWS_PER_BLOCK)
            .map(block_numerators)
            .reduce(
                || vec![XFieldElement::ZERO; indeterminates.len() * num_columns],
                |mut acc, block| {
                    for (a, b) in acc.iter_mut().zip_eq(block) {
                        *a += b;
                    }
                    acc
                },
            );

        // the randomizers are only needed here; evaluate them in all
        // indeterminates at once
        let randomizer_evaluations = (0..num_columns)
            .into_par_iter()
            .map(|column_index| {
                let randomizer = self.trace_randomizer_for_column(column_index);
                indeterminates
                    .iter()
                    .map(|&indeterminate| {
                        randomizer.par_evaluate::<_, XFieldElement>(indeterminate)
                    })
                    .collect_vec()
            })
            .collect::<Vec<_>>();

        izip!(
            numerators.chunks_exact(num_columns),
            weight_sum_inverses,
            zerofier_evaluations
        )
        .enumerate()
        .map(
            |(point_index, (numerators, weight_sum_inverse, zerofier_evaluation))| {
                (0..num_columns)
                    .map(|column_index| {
                        numerators[column_index] * weight_sum_inverse
                            + zerofier_evaluation
                                * randomizer_evaluations[column_index][point_index]
                    })
                    .collect::<Vec<_>>()
                    .into()
            },
        )
        .collect()
    }

    fn randomized_column_interpolant(&self, idx: usize) -> Polynomial<'static, Self::Field> {
        assert!(
            !self.trace_is_interpolated(),
            "trace must not be interpolated"
        );
        let trace_table = self.trace_table();
        let column_codeword = trace_table.column(idx);
        let trace_domain = self.domains().trace;
        let randomizer = self.trace_randomizer_for_column(idx);

        trace_domain.randomized_interpolant(column_codeword.as_slice().unwrap(), &randomizer)
    }

    /// Uniquely enables the revelation of up to `num_trace_randomizers` entries
    /// in the corresponding column without compromising zero-knowledge.
    ///
    /// In order for the trace randomizer to not influence the trace on the
    /// [trace domain][ProverDomains::trace], it must be multiplied with a
    /// polynomial that evaluates to zero on that domain. The polynomial of
    /// lowest degree with this property is the corresponding
    /// [zerofier][ArithmeticDomain::zerofier]. The randomized trace column
    /// interpolant can then be obtained through:
    ///
    /// `column + zerofier·randomizer`
    ///
    /// If you want to multiply the trace randomizer with the zerofier, the most
    /// performant approach is [`ArithmeticDomain::mul_zerofier_with`].
    ///
    /// # Panics
    ///
    /// Panics if the `idx` is larger than or equal to [`Self::NUM_COLUMNS`].
    fn trace_randomizer_for_column(&self, idx: usize) -> Polynomial<'_, Self::Field> {
        // While possible to produce some randomizer for a too-large index, it
        // does not have any useful application and is almost certainly a logic
        // error.
        assert!(idx < Self::NUM_COLUMNS);

        let seed = self.trace_randomizer_seed();
        trace_randomizer(seed, idx, self.num_trace_randomizers_for_column(idx))
    }

    fn trace_randomizer_seed(&self) -> <StdRng as SeedableRng>::Seed;

    fn num_trace_randomizers(&self) -> usize;

    /// The number of trace randomizers for the column of the given index.
    ///
    /// Almost every column needs [`Self::num_trace_randomizers`] of them, which
    /// is enough (with margin 1 -- reserved for the Merkle trees) to hide all
    /// revealed rows. The batch randomizer column is the exception: it must be
    /// uniform over *all* polynomials of degree less than the length of the
    /// randomized trace domain, for which it needs as many randomizers as the
    /// trace domain is long. See the specification's chapter on Zero-Knowledge,
    /// section “Batch-Randomizer”.
    fn num_trace_randomizers_for_column(&self, _idx: usize) -> usize {
        self.num_trace_randomizers()
    }

    /// The largest degree of the trace polynomial of any column the AIR
    /// constrains, derived from the actual number of trace randomizers of
    /// every such column. Checks the premise of
    /// `Stark::max_constrained_trace_polynomial_degree`, which
    /// determines the length of the prover's quotient domain.
    fn max_constrained_trace_polynomial_degree(&self) -> usize {
        let max_num_trace_randomizers = (0..Self::NUM_CONSTRAINED_COLUMNS)
            .map(|idx| self.num_trace_randomizers_for_column(idx))
            .max()
            .unwrap_or(0);

        (self.domains().trace.len() + max_num_trace_randomizers).saturating_sub(1)
    }

    /// Compute a Merkle tree of the FRI domain table. Every row gives one leaf
    /// in the tree.
    fn merkle_tree(&mut self) -> MerkleTree {
        profiler!(start "leafs");
        let hashed_rows = self.hash_all_fri_domain_rows();
        profiler!(stop "leafs");

        profiler!(start "Merkle tree" ("hash"));
        let merkle_tree = MerkleTree::par_new(&hashed_rows).unwrap();
        profiler!(stop "Merkle tree");

        merkle_tree
    }

    fn hash_all_fri_domain_rows(&mut self) -> Vec<Digest> {
        if let Some(fri_domain_table) = self.fri_domain_table() {
            profiler!(start "hash rows" ("hash"));
            let all_digests = Self::hash_rows_of_column_major_table(fri_domain_table);
            profiler!(stop "hash rows");

            return all_digests;
        }

        // Now knowing that the low-degree extensions are not cached, hash the
        // FRI domain's rows coset by coset. Every coset is as long as the trace
        // domain, and all columns are low-degree extended onto it at once,
        // which allows hashing the coset's rows in their entirety. Hence, the
        // additional memory is one table the size of the trace table,
        // independent of the number of threads.
        let domains = self.domains();
        let trace_domain = domains.trace;
        let fri_domain = domains.fri;
        let num_rows = trace_domain.len();
        let num_cosets = fri_domain.len() / num_rows;
        assert_eq!(fri_domain.len(), num_cosets * num_rows);

        profiler!(start "fetch trace randomizers");
        let randomizers = (0..Self::NUM_COLUMNS)
            .into_par_iter()
            .map(|i| self.trace_randomizer_for_column(i).into_owned())
            .collect::<Vec<_>>();
        profiler!(stop "fetch trace randomizers");

        // The trace table's columns are replaced by their interpolants'
        // coefficients here, unless they have been already, and restored
        // below.
        profiler!(start "interpolate" ("LDE"));
        let trace_was_interpolated = self.trace_is_interpolated();
        self.interpolate_trace();
        profiler!(stop "interpolate");

        // The interpolants are polynomials in the trace domain's values.
        assert_eq!(BFieldElement::ONE, trace_domain.offset());
        let num_rows_u64 = u64::try_from(num_rows).unwrap();
        // Every coset overwrites the entire table.
        let mut coset_table = self.working_table().table;
        let mut all_digests = vec![Digest::default(); fri_domain.len()];

        // The coset that is hashed last stays in the working table. The
        // first coset of the FRI domain is also one of the cosets the
        // quotient is computed on, which saves evaluating the columns there
        // a second time.
        let last_coset_index = 0;
        for coset_index in (1..num_cosets).chain([last_coset_index]) {
            // The coset's points are `coset_offset · trace_generator^i`.
            let coset_offset =
                fri_domain.offset() * fri_domain.generator().mod_pow(coset_index as u64);
            let coset = ArithmeticDomain::of_length(num_rows)
                .unwrap()
                .with_offset(coset_offset);
            debug_assert_eq!(
                fri_domain.generator().mod_pow(num_cosets as u64),
                coset.generator()
            );

            // The trace zerofier, `X^n - 1`, is constant on the coset.
            let zerofier = coset_offset.mod_pow(num_rows_u64) - BFieldElement::ONE;

            profiler!(start "LDE" ("LDE"));
            Zip::from(self.trace_table().axis_iter(COL_AXIS))
                .and(coset_table.axis_iter_mut(COL_AXIS))
                .and(ArrayView1::from(&randomizers))
                .par_for_each(|interpolant, mut codeword, randomizer| {
                    evaluate_randomized_interpolant_into(
                        interpolant.as_slice().unwrap(),
                        randomizer,
                        zerofier,
                        coset,
                        codeword.as_slice_mut().unwrap(),
                    );
                });
            profiler!(stop "LDE");

            profiler!(start "hash rows" ("hash"));
            // SAFETY: `evaluate_randomized_interpolant_into` initializes the
            // column it is given, and it was just given every column.
            let coset_table = unsafe { coset_table.view().assume_init() };
            let coset_digests = Self::hash_rows_of_column_major_table(coset_table);
            all_digests
                .par_iter_mut()
                .skip(coset_index)
                .step_by(num_cosets)
                .zip(coset_digests)
                .for_each(|(digest, coset_digest)| *digest = coset_digest);
            profiler!(stop "hash rows");
        }

        profiler!(start "restore trace" ("LDE"));
        if !trace_was_interpolated {
            self.restore_trace();
        }
        profiler!(stop "restore trace");

        // Computing the quotient needs a table like this, too.
        let last_coset_offset =
            fri_domain.offset() * fri_domain.generator().mod_pow(last_coset_index as u64);
        self.keep_working_table(WorkingTable {
            table: coset_table,
            coset_offset: Some(last_coset_offset),
        });

        all_digests
    }

    /// Hash every row of the given (column-major) table.
    ///
    /// Rows are hashed straight from the columns, a bunch of rows at a time:
    /// [`Tip5::hash_rows_of_columns`] reads consecutive rows of every column,
    /// which is how the SIMD lanes want them anyway.
    fn hash_rows_of_column_major_table(table: ArrayView2<Self::Field>) -> Vec<Digest> {
        // Larger chunks read longer contiguous pieces of every column, which
        // helps the hardware prefetchers. One chunk of rows should still fit
        // into the L2 cache, even for the auxiliary table with its wider
        // elements.
        const ROWS_PER_CHUNK: usize = 128;

        let mut digests = vec![Digest::default(); table.nrows()];
        digests
            .par_chunks_mut(ROWS_PER_CHUNK)
            .zip(table.axis_chunks_iter(ROW_AXIS, ROWS_PER_CHUNK))
            .for_each(|(digests, rows)| {
                // The FRI domain table can be a strided view of a longer
                // table. Then, the chunk's columns are not contiguous and have
                // to be gathered first.
                let gathered_rows;
                let rows = if rows.stride_of(ROW_AXIS) == 1 {
                    rows
                } else {
                    gathered_rows = {
                        let mut buffer = Array2::zeros(rows.raw_dim().f());
                        buffer.assign(&rows);
                        buffer
                    };
                    gathered_rows.view()
                };
                let columns = rows
                    .axis_iter(COL_AXIS)
                    .map(|column| column.to_slice().unwrap())
                    .collect_vec();
                digests.copy_from_slice(&Tip5::hash_rows_of_columns(&columns));
            });

        digests
    }

    /// The linear combination of the trace-randomized columns using the given
    /// weights.
    ///
    /// # Panics
    ///
    /// Panics if the number of supplied weights is unequal to the
    /// [number of columns][Self::NUM_COLUMNS].
    fn weighted_sum_of_columns(
        &self,
        weights: Array1<XFieldElement>,
    ) -> Polynomial<'_, XFieldElement> {
        // The table is column-major, so the rows are summed block by block:
        // within a block, every column's contiguous piece is read once. A
        // block's unreduced sums fit into the L2 cache.
        const ROWS_PER_BLOCK: usize = 1 << 10;

        assert_eq!(Self::NUM_COLUMNS, weights.len());

        let trace_table = self.trace_table();
        let weights = weights.as_slice().unwrap();
        let mut weighted_sum_of_trace_columns = vec![XFieldElement::ZERO; trace_table.nrows()];
        weighted_sum_of_trace_columns
            .par_chunks_mut(ROWS_PER_BLOCK)
            .enumerate()
            .for_each(|(block_index, sums)| {
                let first_row = block_index * ROWS_PER_BLOCK;
                let rows = first_row..first_row + sums.len();
                let mut unreduced_sums = vec![UnreducedProduct::ZERO; sums.len()];
                for (column, &weight) in trace_table.columns().into_iter().zip_eq(weights) {
                    let column = column.slice(s![rows.clone()]);
                    let column = column.as_slice().expect("columns are contiguous");
                    UnreducedProduct::add_scaled(&mut unreduced_sums, column, weight);
                }
                for (sum, unreduced_sum) in sums.iter_mut().zip(unreduced_sums) {
                    *sum = unreduced_sum.reduce();
                }
            });
        // Interpolation is linear: the weighted sum of the interpolants'
        // coefficients is the interpolant of the weighted sum.
        let trace_domain = self.domains().trace;
        let interpolant = if self.trace_is_interpolated() {
            Polynomial::new(weighted_sum_of_trace_columns)
        } else {
            trace_domain.par_interpolate(&weighted_sum_of_trace_columns)
        };

        // the weighted sum of the trace randomizers, coefficient by coefficient
        let randomizers = (0..Self::NUM_COLUMNS)
            .into_par_iter()
            .map(|i| self.trace_randomizer_for_column(i))
            .collect::<Vec<_>>();
        let num_randomizer_coefficients = randomizers
            .iter()
            .map(|r| r.coefficients().len())
            .max()
            .unwrap_or(0);
        let weighted_randomizer = (0..num_randomizer_coefficients)
            .into_par_iter()
            .map(|k| {
                randomizers
                    .iter()
                    .zip(weights)
                    .filter_map(|(r, &w)| r.coefficients().get(k).map(|&c| c * w))
                    .sum::<XFieldElement>()
            })
            .collect::<Vec<_>>();

        // interpolant + zerofier · randomizer, with the trace domain's
        // zerofier being x^n - offset^n; see `randomized_interpolant`
        let n = trace_domain.len();
        let offset_to_the_n = trace_domain.offset().mod_pow(n as u64);
        let mut coefficients = interpolant.into_coefficients();
        coefficients.resize(n.max(coefficients.len()), XFieldElement::ZERO);
        coefficients.extend_from_slice(&weighted_randomizer);
        coefficients[..weighted_randomizer.len()]
            .par_iter_mut()
            .zip(&weighted_randomizer)
            .for_each(|(c, &r)| *c -= r * offset_to_the_n);

        Polynomial::new(coefficients)
    }

    /// # Panics
    ///
    /// Panics if any of the requested indices is out of range; that is, larger
    /// than `min(self.fri_domain().length, u32::MAX)`.
    fn reveal_rows(&self, row_indices: &[usize]) -> Vec<Vec<Self::Field>> {
        if let Some(fri_domain_table) = self.fri_domain_table() {
            // the cache already contains the requested information
            return row_indices
                .iter()
                .map(|&row_idx| fri_domain_table.row(row_idx).to_vec())
                .collect();
        }

        profiler!(start "recompute rows");
        // obtain the evaluation points from the FRI domain
        let domains = self.domains();
        let indeterminates = row_indices
            .par_iter()
            .map(|&i| domains.fri.value(u32::try_from(i).unwrap()))
            .map(Self::Field::from)
            .collect::<Vec<_>>();

        // fast multi-point evaluate or extrapolate every column, depending on
        // whether it holds its interpolant's coefficients or its values
        let offset = domains.trace.offset();
        let trace_table = self.trace_table();
        let trace_is_interpolated = self.trace_is_interpolated();
        let columns = trace_table.axis_iter(COL_AXIS).into_par_iter().map(|col| {
            let col = col.as_slice().unwrap();
            if trace_is_interpolated {
                // the copy is negligible compared to the evaluation
                Polynomial::new(col.to_vec()).batch_evaluate(&indeterminates)
            } else {
                Polynomial::coset_extrapolate(offset, col, &indeterminates)
            }
        });

        // add trace randomizers to their columns
        // todo: this could be done using `Polynomial::batch_evaluate` if that
        //   function had more general trait bounds 🤷
        let zerofier_evals = indeterminates
            .par_iter()
            .map(|&i| domains.trace.evaluate_zerofier(i))
            .collect::<Vec<_>>();

        let trace_randomizers = (0..Self::NUM_COLUMNS).into_par_iter().map(|col_idx| {
            self.trace_randomizer_for_column(col_idx)
                .into_owned()
                .batch_evaluate(&indeterminates)
        });

        let columns = columns
            .zip_eq(trace_randomizers)
            .flat_map(|(trace_col, rand)| {
                debug_assert_eq!(trace_col.len(), rand.len());
                debug_assert_eq!(trace_col.len(), zerofier_evals.len());
                izip!(trace_col, rand, &zerofier_evals)
                    .map(|(t, r, &z)| t + r * z)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<Self::Field>>();

        // transpose the resulting matrix out-of-place
        let n = row_indices.len();
        let mut rows = vec![Vec::with_capacity(Self::NUM_COLUMNS); n];
        for column in columns.chunks_exact(n) {
            for (row, &element) in rows.iter_mut().zip(column) {
                row.push(element)
            }
        }
        profiler!(stop "recompute rows");

        rows
    }
}

/// Offset a seed for use with a [random-number generator](StdRng).
///
/// This is a linear function: offsetting some `seed` by `a` and the result by
/// `b` is the same as offsetting the `seed` by `a + b`.
///
/// When constructing a random-number generator from an offset seed, make sure
/// to use an offset that has not been used before. Here is an overview of the
/// offsets in use, as well as their respective purpose:
///
/// | offset                                   | purpose                      |
/// |:-----------------------------------------|:-----------------------------|
/// | 0..[num_main_columns]                    | trace randomizers main table |
/// | [num_main_columns]..[num_aux_columns]    | trace randomizers aux table  |
/// | [num_main_columns]+[num_aux_columns]     | batch randomizer             |
/// | [num_main_columns]+[num_aux_columns] + 1 | quotient table randomizer    |
///
/// [num_main_columns]: MasterMainTable::NUM_COLUMNS
/// [num_aux_columns]: MasterAuxTable::NUM_COLUMNS
pub(crate) fn offset_rng_seed<B>(
    mut seed: <StdRng as SeedableRng>::Seed,
    offset: B,
) -> <StdRng as SeedableRng>::Seed
where
    B: ToBytes,
    <B as ToBytes>::Bytes: IntoIterator<Item = u8>,
{
    // Ensure that the operation is independent of the target's pointer width
    // to accommodate offsets  of type `{u, i}size`: `to_le_bytes` yields any
    // leading zeros _after_ bits of lesser significance.
    // Note that this does not _guarantee_ portability across architectures, as
    // `rand::StdRng` is specifically documented as being not portable, but in
    // practice, it does seem to be portable (enough).
    let offset_bytes = offset.to_le_bytes();
    let offset_bytes = offset_bytes.as_ref();

    // Perform wrapping addition of the offset into the seed bytes, propagating
    // carries across the entire seed.
    let mut carry = 0;
    for seed_byte_and_addend in seed.iter_mut().zip_longest(offset_bytes) {
        let (seed_byte, addend) = match seed_byte_and_addend {
            EitherOrBoth::Both(seed_byte, &addend) => (seed_byte, addend),
            EitherOrBoth::Left(seed_byte) => (seed_byte, 0),
            EitherOrBoth::Right(_) => panic!("internal error: offset len must not exceed seed len"),
        };
        let sum = u16::from(*seed_byte) + u16::from(addend) + carry;
        *seed_byte = (sum & 0xFF) as u8;
        carry = sum >> 8;
    }

    seed
}

/// The Master Main Table, as described in the [module documentation][self].
#[derive(Debug, Clone)]
pub struct MasterMainTable {
    pub num_trace_randomizers: usize,

    program_table_len: usize,
    main_execution_len: usize,
    op_stack_table_len: usize,
    ram_table_len: usize,
    hash_coprocessor_execution_len: usize,
    cascade_table_len: usize,
    u32_coprocessor_execution_len: usize,

    domains: ProverDomains,

    trace_table: Array2<BFieldElement>,
    trace_randomizer_seed: <StdRng as SeedableRng>::Seed,

    low_degree_extended_table: Option<Array2<BFieldElement>>,

    /// See [`MasterTable::take_working_table`].
    working_table: Option<WorkingTable<BFieldElement>>,

    /// See [`MasterTable::trace_is_interpolated`].
    trace_is_interpolated: bool,
}

/// The Master Auxiliary Table, as described in the
/// [module documentation][self].
#[derive(Debug, Clone)]
pub struct MasterAuxTable {
    pub num_trace_randomizers: usize,
    domains: ProverDomains,

    trace_table: Array2<XFieldElement>,
    trace_randomizer_seed: <StdRng as SeedableRng>::Seed,

    /// The [trace randomizers][Self::trace_randomizer_for_column] of the batch
    /// randomizer columns. Unlike those of any other column, they are long
    /// (see [`Self::num_trace_randomizers_for_column`]), take a while to
    /// generate, and are needed in several steps of proving.
    batch_randomizer_trace_randomizers:
        [OnceLock<Polynomial<'static, XFieldElement>>; NUM_BATCH_RANDOMIZERS],

    low_degree_extended_table: Option<Array2<XFieldElement>>,

    /// See [`MasterTable::take_working_table`].
    working_table: Option<WorkingTable<XFieldElement>>,

    /// See [`MasterTable::trace_is_interpolated`].
    trace_is_interpolated: bool,
}

impl MasterTable for MasterMainTable {
    type Field = BFieldElement;
    const NUM_COLUMNS: usize = air::table::NUM_MAIN_COLUMNS
        + crate::table::degree_lowering::DegreeLoweringMainColumn::COUNT;
    const NUM_CONSTRAINED_COLUMNS: usize = Self::NUM_COLUMNS;

    fn domains(&self) -> ProverDomains {
        self.domains
    }

    fn trace_table(&self) -> ArrayView2<'_, BFieldElement> {
        self.trace_table.view()
    }

    fn trace_table_mut(&mut self) -> ArrayViewMut2<'_, BFieldElement> {
        self.trace_table.view_mut()
    }

    fn trace_is_interpolated(&self) -> bool {
        self.trace_is_interpolated
    }

    fn set_trace_is_interpolated(&mut self, trace_is_interpolated: bool) {
        self.trace_is_interpolated = trace_is_interpolated;
    }

    fn quotient_domain_table(&self) -> Option<ArrayView2<'_, BFieldElement>> {
        let table = &self.low_degree_extended_table.as_ref()?;
        let nrows = table.nrows();

        if self.domains.quotient.len() < nrows {
            let unit_distance = nrows / self.domains.quotient.len();
            Some(table.slice(s![0..nrows;unit_distance, ..]))
        } else {
            Some(table.view())
        }
    }

    fn memoize_low_degree_extended_table(
        &mut self,
        low_degree_extended_columns: Array2<BFieldElement>,
    ) {
        self.low_degree_extended_table = Some(low_degree_extended_columns);
    }

    fn clear_cache(&mut self) {
        drop(self.low_degree_extended_table.take());
    }

    fn take_working_table(&mut self) -> Option<WorkingTable<BFieldElement>> {
        self.working_table.take()
    }

    fn keep_working_table(&mut self, working_table: WorkingTable<BFieldElement>) {
        self.working_table = Some(working_table);
    }

    fn fri_domain_table(&self) -> Option<ArrayView2<'_, BFieldElement>> {
        let table = self.low_degree_extended_table.as_ref()?;
        let nrows = table.nrows();
        if nrows > self.domains.fri.len() {
            let unit_step = nrows / self.domains.fri.len();
            Some(table.slice(s![0..nrows;unit_step, ..]))
        } else {
            Some(table.view())
        }
    }

    fn trace_randomizer_seed(&self) -> <StdRng as SeedableRng>::Seed {
        self.trace_randomizer_seed
    }

    fn num_trace_randomizers(&self) -> usize {
        self.num_trace_randomizers
    }
}

impl MasterTable for MasterAuxTable {
    type Field = XFieldElement;
    const NUM_COLUMNS: usize = air::table::NUM_AUX_COLUMNS
        + crate::table::degree_lowering::DegreeLoweringAuxColumn::COUNT
        + NUM_BATCH_RANDOMIZERS;

    // the batch randomizers are not constrained
    const NUM_CONSTRAINED_COLUMNS: usize = Self::NUM_COLUMNS - NUM_BATCH_RANDOMIZERS;

    fn domains(&self) -> ProverDomains {
        self.domains
    }

    fn trace_table(&self) -> ArrayView2<'_, XFieldElement> {
        // A table that only has the batch randomizers is narrower; see
        // `MasterMainTable::prepare_batch_randomizers`.
        let num_columns = Self::NUM_COLUMNS.min(self.trace_table.ncols());
        self.trace_table.slice(s![.., ..num_columns])
    }

    fn trace_table_mut(&mut self) -> ArrayViewMut2<'_, XFieldElement> {
        let num_columns = Self::NUM_COLUMNS.min(self.trace_table.ncols());
        self.trace_table.slice_mut(s![.., ..num_columns])
    }

    fn trace_is_interpolated(&self) -> bool {
        self.trace_is_interpolated
    }

    fn set_trace_is_interpolated(&mut self, trace_is_interpolated: bool) {
        self.trace_is_interpolated = trace_is_interpolated;
    }

    fn quotient_domain_table(&self) -> Option<ArrayView2<'_, XFieldElement>> {
        let table = self.low_degree_extended_table.as_ref()?;
        let nrows = table.nrows();
        if nrows > self.domains.quotient.len() {
            let unit_distance = nrows / self.domains.quotient.len();
            Some(table.slice(s![0..nrows;unit_distance, ..]))
        } else {
            Some(table.view())
        }
    }

    fn memoize_low_degree_extended_table(
        &mut self,
        low_degree_extended_columns: Array2<XFieldElement>,
    ) {
        self.low_degree_extended_table = Some(low_degree_extended_columns);
    }

    fn clear_cache(&mut self) {
        drop(self.low_degree_extended_table.take());
    }

    fn take_working_table(&mut self) -> Option<WorkingTable<XFieldElement>> {
        self.working_table.take()
    }

    fn keep_working_table(&mut self, working_table: WorkingTable<XFieldElement>) {
        self.working_table = Some(working_table);
    }

    fn fri_domain_table(&self) -> Option<ArrayView2<'_, XFieldElement>> {
        let table = self.low_degree_extended_table.as_ref()?;
        let nrows = table.nrows();
        if nrows > self.domains.fri.len() {
            let unit_step = nrows / self.domains.fri.len();
            Some(table.slice(s![0..nrows;unit_step, ..]))
        } else {
            Some(table.view())
        }
    }

    fn trace_randomizer_seed(&self) -> <StdRng as SeedableRng>::Seed {
        self.trace_randomizer_seed
    }

    fn num_trace_randomizers(&self) -> usize {
        self.num_trace_randomizers
    }

    fn num_trace_randomizers_for_column(&self, idx: usize) -> usize {
        if idx >= Self::NUM_COLUMNS - NUM_BATCH_RANDOMIZERS {
            self.domains.trace.len()
        } else {
            self.num_trace_randomizers
        }
    }

    fn trace_randomizer_for_column(&self, idx: usize) -> Polynomial<'_, XFieldElement> {
        assert!(idx < Self::NUM_COLUMNS);

        let seed = self.trace_randomizer_seed;
        let num_trace_randomizers = self.num_trace_randomizers_for_column(idx);
        let Some(batch_randomizer_idx) = idx.checked_sub(Self::NUM_COLUMNS - NUM_BATCH_RANDOMIZERS)
        else {
            return trace_randomizer(seed, idx, num_trace_randomizers);
        };
        let randomizer = self.batch_randomizer_trace_randomizers[batch_randomizer_idx]
            .get_or_init(|| trace_randomizer(seed, idx, num_trace_randomizers));

        Polynomial::new_borrowed(randomizer.coefficients())
    }
}

/// The trace randomizer for the column with the given index. See also
/// [`MasterTable::trace_randomizer_for_column`].
fn trace_randomizer<FF>(
    seed: <StdRng as SeedableRng>::Seed,
    column_idx: usize,
    num_trace_randomizers: usize,
) -> Polynomial<'static, FF>
where
    FF: FiniteField,
    StandardUniform: Distribution<FF>,
{
    let mut rng = StdRng::from_seed(offset_rng_seed(seed, column_idx));
    let coefficients = (0..num_trace_randomizers).map(|_| rng.random()).collect();
    Polynomial::new(coefficients)
}

/// The working memory of the code paths that do not cache the low-degree
/// extended trace. See [`MasterTable::take_working_table`].
#[derive(Debug)]
pub struct WorkingTable<FF> {
    /// A column-major table of the trace table's dimensions.
    pub table: Array2<MaybeUninit<FF>>,

    /// If set, every element of the table is initialized: column `i` holds
    /// the values of the trace-randomized column `i` on the coset of the trace
    /// domain that has this offset. Else, the table's content is arbitrary.
    pub coset_offset: Option<BFieldElement>,
}

// Not derived: `MaybeUninit<FF>` is `Clone` only if `FF` is `Copy`.
impl<FF: Copy> Clone for WorkingTable<FF> {
    fn clone(&self) -> Self {
        Self {
            table: self.table.clone(),
            coset_offset: self.coset_offset,
        }
    }
}

impl<FF> WorkingTable<FF> {
    /// A table of the given dimensions with arbitrary content.
    pub fn new(num_rows: usize, num_columns: usize) -> Self {
        Self {
            table: ndarray_helper::uninitialized_column_major_table(num_rows, num_columns),
            coset_offset: None,
        }
    }
}

/// Split a master table into its constituent tables.
///
/// The returned tables are in the order of [`TableId`], which means that the
/// table with a given ID is at index `id as usize`. Columns that belong to none
/// of the tables, like those of the degree-lowering table, are not part of any
/// returned view.
///
/// The column layout is taken from `column_indices_for_table`, making that
/// function the only place that relates tables to columns.
///
/// # Panics
///
/// Panics if the tables' columns, taken in the order of [`TableId`], are not
/// contiguous or do not start at column 0.
fn split_into_tables<FF: Debug>(
    master_table: ArrayViewMut2<'_, FF>,
    column_indices_for_table: fn(TableId) -> Range<usize>,
) -> [ArrayViewMut2<'_, FF>; TableId::COUNT] {
    let mut boundaries = vec![0];
    for id in TableId::iter() {
        let Range { start, end } = column_indices_for_table(id);
        assert_eq!(boundaries.last(), Some(&start), "{id} table is misplaced");
        boundaries.push(end);
    }

    horizontal_multi_slice_mut(master_table, &boundaries)
        .try_into()
        .unwrap()
}

type PadFunction = fn(ArrayViewMut2<BFieldElement>, usize);
type ExtendFunction = fn(ArrayView2<BFieldElement>, ArrayViewMut2<XFieldElement>, &Challenges);

impl MasterMainTable {
    /// The number of columns in this table.
    //
    // Repeated to make the constant public despite the trait being private.
    pub const NUM_COLUMNS: usize = <Self as MasterTable>::NUM_COLUMNS;

    /// A main table without a trace table: for provers that build the trace
    /// table elsewhere and only need what else the main table knows, like its
    /// domains and its randomizers.
    pub fn new_without_trace_table(
        aet: &AlgebraicExecutionTrace,
        domains: ProverDomains,
        num_trace_randomizers: usize,
        trace_randomizer_seed: <StdRng as SeedableRng>::Seed,
    ) -> Self {
        Self {
            num_trace_randomizers,
            program_table_len: aet.height_of_table(TableId::Program),
            main_execution_len: aet.height_of_table(TableId::Processor),
            op_stack_table_len: aet.height_of_table(TableId::OpStack),
            ram_table_len: aet.height_of_table(TableId::Ram),
            hash_coprocessor_execution_len: aet.height_of_table(TableId::Hash),
            cascade_table_len: aet.height_of_table(TableId::Cascade),
            u32_coprocessor_execution_len: aet.height_of_table(TableId::U32),
            domains,
            trace_table: Array2::zeros((domains.trace.len(), 0).f()),
            trace_randomizer_seed,
            low_degree_extended_table: None,
            working_table: None,
            trace_is_interpolated: false,
        }
    }

    pub fn new(
        aet: &AlgebraicExecutionTrace,
        domains: ProverDomains,
        num_trace_randomizers: usize,
        trace_randomizer_seed: <StdRng as SeedableRng>::Seed,
    ) -> Self {
        // column majority (“`F`”) for contiguous column slices
        let trace_table = ndarray_helper::par_zeros((domains.trace.len(), Self::NUM_COLUMNS).f());

        let mut master_main_table = Self {
            num_trace_randomizers,
            program_table_len: aet.height_of_table(TableId::Program),
            main_execution_len: aet.height_of_table(TableId::Processor),
            op_stack_table_len: aet.height_of_table(TableId::OpStack),
            ram_table_len: aet.height_of_table(TableId::Ram),
            hash_coprocessor_execution_len: aet.height_of_table(TableId::Hash),
            cascade_table_len: aet.height_of_table(TableId::Cascade),
            u32_coprocessor_execution_len: aet.height_of_table(TableId::U32),
            domains,
            trace_table,
            trace_randomizer_seed,
            low_degree_extended_table: None,
            working_table: None,
            trace_is_interpolated: false,
        };

        let mut tables = split_into_tables(
            master_main_table.trace_table.view_mut(),
            Self::column_indices_for_table,
        )
        .map(Some);
        let mut table = |id: TableId| tables[id as usize].take().unwrap();
        let program_table = table(TableId::Program);
        let processor_table = table(TableId::Processor);
        let op_stack_table = table(TableId::OpStack);
        let ram_table = table(TableId::Ram);
        let jump_stack_table = table(TableId::JumpStack);
        let hash_table = table(TableId::Hash);
        let cascade_table = table(TableId::Cascade);
        let lookup_table = table(TableId::Lookup);
        let u32_table = table(TableId::U32);

        // The tables are independent of each other, with one exception: the
        // processor table needs the clock jump differences of the memory-like
        // tables. Those are known as soon as the memory-like tables' rows are
        // sorted, which is early. Hence, all tables are filled concurrently,
        // with the processor table starting a little later. The tables do not
        // show up in the profile individually: the profiler is local to this
        // thread, and the tables are filled on threads of the pool.
        rayon::scope(|scope| {
            scope.spawn(|_| ProgramTable::fill(program_table, aet, ()));
            scope.spawn(|_| HashTable::fill(hash_table, aet, ()));
            scope.spawn(|_| CascadeTable::fill(cascade_table, aet, ()));
            scope.spawn(|_| LookupTable::fill(lookup_table, aet, ()));
            scope.spawn(|_| U32Table::fill(u32_table, aet, ()));

            let ((op_stack, jump_stack), (ram, fill_remaining_ram_table_columns)) = rayon::join(
                || {
                    rayon::join(
                        || OpStackTable::fill(op_stack_table, aet, ()),
                        || JumpStackTable::fill(jump_stack_table, aet, ()),
                    )
                },
                || crate::table::ram::fill_in_two_steps(ram_table, aet),
            );

            // the remaining columns of the RAM table take the longest
            scope.spawn(|_| fill_remaining_ram_table_columns());

            let clk_jump_diffs = ClkJumpDiffs {
                op_stack,
                ram,
                jump_stack,
            };
            ProcessorTable::fill(processor_table, aet, clk_jump_diffs);
        });

        // Filling the degree-lowering table only makes sense after padding has
        // happened. Hence, this table is omitted here.

        master_main_table
    }

    /// Pad the trace to the next power of two using the various, table-specific
    /// padding rules. All tables must have the same height for reasons of
    /// verifier efficiency. Furthermore, that height must be a power of two
    /// for reasons of prover efficiency. Concretely, the Number Theory
    /// Transform (NTT) performed by the prover is particularly
    /// efficient over the used base field when the number of rows is a power of
    /// two.
    pub fn pad(&mut self) {
        assert!(
            !self.trace_is_interpolated,
            "trace must not be interpolated"
        );

        let table_lengths = self.all_table_lengths();

        let tables = split_into_tables(self.trace_table.view_mut(), Self::column_indices_for_table);

        profiler!(start "pad original tables");
        let all_pad_functions: [PadFunction; TableId::COUNT] = [
            ProgramTable::pad,
            ProcessorTable::pad,
            OpStackTable::pad,
            RamTable::pad,
            JumpStackTable::pad,
            HashTable::pad,
            CascadeTable::pad,
            LookupTable::pad,
            U32Table::pad,
        ];

        all_pad_functions
            .into_par_iter()
            .zip_eq(tables)
            .zip_eq(table_lengths)
            .for_each(|((pad, table), table_length)| pad(table, table_length));
        profiler!(stop "pad original tables");

        profiler!(start "fill degree-lowering table");
        DegreeLoweringTable::fill_derived_main_columns(self.trace_table_mut());
        profiler!(stop "fill degree-lowering table");
    }

    fn all_table_lengths(&self) -> [usize; TableId::COUNT] {
        let processor_table_len = self.main_execution_len;
        let jump_stack_table_len = self.main_execution_len;

        [
            self.program_table_len,
            processor_table_len,
            self.op_stack_table_len,
            self.ram_table_len,
            jump_stack_table_len,
            self.hash_coprocessor_execution_len,
            self.cascade_table_len,
            AlgebraicExecutionTrace::LOOKUP_TABLE_HEIGHT,
            self.u32_coprocessor_execution_len,
        ]
    }

    /// Create a `MasterAuxTable` from a `MasterMainTable` by `.extend()`ing
    /// each individual main table. The `.extend()` for each table is
    /// specific to that table, but always involves adding some number of
    /// columns.
    pub fn extend(&self, challenges: &Challenges) -> MasterAuxTable {
        assert!(
            !self.trace_is_interpolated,
            "trace must not be interpolated"
        );

        let mut master_aux_table =
            self.aux_table_with_num_columns(MasterAuxTable::NUM_COLUMNS, Some(challenges));

        profiler!(start "fill degree lowering table");
        DegreeLoweringTable::fill_derived_aux_columns(
            self.trace_table(),
            master_aux_table.trace_table_mut(),
            challenges,
        );
        profiler!(stop "fill degree lowering table");

        master_aux_table
    }

    /// A [`MasterAuxTable`] whose trace table only has the columns of the
    /// batch randomizers: for when all other columns are computed elsewhere.
    /// Such a table gives access to the batch randomizers and to all columns'
    /// trace randomizers, but not much else.
    pub fn prepare_batch_randomizers(&self) -> MasterAuxTable {
        self.aux_table_with_num_columns(NUM_BATCH_RANDOMIZERS, None)
    }

    /// The batch randomizers are the trace table's last columns. The columns
    /// before them, which must be all others or none, are filled if and only
    /// if challenges are given.
    fn aux_table_with_num_columns(
        &self,
        num_columns: usize,
        challenges: Option<&Challenges>,
    ) -> MasterAuxTable {
        // a seed that hasn't been used for any main table trace randomizer
        let aux_table_trace_randomizer_seed =
            offset_rng_seed(self.trace_randomizer_seed(), Self::NUM_COLUMNS);

        profiler!(start "initialize master table");
        // column majority (“`F`”) for contiguous column slices
        let aux_trace_table_shape = (self.trace_table().nrows(), num_columns).f();
        let aux_trace_table = ndarray_helper::par_zeros(aux_trace_table_shape);
        let randomizers_start = num_columns - NUM_BATCH_RANDOMIZERS;
        let first_randomizer_column = MasterAuxTable::NUM_COLUMNS - NUM_BATCH_RANDOMIZERS;
        profiler!(stop "initialize master table");

        let mut master_aux_table = MasterAuxTable {
            num_trace_randomizers: self.num_trace_randomizers,
            domains: self.domains,
            trace_table: aux_trace_table,
            trace_randomizer_seed: aux_table_trace_randomizer_seed,
            batch_randomizer_trace_randomizers: [const { OnceLock::new() }; NUM_BATCH_RANDOMIZERS],
            low_degree_extended_table: None,
            working_table: None,
            trace_is_interpolated: false,
        };

        profiler!(start "slice master table");
        let (aux_trace_table, mut batch_randomizers) = master_aux_table
            .trace_table
            .view_mut()
            .split_at(COL_AXIS, randomizers_start);
        let auxiliary_tables = challenges.map(|challenges| {
            let tables =
                split_into_tables(aux_trace_table, MasterAuxTable::column_indices_for_table);
            (tables, challenges)
        });
        profiler!(stop "slice master table");

        // Both the batch randomizers and their trace randomizers are long
        // sequences of random elements, the generation of which is inherently
        // sequential. Generating them alongside the tables' extension hides
        // the latency.
        profiler!(start "all tables");
        let trace_len = self.domains.trace.len();
        let batch_randomizer_trace_randomizers =
            &master_aux_table.batch_randomizer_trace_randomizers;
        rayon::scope(|scope| {
            scope.spawn(|_| {
                // a seed that won't be used for any aux table trace randomizer
                let batch_randomizer_seed =
                    offset_rng_seed(aux_table_trace_randomizer_seed, MasterAuxTable::NUM_COLUMNS);
                let mut rng = StdRng::from_seed(batch_randomizer_seed);
                batch_randomizers.mapv_inplace(|_| rng.random());
            });
            for (idx, cell) in (first_randomizer_column..).zip(batch_randomizer_trace_randomizers) {
                scope.spawn(move |_| {
                    let seed = aux_table_trace_randomizer_seed;
                    cell.get_or_init(|| trace_randomizer(seed, idx, trace_len));
                });
            }

            let Some((auxiliary_tables, challenges)) = auxiliary_tables else {
                return;
            };
            Self::all_extend_functions()
                .into_par_iter()
                .zip_eq(self.main_tables_for_extending())
                .zip_eq(auxiliary_tables)
                .for_each(|((extend, main_table), aux_table)| {
                    extend(main_table, aux_table, challenges)
                });
        });
        profiler!(stop "all tables");

        master_aux_table
    }

    fn all_extend_functions() -> [ExtendFunction; TableId::COUNT] {
        [
            ProgramTable::extend,
            ProcessorTable::extend,
            OpStackTable::extend,
            RamTable::extend,
            JumpStackTable::extend,
            HashTable::extend,
            CascadeTable::extend,
            LookupTable::extend,
            U32Table::extend,
        ]
    }

    fn main_tables_for_extending(&self) -> [ArrayView2<'_, BFieldElement>; TableId::COUNT] {
        [
            self.table(TableId::Program),
            self.table(TableId::Processor),
            self.table(TableId::OpStack),
            self.table(TableId::Ram),
            self.table(TableId::JumpStack),
            self.table(TableId::Hash),
            self.table(TableId::Cascade),
            self.table(TableId::Lookup),
            self.table(TableId::U32),
        ]
    }

    fn column_indices_for_table(id: TableId) -> Range<usize> {
        match id {
            TableId::Program => PROGRAM_TABLE_START..PROGRAM_TABLE_END,
            TableId::Processor => PROCESSOR_TABLE_START..PROCESSOR_TABLE_END,
            TableId::OpStack => OP_STACK_TABLE_START..OP_STACK_TABLE_END,
            TableId::Ram => RAM_TABLE_START..RAM_TABLE_END,
            TableId::JumpStack => JUMP_STACK_TABLE_START..JUMP_STACK_TABLE_END,
            TableId::Hash => HASH_TABLE_START..HASH_TABLE_END,
            TableId::Cascade => CASCADE_TABLE_START..CASCADE_TABLE_END,
            TableId::Lookup => LOOKUP_TABLE_START..LOOKUP_TABLE_END,
            TableId::U32 => U32_TABLE_START..U32_TABLE_END,
        }
    }

    /// A view of the specified table, without any randomizers.
    ///
    /// The view holds the table's trace only as long as the prover has not
    /// replaced the trace by the coefficients of its interpolants, which it
    /// does in place once it no longer needs the trace itself.
    pub fn table(&self, table_id: TableId) -> ArrayView2<'_, BFieldElement> {
        let column_indices = Self::column_indices_for_table(table_id);
        self.trace_table.slice(s![.., column_indices])
    }

    /// A mutable view of the specified table, without any randomizers.
    ///
    /// The view holds the table's trace only as long as the prover has not
    /// replaced the trace by the coefficients of its interpolants, which it
    /// does in place once it no longer needs the trace itself.
    pub fn table_mut(&mut self, table_id: TableId) -> ArrayViewMut2<'_, BFieldElement> {
        let column_indices = Self::column_indices_for_table(table_id);
        self.trace_table.slice_mut(s![.., column_indices])
    }

    pub fn try_to_main_row<T: FiniteField>(row: Array1<T>) -> Result<MainRow<T>, ProvingError> {
        let err = || ProvingError::TableRowConversionError {
            expected_len: Self::NUM_COLUMNS,
            actual_len: row.len(),
        };
        row.to_vec().try_into().map_err(|_| err())
    }
}

impl MasterAuxTable {
    /// The number of columns in this table, including the randomizer
    /// polynomials.
    //
    // Repeated to make the constant public despite the trait being private.
    pub const NUM_COLUMNS: usize = <Self as MasterTable>::NUM_COLUMNS;

    fn column_indices_for_table(id: TableId) -> Range<usize> {
        match id {
            TableId::Program => AUX_PROGRAM_TABLE_START..AUX_PROGRAM_TABLE_END,
            TableId::Processor => AUX_PROCESSOR_TABLE_START..AUX_PROCESSOR_TABLE_END,
            TableId::OpStack => AUX_OP_STACK_TABLE_START..AUX_OP_STACK_TABLE_END,
            TableId::Ram => AUX_RAM_TABLE_START..AUX_RAM_TABLE_END,
            TableId::JumpStack => AUX_JUMP_STACK_TABLE_START..AUX_JUMP_STACK_TABLE_END,
            TableId::Hash => AUX_HASH_TABLE_START..AUX_HASH_TABLE_END,
            TableId::Cascade => AUX_CASCADE_TABLE_START..AUX_CASCADE_TABLE_END,
            TableId::Lookup => AUX_LOOKUP_TABLE_START..AUX_LOOKUP_TABLE_END,
            TableId::U32 => AUX_U32_TABLE_START..AUX_U32_TABLE_END,
        }
    }

    /// A view of the specified table, without any randomizers.
    ///
    /// The view holds the table's trace only as long as the prover has not
    /// replaced the trace by the coefficients of its interpolants, which it
    /// does in place once it no longer needs the trace itself.
    pub fn table(&self, table_id: TableId) -> ArrayView2<'_, XFieldElement> {
        let column_indices = Self::column_indices_for_table(table_id);
        self.trace_table.slice(s![.., column_indices])
    }

    /// A mutable view of the specified table, without any randomizers.
    ///
    /// The view holds the table's trace only as long as the prover has not
    /// replaced the trace by the coefficients of its interpolants, which it
    /// does in place once it no longer needs the trace itself.
    pub fn table_mut(&mut self, table_id: TableId) -> ArrayViewMut2<'_, XFieldElement> {
        let column_indices = Self::column_indices_for_table(table_id);
        self.trace_table.slice_mut(s![.., column_indices])
    }

    pub fn try_to_aux_row(row: Array1<XFieldElement>) -> Result<AuxiliaryRow, ProvingError> {
        let err = || ProvingError::TableRowConversionError {
            expected_len: Self::NUM_COLUMNS,
            actual_len: row.len(),
        };
        row.to_vec().try_into().map_err(|_| err())
    }
}

pub(crate) fn max_degree_with_origin(
    interpolant_degree: isize,
    padded_height: usize,
) -> DegreeWithOrigin {
    all_degrees_with_origin(interpolant_degree, padded_height)
        .into_iter()
        .max()
        .unwrap()
}

pub fn initial_quotient_zerofier_inverse(
    quotient_domain: ArithmeticDomain,
) -> Array1<BFieldElement> {
    let zerofier_codeword = quotient_domain
        .values()
        .into_par_iter()
        .map(|x| x - bfe!(1))
        .collect();
    BFieldElement::par_batch_inversion(zerofier_codeword).into()
}

pub fn consistency_quotient_zerofier_inverse(
    trace_domain: ArithmeticDomain,
    quotient_domain: ArithmeticDomain,
) -> Array1<BFieldElement> {
    let zerofier_codeword = quotient_domain
        .values()
        .into_par_iter()
        .map(|x| x.mod_pow_u32(trace_domain.len() as u32) - bfe!(1))
        .collect();
    BFieldElement::par_batch_inversion(zerofier_codeword).into()
}

pub fn transition_quotient_zerofier_inverse(
    trace_domain: ArithmeticDomain,
    quotient_domain: ArithmeticDomain,
) -> Array1<BFieldElement> {
    let trace_domain_generator_inverse = trace_domain.generator().inverse();
    let quotient_domain_values = quotient_domain.values();

    let subgroup_zerofier: Vec<_> = quotient_domain_values
        .par_iter()
        .map(|domain_value| domain_value.mod_pow_u32(trace_domain.len() as u32) - bfe!(1))
        .collect();
    let subgroup_zerofier_inverse = BFieldElement::par_batch_inversion(subgroup_zerofier);
    let zerofier_inverse: Vec<_> = quotient_domain_values
        .into_par_iter()
        .zip_eq(subgroup_zerofier_inverse.into_par_iter())
        .map(|(domain_value, sub_z_inv)| {
            (domain_value - trace_domain_generator_inverse) * sub_z_inv
        })
        .collect();
    zerofier_inverse.into()
}

pub fn terminal_quotient_zerofier_inverse(
    trace_domain: ArithmeticDomain,
    quotient_domain: ArithmeticDomain,
) -> Array1<BFieldElement> {
    // The zerofier for the terminal quotient has a root in the last
    // value in the cyclical group generated from the trace domain's generator.
    let trace_domain_generator_inverse = trace_domain.generator().inverse();
    let zerofier_codeword = quotient_domain
        .values()
        .into_par_iter()
        .map(|x| x - trace_domain_generator_inverse)
        .collect();
    BFieldElement::par_batch_inversion(zerofier_codeword).into()
}

/// Computes the quotient codeword, which is the randomized linear combination
/// of all individual quotients.
///
/// About assigning weights to quotients: the quotients are ordered by category
/// – initial, consistency, transition, and then terminal. Within each category,
/// the quotients follow the canonical order of the tables. The last column
/// holds the terminal quotient of the cross-table argument, which is strictly
/// speaking not a table. The order of the quotients is not actually important.
/// However, it must be consistent between [prover] and [verifier].
///
/// [prover]: crate::stark::Stark::prove
/// [verifier]: crate::stark::Stark::verify
pub fn all_quotients_combined(
    quotient_domain_master_main_table: ArrayView2<BFieldElement>,
    quotient_domain_master_aux_table: ArrayView2<XFieldElement>,
    trace_domain: ArithmeticDomain,
    quotient_domain: ArithmeticDomain,
    challenges: &Challenges,
    quotient_weights: &[XFieldElement],
) -> Vec<XFieldElement> {
    // Rows are gathered into small, row-major buffers before evaluating the
    // constraints on them: the generated constraint evaluation code accesses
    // the rows' elements by index, which is notably faster for contiguous
    // rows than for rows of a column-major table. Larger chunks read longer
    // contiguous pieces of every column, which helps the hardware
    // prefetchers; the two buffers should still fit into the L2 cache.
    const ROWS_PER_CHUNK: usize = 64;

    assert_eq!(
        quotient_domain.len(),
        quotient_domain_master_main_table.nrows(),
    );
    assert_eq!(
        quotient_domain.len(),
        quotient_domain_master_aux_table.nrows()
    );
    assert_eq!(MasterAuxTable::NUM_CONSTRAINTS, quotient_weights.len());

    profiler!(start "zerofier inverse");
    let initial_zerofier_inverse = initial_quotient_zerofier_inverse(quotient_domain);
    let consistency_zerofier_inverse =
        consistency_quotient_zerofier_inverse(trace_domain, quotient_domain);
    let transition_zerofier_inverse =
        transition_quotient_zerofier_inverse(trace_domain, quotient_domain);
    let terminal_zerofier_inverse =
        terminal_quotient_zerofier_inverse(trace_domain, quotient_domain);
    profiler!(stop "zerofier inverse");

    profiler!(start "evaluate AIR, compute quotient codeword");

    let num_rows = quotient_domain.len();
    let unit_distance = num_rows / trace_domain.len();
    let mut quotient_codeword = vec![XFieldElement::ZERO; num_rows];
    quotient_codeword
        .par_chunks_mut(ROWS_PER_CHUNK)
        .enumerate()
        .for_each(|(chunk_idx, quotient_values)| {
            let first_row = chunk_idx * ROWS_PER_CHUNK;
            let num_chunk_rows = quotient_values.len();
            // The “next” rows are the current rows, shifted by the unit
            // distance. Gathering both at once copies the overlap only once.
            let num_gathered_rows = num_chunk_rows + unit_distance;
            let rows_main = gather_rows(
                quotient_domain_master_main_table,
                first_row,
                num_gathered_rows,
            );
            let rows_aux = gather_rows(
                quotient_domain_master_aux_table,
                first_row,
                num_gathered_rows,
            );

            for (i, quotient_value) in quotient_values.iter_mut().enumerate() {
                let row_index = first_row + i;
                let current_row_main = rows_main.row(i);
                let current_row_aux = rows_aux.row(i);
                let next_row_main = rows_main.row(i + unit_distance);
                let next_row_aux = rows_aux.row(i + unit_distance);

                *quotient_value = combined_quotient_value(
                    [current_row_main, next_row_main],
                    [current_row_aux, next_row_aux],
                    challenges,
                    quotient_weights,
                    [
                        initial_zerofier_inverse[row_index],
                        consistency_zerofier_inverse[row_index],
                        transition_zerofier_inverse[row_index],
                        terminal_zerofier_inverse[row_index],
                    ],
                );
            }
        });
    profiler!(stop "evaluate AIR, compute quotient codeword");

    quotient_codeword
}

/// The value of the quotient codeword – the randomized linear combination of
/// all individual quotients – in one point, given the main and auxiliary rows
/// in that point (“current”) and in the point's successor (“next”).
///
/// The inverses of the zerofiers in that point are expected in the order
/// initial, consistency, transition, terminal.
#[inline(always)]
fn combined_quotient_value(
    [current_row_main, next_row_main]: [ArrayView1<BFieldElement>; 2],
    [current_row_aux, next_row_aux]: [ArrayView1<XFieldElement>; 2],
    challenges: &Challenges,
    quotient_weights: &[XFieldElement],
    [
        initial_zerofier_inverse,
        consistency_zerofier_inverse,
        transition_zerofier_inverse,
        terminal_zerofier_inverse,
    ]: [BFieldElement; 4],
) -> XFieldElement {
    let init_section_end = MasterAuxTable::NUM_INITIAL_CONSTRAINTS;
    let cons_section_end = init_section_end + MasterAuxTable::NUM_CONSISTENCY_CONSTRAINTS;
    let tran_section_end = cons_section_end + MasterAuxTable::NUM_TRANSITION_CONSTRAINTS;

    let initial_constraint_values =
        MasterAuxTable::evaluate_initial_constraints(current_row_main, current_row_aux, challenges);
    let initial_inner_product = inner_product(
        &initial_constraint_values,
        &quotient_weights[..init_section_end],
        MasterAuxTable::NUM_INITIAL_MAIN_CONSTRAINTS,
    );
    let mut value = initial_inner_product * initial_zerofier_inverse;

    let consistency_constraint_values = MasterAuxTable::evaluate_consistency_constraints(
        current_row_main,
        current_row_aux,
        challenges,
    );
    let consistency_inner_product = inner_product(
        &consistency_constraint_values,
        &quotient_weights[init_section_end..cons_section_end],
        MasterAuxTable::NUM_CONSISTENCY_MAIN_CONSTRAINTS,
    );
    value += consistency_inner_product * consistency_zerofier_inverse;

    let transition_constraint_values = MasterAuxTable::evaluate_transition_constraints(
        current_row_main,
        current_row_aux,
        next_row_main,
        next_row_aux,
        challenges,
    );
    let transition_inner_product = inner_product(
        &transition_constraint_values,
        &quotient_weights[cons_section_end..tran_section_end],
        MasterAuxTable::NUM_TRANSITION_MAIN_CONSTRAINTS,
    );
    value += transition_inner_product * transition_zerofier_inverse;

    let terminal_constraint_values = MasterAuxTable::evaluate_terminal_constraints(
        current_row_main,
        current_row_aux,
        challenges,
    );
    let terminal_inner_product = inner_product(
        &terminal_constraint_values,
        &quotient_weights[tran_section_end..],
        MasterAuxTable::NUM_TERMINAL_MAIN_CONSTRAINTS,
    );
    value += terminal_inner_product * terminal_zerofier_inverse;

    value
}

/// The values of the [quotient codeword](all_quotients_combined) in the given
/// points, which can be arbitrary as long as none of them is in the trace
/// domain.
///
/// Row `i` of the “current” tables holds the values of the main and
/// auxiliary columns in point `i`, and row `i` of the “next” tables their
/// values in the successor of point `i`, that is, in point `i` times the trace
/// domain's generator. For contiguous rows, the tables should be row-major.
pub fn all_quotients_combined_in_points(
    points: &[BFieldElement],
    [current_rows_main, next_rows_main]: [ArrayView2<BFieldElement>; 2],
    [current_rows_aux, next_rows_aux]: [ArrayView2<XFieldElement>; 2],
    trace_domain: ArithmeticDomain,
    challenges: &Challenges,
    quotient_weights: &[XFieldElement],
) -> Vec<XFieldElement> {
    assert_eq!(MasterAuxTable::NUM_CONSTRAINTS, quotient_weights.len());
    for num_rows in [
        current_rows_main.nrows(),
        next_rows_main.nrows(),
        current_rows_aux.nrows(),
        next_rows_aux.nrows(),
    ] {
        assert_eq!(points.len(), num_rows);
    }

    // The zerofiers are, in this order: `x - 1` for the first row, `x^n - 1`
    // for all rows, and `x - ω^(-1)` for the last row. The zerofier for all
    // rows but the last is the quotient of the latter two.
    let trace_domain_len = u64::try_from(trace_domain.len()).expect(USIZE_TO_U64_ERR);
    let last_trace_domain_value = trace_domain.generator().inverse();
    let zerofiers = points
        .iter()
        .flat_map(|&x| {
            let first_row = x - BFieldElement::ONE;
            let all_rows = x.mod_pow(trace_domain_len) - BFieldElement::ONE;
            let last_row = x - last_trace_domain_value;
            [first_row, all_rows, last_row]
        })
        .collect();
    let zerofier_inverses = BFieldElement::batch_inversion(zerofiers);

    // few points: don't spread them too thin
    points
        .par_iter()
        .enumerate()
        .with_min_len(4)
        .map(|(i, &x)| {
            let [first_row_inverse, all_rows_inverse, last_row_inverse] = zerofier_inverses
                [3 * i..3 * i + 3]
                .try_into()
                .expect("three zerofiers per point");
            let transition_zerofier_inverse = (x - last_trace_domain_value) * all_rows_inverse;
            combined_quotient_value(
                [current_rows_main.row(i), next_rows_main.row(i)],
                [current_rows_aux.row(i), next_rows_aux.row(i)],
                challenges,
                quotient_weights,
                [
                    first_row_inverse,
                    all_rows_inverse,
                    transition_zerofier_inverse,
                    last_row_inverse,
                ],
            )
        })
        .collect()
}

/// The values of the randomized interpolant `interpolant + zerofier ·
/// randomizer` on the given domain, which is (much) shorter than the
/// interpolant has coefficients.
///
/// Since `x^len` is the same for all `len`-many points `x` of the domain, the
/// polynomial is first reduced modulo `x^len - offset^len`, which takes one
/// multiplication per coefficient. The remainder is then evaluated as usual.
///
/// The trace zerofier must be constant on the domain, and `zerofier` must be
/// that constant; compare `evaluate_randomized_interpolant_into`.
pub fn evaluate_randomized_interpolant_on_short_domain<FF>(
    interpolant: &[FF],
    randomizer: &Polynomial<FF>,
    zerofier: BFieldElement,
    domain: ArithmeticDomain,
) -> Vec<FF>
where
    FF: FiniteField
        + MulAssign<BFieldElement>
        + Mul<BFieldElement, Output = FF>
        + From<BFieldElement>
        + 'static,
{
    let len = domain.len();
    let offset_to_the_len = domain
        .offset()
        .mod_pow(u64::try_from(len).expect(USIZE_TO_U64_ERR));

    // Horner's rule, for all `len`-many coefficients of the remainder at once
    let reduce = |coefficients: &[FF], remainder: &mut [FF]| {
        for chunk in coefficients.chunks(len).rev() {
            for cell in remainder.iter_mut() {
                *cell *= offset_to_the_len;
            }
            for (cell, &coefficient) in remainder.iter_mut().zip(chunk) {
                *cell += coefficient;
            }
        }
    };

    let mut remainder = vec![FF::ZERO; len];
    reduce(randomizer.coefficients(), &mut remainder);
    for cell in &mut remainder {
        *cell *= zerofier;
    }
    let mut interpolant_remainder = vec![FF::ZERO; len];
    reduce(interpolant, &mut interpolant_remainder);
    for (cell, interpolant_cell) in remainder.iter_mut().zip(interpolant_remainder) {
        *cell += interpolant_cell;
    }

    domain.evaluate(&Polynomial::new(remainder))
}

/// Evaluate the randomized interpolant `interpolant + zerofier · randomizer` on
/// the given domain, writing the values into `codeword`.
///
/// The trace zerofier must be constant on the domain, and `zerofier` must be
/// that constant. This holds for cosets of subgroups of the trace domain; see
/// also [`ArithmeticDomain::randomized_interpolant`].
///
/// The randomizer, whose degree is small, is added to the interpolant's
/// coefficients before the (single) NTT, which avoids evaluating it
/// separately. Scaling the coefficients, which is what moves the evaluation
/// to the domain's coset, is part of that transform.
///
/// Every element of `codeword` is written to; whatever it contained before is
/// irrelevant. The initialized codeword is returned.
///
/// # Panics
///
/// Panics if the lengths of the domain, the interpolant, and the codeword
/// are not all the same, or if the randomizer has more coefficients than
/// that.
pub(crate) fn evaluate_randomized_interpolant_into<'c, FF>(
    interpolant: &[FF],
    randomizer: &Polynomial<FF>,
    zerofier: BFieldElement,
    domain: ArithmeticDomain,
    codeword: &'c mut [MaybeUninit<FF>],
) -> &'c mut [FF]
where
    FF: FiniteField + MulAssign<BFieldElement> + Mul<BFieldElement, Output = FF>,
{
    let randomizer = randomizer.coefficients();
    assert_eq!(domain.len(), codeword.len());
    assert_eq!(interpolant.len(), codeword.len());
    assert!(randomizer.len() <= codeword.len());

    let scaled_randomizer = randomizer.iter().map(|&r| r * zerofier).collect_vec();
    coset_ntt_into(interpolant, &scaled_randomizer, domain.offset(), codeword);

    // SAFETY: `coset_ntt_into` initializes every element.
    unsafe { &mut *(std::ptr::from_mut(codeword) as *mut [FF]) }
}

/// The inner product `Σ values[i] · weights[i]`, where the first
/// `num_base_values` values are known to be [lifted](BFieldElement::lift) base
/// field elements.
///
/// Every product of two base field elements is accumulated without modular
/// reduction; only the final sums are reduced. Additionally, for the lifted
/// base field elements, the known-zero coefficients are skipped.
fn inner_product(
    values: &[XFieldElement],
    weights: &[XFieldElement],
    num_base_values: usize,
) -> XFieldElement {
    assert_eq!(values.len(), weights.len());
    let (base_values, ext_values) = values.split_at(num_base_values);
    let (base_weights, ext_weights) = weights.split_at(num_base_values);

    let mut sums = UnreducedProduct::ZERO;
    for (value, &weight) in base_values.iter().zip(base_weights) {
        debug_assert!(value.unlift().is_some());
        sums.add_base_product(value.coefficients[0], weight);
    }
    sums.add_products(ext_values, ext_weights);

    sums.reduce()
}

/// A sum of products of field elements with [`XFieldElement`]s, where neither
/// the products of the coefficients nor the product polynomials are reduced
/// individually: these are the coefficients of the sum of the products before
/// reduction modulo the extension field's defining polynomial x^3 - x + 1.
#[derive(Debug, Copy, Clone)]
struct UnreducedProduct([UnreducedSum; 2 * EXTENSION_DEGREE - 1]);

impl UnreducedProduct {
    const ZERO: Self = Self([UnreducedSum::ZERO; 2 * EXTENSION_DEGREE - 1]);

    #[inline(always)]
    fn add_base_product(&mut self, value: BFieldElement, weight: XFieldElement) {
        for (sum, &w) in self.0.iter_mut().zip(&weight.coefficients) {
            sum.add_product(value, w);
        }
    }

    #[inline(always)]
    fn add_extension_product(&mut self, value: XFieldElement, weight: XFieldElement) {
        for (i, &v) in value.coefficients.iter().enumerate() {
            for (j, &w) in weight.coefficients.iter().enumerate() {
                self.0[i + j].add_product(v, w);
            }
        }
    }

    /// Add `Σ values[i] · weights[i]`.
    ///
    /// # Panics
    ///
    /// Panics if the numbers of values and weights differ.
    #[inline]
    fn add_products<FF: BfeSlice>(&mut self, values: &[FF], weights: &[XFieldElement]) {
        assert_eq!(values.len(), weights.len());
        let limbs = FF::bfe_slice(values);
        if size_of::<FF>() == size_of::<BFieldElement>() {
            for (&value, &weight) in limbs.iter().zip(weights) {
                self.add_base_product(value, weight);
            }
        } else {
            let (values, []) = limbs.as_chunks::<EXTENSION_DEGREE>() else {
                unreachable!("field elements are base or extension field elements");
            };
            for (&value, &weight) in values.iter().zip(weights) {
                self.add_extension_product(XFieldElement::new(value), weight);
            }
        }
    }

    /// Add `values[i] · weight` to `sums[i]`.
    ///
    /// # Panics
    ///
    /// Panics if the numbers of sums and values differ.
    #[inline]
    fn add_scaled<FF: BfeSlice>(sums: &mut [Self], values: &[FF], weight: XFieldElement) {
        assert_eq!(sums.len(), values.len());
        let limbs = FF::bfe_slice(values);
        if size_of::<FF>() == size_of::<BFieldElement>() {
            for (sum, &value) in sums.iter_mut().zip(limbs) {
                sum.add_base_product(value, weight);
            }
        } else {
            let (values, []) = limbs.as_chunks::<EXTENSION_DEGREE>() else {
                unreachable!("field elements are base or extension field elements");
            };
            for (sum, &value) in sums.iter_mut().zip(values) {
                sum.add_extension_product(XFieldElement::new(value), weight);
            }
        }
    }

    /// The reduced sum. The number of summands must be smaller than 2^29.
    #[inline(always)]
    fn reduce(self) -> XFieldElement {
        // x^3 = x - 1 and x^4 = x^2 - x
        let [s0, s1, s2, s3, s4] = self.0.map(UnreducedSum::reduce);
        XFieldElement::new([s0 - s3, s1 + s3 - s4, s2 + s4])
    }
}

/// A sum of products of [`BFieldElement`]s, where the products are not reduced
/// individually. Since the elements are in Montgomery representation, a single
/// Montgomery reduction of the sum gives the reduced sum of the products.
///
/// The sum is `carries · 2^128 + low`.
#[derive(Debug, Copy, Clone)]
struct UnreducedSum {
    low: u128,
    carries: u64,
}

impl UnreducedSum {
    const ZERO: Self = Self { low: 0, carries: 0 };

    /// The Montgomery reduction requires its input to be smaller than this.
    const P_TIMES_2_POW_64: u128 = (BFieldElement::P as u128) << 64;

    /// The Montgomery reduction of 2^128, i.e., 2^64 mod p.
    const REDUCED_CARRY: u64 = u32::MAX as u64;

    #[inline(always)]
    fn add_product(&mut self, a: BFieldElement, b: BFieldElement) {
        let product = u128::from(a.raw_u64()) * u128::from(b.raw_u64());
        let (low, carry) = self.low.overflowing_add(product);
        self.low = low;
        self.carries += u64::from(carry);
    }

    /// The reduced sum. The number of summands must be smaller than 2^31.
    #[inline(always)]
    fn reduce(self) -> BFieldElement {
        let low = if self.low >= Self::P_TIMES_2_POW_64 {
            self.low - Self::P_TIMES_2_POW_64
        } else {
            self.low
        };
        let low = BFieldElement::from_raw_u64(BFieldElement::montyred(low));

        // fewer than 2^31 carries: the product is smaller than p
        debug_assert!(self.carries < 1 << 31);
        let carries = BFieldElement::from_raw_u64(self.carries * Self::REDUCED_CARRY);

        low + carries
    }
}

/// Copy `num_rows` consecutive rows of the given table, starting at row
/// `first_row` and wrapping around at the end of the table, into a new,
/// row-major array.
fn gather_rows<FF: FiniteField>(
    table: ArrayView2<FF>,
    first_row: usize,
    num_rows: usize,
) -> Array2<FF> {
    let table_len = table.nrows();
    let first_row = first_row % table_len;
    let mut rows = Array2::zeros([num_rows, table.ncols()]);
    if first_row + num_rows <= table_len {
        // gathering column by column reads the (column-major) table
        // contiguously
        let source = table.slice(s![first_row..first_row + num_rows, ..]);
        for (column_idx, column) in source.axis_iter(COL_AXIS).enumerate() {
            for (row_idx, &element) in column.iter().enumerate() {
                rows[[row_idx, column_idx]] = element;
            }
        }
    } else {
        for row_idx in 0..num_rows {
            let source_row = table.row((first_row + row_idx) % table_len);
            rows.row_mut(row_idx).assign(&source_row);
        }
    }
    rows
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use fs_err as fs;
    use std::fmt::Debug;
    use std::ops::Add;
    use std::path::Path;

    use air::AIR;
    use air::cross_table_argument::GrandCrossTableArg;
    use air::table::cascade::CascadeTable;
    use air::table::hash::HashTable;
    use air::table::jump_stack::JumpStackTable;
    use air::table_column::CascadeAuxColumn;
    use air::table_column::CascadeMainColumn;
    use air::table_column::HashAuxColumn;
    use air::table_column::HashMainColumn;
    use air::table_column::JumpStackAuxColumn;
    use air::table_column::JumpStackMainColumn;
    use air::table_column::LookupAuxColumn;
    use air::table_column::LookupMainColumn;
    use air::table_column::MasterAuxColumn;
    use air::table_column::MasterMainColumn;
    use air::table_column::OpStackAuxColumn;
    use air::table_column::OpStackMainColumn;
    use air::table_column::ProcessorAuxColumn;
    use air::table_column::ProcessorMainColumn;
    use air::table_column::ProgramAuxColumn;
    use air::table_column::ProgramMainColumn;
    use air::table_column::RamAuxColumn;
    use air::table_column::RamMainColumn;
    use air::table_column::U32AuxColumn;
    use air::table_column::U32MainColumn;
    use constraint_circuit::ConstraintCircuitBuilder;
    use constraint_circuit::ConstraintCircuitMonad;
    use constraint_circuit::DegreeLoweringInfo;
    use constraint_circuit::DualRowIndicator;
    use constraint_circuit::SingleRowIndicator;
    use isa::instruction::Instruction;
    use isa::instruction::InstructionBit;
    use ndarray::Array2;
    use num_traits::ConstZero;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;
    use strum::EnumCount;
    use strum::EnumIter;
    use strum::IntoEnumIterator;
    use strum::VariantNames;
    use twenty_first::math::b_field_element::BFieldElement;
    use twenty_first::math::traits::FiniteField;
    use twenty_first::prelude::x_field_element::EXTENSION_DEGREE;

    use crate::arithmetic_domain::ArithmeticDomain;
    use crate::constraints::dynamic_air_constraint_evaluation_tasm;
    use crate::constraints::static_air_constraint_evaluation_tasm;
    use crate::memory_layout::DynamicTasmConstraintEvaluationMemoryLayout;
    use crate::memory_layout::StaticTasmConstraintEvaluationMemoryLayout;
    use crate::shared_tests::TestableProgram;
    use crate::table::degree_lowering::DegreeLoweringAuxColumn;
    use crate::table::degree_lowering::DegreeLoweringMainColumn;
    use crate::tests::proptest;
    use crate::tests::test;
    use crate::triton_program;

    use super::*;

    /// Low-degree extend all columns of the trace table and cache the result,
    /// reserving the required memory on the spot.
    ///
    /// See also [`MasterTable::maybe_low_degree_extend_all_columns_into`].
    pub(crate) fn low_degree_extend_all_columns<T>(table: &mut T)
    where
        T: MasterTable,
        StandardUniform: Distribution<T::Field>,
        XFieldElement: Add<T::Field, Output = XFieldElement>,
    {
        let num_elements = table.evaluation_domain().len() * T::NUM_COLUMNS;
        let memory = LdeMemory::reserve(num_elements, Some(CacheDecision::Cache));
        table.maybe_low_degree_extend_all_columns_into(memory);
    }

    /// The prover's quotient domain is derived from this bound.
    #[macro_rules_attr::apply(test)]
    fn constrained_trace_polynomials_respect_the_degree_bound() {
        fn assert_bound<T>(table: &T)
        where
            T: MasterTable,
            StandardUniform: Distribution<T::Field>,
            XFieldElement: Add<T::Field, Output = XFieldElement>,
        {
            let bound = crate::stark::Stark::max_constrained_trace_polynomial_degree(
                table.domains().trace.len(),
                table.num_trace_randomizers(),
            );
            assert_eq!(bound, table.max_constrained_trace_polynomial_degree());

            let bound = isize::try_from(bound).unwrap();
            let max_degree = (0..T::NUM_CONSTRAINED_COLUMNS)
                .map(|idx| table.randomized_column_interpolant(idx).degree())
                .max()
                .unwrap();
            assert_eq!(bound, max_degree);
        }

        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        assert_bound(&artifacts.master_main_table);
        assert_bound(&artifacts.master_aux_table);

        // the batch randomizer is the reason for the distinction
        let aux_table = artifacts.master_aux_table;
        let batch_randomizer = MasterAuxTable::NUM_CONSTRAINED_COLUMNS;
        assert!(
            aux_table.num_trace_randomizers_for_column(batch_randomizer)
                > aux_table.num_trace_randomizers()
        );
    }

    #[macro_rules_attr::apply(test)]
    fn main_table_width_is_correct() {
        let master_main_table = TestableProgram::new(triton_program!(halt))
            .generate_proof_artifacts()
            .master_main_table;

        assert_eq!(
            <ProgramTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::Program).ncols()
        );
        assert_eq!(
            <ProcessorTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::Processor).ncols()
        );
        assert_eq!(
            <OpStackTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::OpStack).ncols()
        );
        assert_eq!(
            <RamTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::Ram).ncols()
        );
        assert_eq!(
            <JumpStackTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::JumpStack).ncols()
        );
        assert_eq!(
            <HashTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::Hash).ncols()
        );
        assert_eq!(
            <CascadeTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::Cascade).ncols()
        );
        assert_eq!(
            <LookupTable as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::Lookup).ncols()
        );
        assert_eq!(
            <U32Table as AIR>::MainColumn::COUNT,
            master_main_table.table(TableId::U32).ncols()
        );
    }

    #[macro_rules_attr::apply(test)]
    fn aux_table_width_is_correct() {
        let master_aux_table = TestableProgram::new(triton_program!(halt))
            .generate_proof_artifacts()
            .master_aux_table;

        assert_eq!(
            <ProgramTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::Program).ncols()
        );
        assert_eq!(
            <ProcessorTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::Processor).ncols()
        );
        assert_eq!(
            <OpStackTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::OpStack).ncols()
        );
        assert_eq!(
            <RamTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::Ram).ncols()
        );
        assert_eq!(
            <JumpStackTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::JumpStack).ncols()
        );
        assert_eq!(
            <HashTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::Hash).ncols()
        );
        assert_eq!(
            <CascadeTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::Cascade).ncols()
        );
        assert_eq!(
            <LookupTable as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::Lookup).ncols()
        );
        assert_eq!(
            <U32Table as AIR>::AuxColumn::COUNT,
            master_aux_table.table(TableId::U32).ncols()
        );
    }

    #[macro_rules_attr::apply(test)]
    fn trace_tables_are_in_column_major_order() {
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();

        let main = artifacts.master_main_table.trace_table();
        assert!(main.column(0).as_slice().is_some());

        let aux = artifacts.master_aux_table.trace_table();
        assert!(aux.column(0).as_slice().is_some());
    }

    fn assert_row_hashes_are_independent_of_caching<FF>(mut table: impl MasterTable<Field = FF>)
    where
        StandardUniform: Distribution<FF>,
        XFieldElement: Add<FF, Output = XFieldElement>,
    {
        assert!(table.fri_domain_table().is_none());
        let jit_digests = table.hash_all_fri_domain_rows();

        assert!(table.fri_domain_table().is_none());
        low_degree_extend_all_columns(&mut table);

        assert!(table.fri_domain_table().is_some());
        let cache_digests = table.hash_all_fri_domain_rows();

        assert_eq!(jit_digests, cache_digests);
    }

    #[macro_rules_attr::apply(test)]
    fn fri_domain_table_row_hashing_is_independent_of_fri_table_caching() {
        // ensure caching _can_ happen by overwriting environment variables
        crate::config::overwrite_lde_trace_caching_to(CacheDecision::Cache);
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        assert_row_hashes_are_independent_of_caching(artifacts.master_main_table);
        assert_row_hashes_are_independent_of_caching(artifacts.master_aux_table);
    }

    // wasm cannot spawn threads, so building a dedicated thread pool fails there
    #[cfg(not(target_arch = "wasm32"))]
    #[macro_rules_attr::apply(test)]
    fn fri_domain_table_row_hashing_is_independent_of_caching_with_more_threads_than_columns() {
        crate::config::overwrite_lde_trace_caching_to(CacheDecision::Cache);
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();

        let num_threads = MasterMainTable::NUM_COLUMNS.max(MasterAuxTable::NUM_COLUMNS) + 1;
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        thread_pool.install(|| {
            assert_row_hashes_are_independent_of_caching(artifacts.master_main_table);
            assert_row_hashes_are_independent_of_caching(artifacts.master_aux_table);
        });
    }

    #[cfg(target_os = "linux")]
    #[macro_rules_attr::apply(test)]
    fn reserved_lde_memory_is_intact_after_background_threads_have_claimed_it() {
        type Memory = LdeMemory<BFieldElement>;

        let num_threads = Memory::POOL_THREADS_PER_BACKGROUND_THREAD;
        let num_elements = 2 * Memory::BYTES_PER_CLAIM / size_of::<BFieldElement>();
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        let mut memory = thread_pool
            .install(|| Memory::reserve(num_elements, Some(CacheDecision::Cache)))
            .unwrap();
        assert!(!memory.threads.is_empty());

        // let the background threads claim all of the memory
        for thread in memory.threads.drain(..) {
            thread.join().unwrap();
        }

        let memory = memory.into_inner();
        assert!(memory.is_empty());
        assert!(memory.capacity() >= num_elements);
    }

    #[cfg(target_os = "linux")]
    #[macro_rules_attr::apply(test)]
    fn reserved_lde_memory_can_be_dropped_while_background_threads_are_claiming_it() {
        type Memory = LdeMemory<BFieldElement>;

        let num_threads = Memory::POOL_THREADS_PER_BACKGROUND_THREAD;
        let num_elements = 1 << 25;
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap();
        let memory = thread_pool.install(|| Memory::reserve(num_elements, None));
        drop(memory);

        let no_memory = Memory::reserve(num_elements, Some(CacheDecision::NoCache));
        assert!(no_memory.is_none());
    }

    #[macro_rules_attr::apply(test)]
    fn rows_of_wrong_length_cannot_be_converted_to_main_or_aux_rows() {
        let too_short_row = Array1::<BFieldElement>::zeros(MasterMainTable::NUM_COLUMNS - 1);
        let Err(ProvingError::TableRowConversionError {
            expected_len,
            actual_len,
        }) = MasterMainTable::try_to_main_row(too_short_row)
        else {
            panic!("conversion must fail");
        };
        assert_eq!(MasterMainTable::NUM_COLUMNS, expected_len);
        assert_eq!(MasterMainTable::NUM_COLUMNS - 1, actual_len);

        let too_long_row = Array1::<XFieldElement>::zeros(MasterAuxTable::NUM_COLUMNS + 1);
        let Err(ProvingError::TableRowConversionError {
            expected_len,
            actual_len,
        }) = MasterAuxTable::try_to_aux_row(too_long_row)
        else {
            panic!("conversion must fail");
        };
        assert_eq!(MasterAuxTable::NUM_COLUMNS, expected_len);
        assert_eq!(MasterAuxTable::NUM_COLUMNS + 1, actual_len);
    }

    #[macro_rules_attr::apply(test)]
    fn mutable_and_immutable_views_of_main_tables_have_same_dimensions() {
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        let mut master_main_table = artifacts.master_main_table;
        for table_id in TableId::iter() {
            let dimensions = master_main_table.table(table_id).dim();
            assert_eq!(dimensions, master_main_table.table_mut(table_id).dim());
        }
    }

    #[macro_rules_attr::apply(test)]
    fn restoring_trace_twice_is_the_same_as_restoring_it_once() {
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        let mut master_main_table = artifacts.master_main_table;

        master_main_table.restore_trace();
        assert!(!master_main_table.trace_is_interpolated());
        let trace = master_main_table.trace_table().to_owned();

        master_main_table.restore_trace();
        assert!(!master_main_table.trace_is_interpolated());
        assert_eq!(trace, master_main_table.trace_table());
    }

    #[macro_rules_attr::apply(test)]
    fn clone_of_working_table_has_same_dimensions_and_holds_same_coset() {
        let mut working_table = WorkingTable::<XFieldElement>::new(8, 3);
        working_table.coset_offset = Some(BFieldElement::new(42));

        let clone = working_table.clone();
        assert_eq!(working_table.table.dim(), clone.table.dim());
        assert_eq!(working_table.coset_offset, clone.coset_offset);
    }

    fn naive_inner_product(values: &[XFieldElement], weights: &[XFieldElement]) -> XFieldElement {
        values.iter().zip_eq(weights).map(|(&v, &w)| v * w).sum()
    }

    #[macro_rules_attr::apply(proptest)]
    fn lazily_reduced_inner_product_equals_naive_inner_product(
        #[strategy(arb())] base_values: Vec<BFieldElement>,
        #[strategy(arb())] ext_values: Vec<XFieldElement>,
        #[strategy(prop::collection::vec(arb(), #base_values.len() + #ext_values.len()))]
        weights: Vec<XFieldElement>,
    ) {
        let num_base_values = base_values.len();
        let values = base_values
            .into_iter()
            .map(|bfe| bfe.lift())
            .chain(ext_values)
            .collect_vec();

        let expected = naive_inner_product(&values, &weights);
        let actual = super::inner_product(&values, &weights, num_base_values);
        prop_assert_eq!(expected, actual);
    }

    #[macro_rules_attr::apply(test)]
    fn lazily_reduced_inner_product_of_largest_elements_equals_naive_inner_product() {
        // Products of the largest elements make the unreduced sums wrap around
        // frequently.
        let max = BFieldElement::new(BFieldElement::MAX);
        let max_xfe = XFieldElement::new([max; EXTENSION_DEGREE]);
        let min_raw = BFieldElement::from_raw_u64(0);
        let max_raw = BFieldElement::from_raw_u64(BFieldElement::P - 1);
        let max_raw_xfe = XFieldElement::new([max_raw; EXTENSION_DEGREE]);
        let mixed_xfe = XFieldElement::new([max_raw, min_raw, max]);

        for element in [max_xfe, max_raw_xfe, mixed_xfe] {
            for num_base_values in [0, 1, 500, 1000] {
                let values = (0..num_base_values)
                    .map(|_| element.coefficients[0].lift())
                    .chain(std::iter::repeat_n(element, 1000))
                    .collect_vec();
                let weights = vec![element; values.len()];

                let expected = naive_inner_product(&values, &weights);
                let actual = super::inner_product(&values, &weights, num_base_values);
                assert_eq!(expected, actual);
            }
        }
    }

    #[macro_rules_attr::apply(proptest)]
    fn revealing_rows_is_independent_of_table_caching(
        #[filter(!#row_indices.is_empty())] row_indices: Vec<usize>,
    ) {
        fn revealed_rows_are_identical<FF>(
            mut table: impl MasterTable<Field = FF>,
            indices: &[usize],
        ) where
            FF: Debug + PartialEq,
            StandardUniform: Distribution<FF>,
            XFieldElement: Add<FF, Output = XFieldElement>,
        {
            assert!(table.fri_domain_table().is_none());
            let jit_rows = table.reveal_rows(indices);

            assert!(table.fri_domain_table().is_none());
            low_degree_extend_all_columns(&mut table);

            assert!(table.fri_domain_table().is_some());
            let cache_rows = table.reveal_rows(indices);

            assert_eq!(jit_rows, cache_rows);
        }

        // ensure caching _can_ happen by overwriting environment variables
        crate::config::overwrite_lde_trace_caching_to(CacheDecision::Cache);
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        let main_table = artifacts.master_main_table;
        let aux_table = artifacts.master_aux_table;

        let len = main_table.trace_table.nrows();
        let row_indices = row_indices.into_iter().map(|idx| idx % len).collect_vec();
        revealed_rows_are_identical(main_table, &row_indices);
        revealed_rows_are_identical(aux_table, &row_indices);
    }

    #[macro_rules_attr::apply(proptest(cases = 10))]
    fn interpolating_the_trace_changes_no_result(
        #[strategy(prop::collection::vec(0_usize..1 << 10, 1..20))] row_indices: Vec<usize>,
        #[strategy(arb())] indeterminates: [XFieldElement; 2],
        #[strategy(arb())] weight_seed: u64,
    ) {
        fn assert_same_results<FF>(
            mut table: impl MasterTable<Field = FF> + Clone,
            row_indices: &[usize],
            indeterminates: &[XFieldElement],
            weight_seed: u64,
        ) where
            FF: Debug + PartialEq + Clone,
            StandardUniform: Distribution<FF>,
            XFieldElement: Add<FF, Output = XFieldElement>,
        {
            let num_columns = table.trace_table().ncols();
            let weights = || -> Array1<XFieldElement> {
                let mut rng = StdRng::seed_from_u64(weight_seed);
                (0..num_columns)
                    .map(|_| rng.random::<XFieldElement>())
                    .collect()
            };
            let trace = table.trace_table().to_owned();

            assert!(!table.trace_is_interpolated());
            let digests = table.hash_all_fri_domain_rows();
            let out_of_domain_rows = table.out_of_domain_rows(indeterminates);
            let weighted_sum = table.weighted_sum_of_columns(weights()).into_owned();
            let revealed_rows = table.reveal_rows(row_indices);
            assert!(!table.trace_is_interpolated());
            assert_eq!(trace, table.trace_table());

            table.interpolate_trace();
            let interpolants = table.trace_table().to_owned();
            assert!(table.trace_is_interpolated());
            assert_eq!(digests, table.hash_all_fri_domain_rows());
            assert_eq!(out_of_domain_rows, table.out_of_domain_rows(indeterminates));
            assert_eq!(weighted_sum, table.weighted_sum_of_columns(weights()));
            assert_eq!(revealed_rows, table.reveal_rows(row_indices));
            assert!(table.trace_is_interpolated());
            assert_eq!(interpolants, table.trace_table());

            table.restore_trace();
            assert!(!table.trace_is_interpolated());
            assert_eq!(trace, table.trace_table());
        }

        crate::config::overwrite_lde_trace_caching_to(CacheDecision::NoCache);
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        let main_table = artifacts.master_main_table;
        let aux_table = artifacts.master_aux_table;
        assert_same_results(main_table, &row_indices, &indeterminates, weight_seed);
        assert_same_results(aux_table, &row_indices, &indeterminates, weight_seed);
    }

    #[macro_rules_attr::apply(test)]
    fn zerofiers_are_correct() {
        let big_order = 16;
        let big_offset = BFieldElement::generator();
        let big_domain = ArithmeticDomain::of_length(big_order as usize)
            .unwrap()
            .with_offset(big_offset);

        let small_order = 8;
        let small_domain = ArithmeticDomain::of_length(small_order).unwrap();

        let initial_zerofier_inv = initial_quotient_zerofier_inverse(big_domain);
        let initial_zerofier = BFieldElement::batch_inversion(initial_zerofier_inv.to_vec());
        let initial_zerofier_poly = big_domain.interpolate(&initial_zerofier);
        assert_eq!(big_order as usize, initial_zerofier_inv.len());
        assert_eq!(1, initial_zerofier_poly.degree());
        let initial_zerofier_eval =
            initial_zerofier_poly.evaluate_in_same_field(small_domain.value(0));
        assert_eq!(bfe!(0), initial_zerofier_eval);

        let consistency_zerofier_inv =
            consistency_quotient_zerofier_inverse(small_domain, big_domain);
        let consistency_zerofier =
            BFieldElement::batch_inversion(consistency_zerofier_inv.to_vec());
        let consistency_zerofier_poly = big_domain.interpolate(&consistency_zerofier);
        assert_eq!(big_order as usize, consistency_zerofier_inv.len());
        assert_eq!(small_order as isize, consistency_zerofier_poly.degree());
        for val in small_domain.values() {
            let consistency_zerofier_eval = consistency_zerofier_poly.evaluate_in_same_field(val);
            assert_eq!(bfe!(0), consistency_zerofier_eval);
        }

        let transition_zerofier_inv =
            transition_quotient_zerofier_inverse(small_domain, big_domain);
        let transition_zerofier = BFieldElement::batch_inversion(transition_zerofier_inv.to_vec());
        let transition_zerofier_poly = big_domain.interpolate(&transition_zerofier);
        assert_eq!(big_order as usize, transition_zerofier_inv.len());
        assert_eq!(small_order as isize - 1, transition_zerofier_poly.degree());
        for &val in small_domain.values().iter().take(small_order - 1) {
            let transition_zerofier_eval = transition_zerofier_poly.evaluate_in_same_field(val);
            assert_eq!(bfe!(0), transition_zerofier_eval);
        }

        let terminal_zerofier_inv = terminal_quotient_zerofier_inverse(small_domain, big_domain);
        let terminal_zerofier = BFieldElement::batch_inversion(terminal_zerofier_inv.to_vec());
        let terminal_zerofier_poly = big_domain.interpolate(&terminal_zerofier);
        assert_eq!(big_order as usize, terminal_zerofier_inv.len());
        assert_eq!(1, terminal_zerofier_poly.degree());
        let terminal_zerofier_eval = terminal_zerofier_poly
            .evaluate_in_same_field(small_domain.value(small_order as u32 - 1));
        assert_eq!(bfe!(0), terminal_zerofier_eval);
    }

    struct SpecSnippet {
        pub start_marker: &'static str,
        pub stop_marker: &'static str,
        pub snippet: String,
    }

    // Don't `#[macro_rules_attr::apply(test)]`:
    // `wasm32-unknown-unknown` doesn't support opening files.
    #[test]
    fn update_arithmetization_overview() {
        let spec_snippets = [
            generate_table_overview(),
            generate_constraints_overview(),
            generate_tasm_air_evaluation_cost_overview(),
            generate_opcode_pressure_overview(),
        ];

        // current directory is triton-vm/triton-vm/
        let spec_path = Path::new("../specification/src/arithmetization-overview.md");
        let current_spec = fs::read_to_string(spec_path).unwrap().replace("\r\n", "\n");
        let mut new_spec = current_spec.clone();
        for snippet in spec_snippets {
            let start = new_spec.find(snippet.start_marker).unwrap();
            let stop = new_spec.find(snippet.stop_marker).unwrap();
            new_spec = format!(
                "{}{}\n{}{}",
                &new_spec[..start],
                snippet.start_marker,
                snippet.snippet,
                &new_spec[stop..]
            );
        }

        if current_spec != new_spec {
            println!("Updated arithmetization overview to be:\n\n{new_spec}");
            fs::write(spec_path, new_spec).unwrap();
            panic!("The arithmetization overview was updated. Please commit the changes.");
        }
    }

    fn generate_table_overview() -> SpecSnippet {
        fn table_widths<A: AIR>() -> (usize, usize) {
            (A::MainColumn::COUNT, A::AuxColumn::COUNT)
        }

        const NUM_DEGREE_LOWERING_TARGETS: usize = 3;
        const DEGREE_LOWERING_TARGETS: [Option<isize>; NUM_DEGREE_LOWERING_TARGETS] =
            [None, Some(8), Some(4)];
        assert!(DEGREE_LOWERING_TARGETS.contains(&Some(air::TARGET_DEGREE)));

        let mut all_table_info = [
            (
                "[ProgramTable](program-table.md)",
                table_widths::<ProgramTable>(),
            ),
            (
                "[ProcessorTable](processor-table.md)",
                table_widths::<ProcessorTable>(),
            ),
            (
                "[OpStackTable](operational-stack-table.md)",
                table_widths::<OpStackTable>(),
            ),
            (
                "[RamTable](random-access-memory-table.md)",
                table_widths::<RamTable>(),
            ),
            (
                "[JumpStackTable](jump-stack-table.md)",
                table_widths::<JumpStackTable>(),
            ),
            ("[HashTable](hash-table.md)", table_widths::<HashTable>()),
            (
                "[CascadeTable](cascade-table.md)",
                table_widths::<CascadeTable>(),
            ),
            (
                "[LookupTable](lookup-table.md)",
                table_widths::<LookupTable>(),
            ),
            ("[U32Table](u32-table.md)", table_widths::<U32Table>()),
        ]
        .map(|(description, (main_width, aux_width))| {
            (
                description.to_string(),
                [main_width; NUM_DEGREE_LOWERING_TARGETS],
                [aux_width; NUM_DEGREE_LOWERING_TARGETS],
            )
        })
        .to_vec();

        let mut deg_low_main = vec![];
        let mut deg_low_aux = vec![];
        for maybe_target_degree in DEGREE_LOWERING_TARGETS {
            let Some(target_degree) = maybe_target_degree else {
                deg_low_main.push(0);
                deg_low_aux.push(0);
                continue;
            };

            let degree_lowering_info = DegreeLoweringInfo {
                target_degree,
                num_main_cols: 0,
                num_aux_cols: 0,
            };

            // generic closures are not possible; define two variants :(
            let lower_to_target_degree_single_row = |mut constraints: Vec<_>| {
                ConstraintCircuitMonad::lower_to_degree(&mut constraints, degree_lowering_info)
            };
            let lower_to_target_degree_double_row = |mut constraints: Vec<_>| {
                ConstraintCircuitMonad::lower_to_degree(&mut constraints, degree_lowering_info)
            };

            let constraints = constraint_builder::Constraints::all();
            let (init_main, init_aux) = lower_to_target_degree_single_row(constraints.init);
            let (cons_main, cons_aux) = lower_to_target_degree_single_row(constraints.cons);
            let (tran_main, tran_aux) = lower_to_target_degree_double_row(constraints.tran);
            let (term_main, term_aux) = lower_to_target_degree_single_row(constraints.term);

            deg_low_main
                .push(init_main.len() + cons_main.len() + tran_main.len() + term_main.len());
            deg_low_aux.push(init_aux.len() + cons_aux.len() + tran_aux.len() + term_aux.len());
        }
        let target_degrees = DEGREE_LOWERING_TARGETS
            .into_iter()
            .map(|target| target.map_or_else(|| "-".to_string(), |t| t.to_string()))
            .join("/");
        all_table_info.push((
            format!("DegreeLowering ({target_degrees})"),
            deg_low_main.try_into().unwrap(),
            deg_low_aux.try_into().unwrap(),
        ));
        all_table_info.push((
            "Randomizers".to_string(),
            [0; NUM_DEGREE_LOWERING_TARGETS],
            [NUM_BATCH_RANDOMIZERS; NUM_DEGREE_LOWERING_TARGETS],
        ));
        let all_table_info = all_table_info;

        // produce table code
        let mut ft = format!("| {:<42} ", "table name");
        ft = format!("{ft}| {:>15} ", "#main cols");
        ft = format!("{ft}| {:>16} ", "#aux cols");
        ft = format!("{ft}| {:>15} |\n", "total width");

        ft = format!("{ft}|:{:-<42}-", "-");
        ft = format!("{ft}|-{:-<15}:", "-");
        ft = format!("{ft}|-{:-<16}:", "-");
        ft = format!("{ft}|-{:-<15}:|\n", "-");

        let format_slice_and_collapse_if_all_entries_equal = |slice: &[usize]| {
            if slice.iter().all(|&n| n == slice[0]) {
                format!("{}", slice[0])
            } else {
                slice.iter().join("/")
            }
        };
        let mut total_main = [0; NUM_DEGREE_LOWERING_TARGETS];
        let mut total_aux = [0; NUM_DEGREE_LOWERING_TARGETS];
        for (name, num_main, num_aux) in all_table_info {
            let num_total = num_main
                .into_iter()
                .zip(num_aux)
                .map(|(m, a)| m + EXTENSION_DEGREE * a)
                .collect_vec();
            ft = format!(
                "{ft}| {name:<42} | {:>15} | {:>16} | {:>15} |\n",
                format_slice_and_collapse_if_all_entries_equal(&num_main),
                format_slice_and_collapse_if_all_entries_equal(&num_aux),
                format_slice_and_collapse_if_all_entries_equal(&num_total),
            );
            for (t, n) in total_main.iter_mut().zip(num_main) {
                *t += n;
            }
            for (t, n) in total_aux.iter_mut().zip(num_aux) {
                *t += n;
            }
        }
        ft = format!(
            "{ft}| {:<42} | {:>15} | {:>16} | {:>15} |\n",
            "**TOTAL**",
            format!("**{}**", total_main.iter().join("/")),
            format!("**{}**", total_aux.iter().join("/")),
            format!(
                "**{}**",
                total_main
                    .into_iter()
                    .zip(total_aux)
                    .map(|(m, a)| m + EXTENSION_DEGREE * a)
                    .join("/")
            )
        );

        let how_to_update = "<!-- To update, please run `cargo test`. -->";
        SpecSnippet {
            start_marker: "<!-- auto-gen info start table_overview -->",
            stop_marker: "<!-- auto-gen info stop table_overview -->",
            snippet: format!("{how_to_update}\n{ft}"),
        }
    }

    fn generate_constraints_overview() -> SpecSnippet {
        struct ConstraintsOverviewRow {
            pub name: String,
            pub initial_constraints: Vec<ConstraintCircuitMonad<SingleRowIndicator>>,
            pub consistency_constraints: Vec<ConstraintCircuitMonad<SingleRowIndicator>>,
            pub transition_constraints: Vec<ConstraintCircuitMonad<DualRowIndicator>>,
            pub terminal_constraints: Vec<ConstraintCircuitMonad<SingleRowIndicator>>,
            pub last_main_column_index: usize,
            pub last_aux_column_index: usize,
        }

        macro_rules! constraint_overview_rows {
            ($($table:ident ends at $main_end:ident and $aux_end: ident.
            Spec: [$spec_name:literal]($spec_file:literal)),* $(,)?) => {{
                let single_row_builder = || ConstraintCircuitBuilder::new();
                let dual_row_builder = || ConstraintCircuitBuilder::new();
                let mut rows = Vec::new();
                $(
                let name = format!("[{}]({})", $spec_name, $spec_file);
                let row = ConstraintsOverviewRow {
                    name,
                    initial_constraints: $table::initial_constraints(&single_row_builder()),
                    consistency_constraints: $table::consistency_constraints(&single_row_builder()),
                    transition_constraints: $table::transition_constraints(&dual_row_builder()),
                    terminal_constraints: $table::terminal_constraints(&single_row_builder()),
                    last_main_column_index: $main_end,
                    last_aux_column_index: $aux_end,
                };
                rows.push(row);
                )*
                rows
            }};
        }

        // Declarative macro workaround (because I'm bad at them):
        // an `expr` cannot be followed up with `and`. Instead, declare this
        // `const` to have an `ident`, which _can_ be followed up with `and`.
        const ZERO: usize = 0;

        let degree_lowering_targets = [None, Some(8), Some(4)];
        assert!(degree_lowering_targets.contains(&Some(air::TARGET_DEGREE)));

        let mut ft = String::new();
        for target_degree in degree_lowering_targets {
            let mut total_initial = 0;
            let mut total_consistency = 0;
            let mut total_transition = 0;
            let mut total_terminal = 0;
            ft = match target_degree {
                None => format!("{ft}\nBefore automatic degree lowering:\n\n"),
                Some(target) => format!("{ft}\nAfter lowering degree to {target}:\n\n"),
            };
            ft = format!("{ft}| {:<46} ", "table name");
            ft = format!("{ft}| #initial ");
            ft = format!("{ft}| #consistency ");
            ft = format!("{ft}| #transition ");
            ft = format!("{ft}| #terminal ");
            if target_degree.is_none() {
                ft = format!("{ft}| max degree ");
            }
            ft = format!("{ft}|\n");

            ft = format!("{ft}|:{:-<46}-", "-");
            ft = format!("{ft}|-{:-<8}:", "-");
            ft = format!("{ft}|-{:-<12}:", "-");
            ft = format!("{ft}|-{:-<11}:", "-");
            ft = format!("{ft}|-{:-<9}:", "-");
            if target_degree.is_none() {
                ft = format!("{ft}|-{:-<10}:", "-");
            }
            ft = format!("{ft}|\n");

            let mut total_max_degree = 0;
            let mut tables = constraint_overview_rows!(
                ProgramTable ends at PROGRAM_TABLE_END and AUX_PROGRAM_TABLE_END.
                    Spec: ["ProgramTable"]("program-table.md"),
                ProcessorTable ends at PROCESSOR_TABLE_END and AUX_PROCESSOR_TABLE_END.
                    Spec: ["ProcessorTable"]("processor-table.md"),
                OpStackTable ends at OP_STACK_TABLE_END and AUX_OP_STACK_TABLE_END.
                    Spec: ["OpStackTable"]("operational-stack-table.md"),
                RamTable ends at RAM_TABLE_END and AUX_RAM_TABLE_END.
                    Spec: ["RamTable"]("random-access-memory-table.md"),
                JumpStackTable ends at JUMP_STACK_TABLE_END and AUX_JUMP_STACK_TABLE_END.
                    Spec: ["JumpStackTable"]("jump-stack-table.md"),
                HashTable ends at HASH_TABLE_END and AUX_HASH_TABLE_END.
                    Spec: ["HashTable"]("hash-table.md"),
                CascadeTable ends at CASCADE_TABLE_END and AUX_CASCADE_TABLE_END.
                    Spec: ["CascadeTable"]("cascade-table.md"),
                LookupTable ends at LOOKUP_TABLE_END and AUX_LOOKUP_TABLE_END.
                    Spec: ["LookupTable"]("lookup-table.md"),
                U32Table ends at U32_TABLE_END and AUX_U32_TABLE_END.
                    Spec: ["U32Table"]("u32-table.md"),
                GrandCrossTableArg ends at ZERO and ZERO.
                    Spec: ["Grand Cross-Table Argument"]("table-linking.md"),
            );
            let mut all_initial_constraints = vec![];
            let mut all_consistency_constraints = vec![];
            let mut all_transition_constraints = vec![];
            let mut all_terminal_constraints = vec![];
            for table in &mut tables {
                let mut initial_constraints = table.initial_constraints.clone();
                let mut consistency_constraints = table.consistency_constraints.clone();
                let mut transition_constraints = table.transition_constraints.clone();
                let mut terminal_constraints = table.terminal_constraints.clone();

                if let Some(target_degree) = target_degree {
                    let info = DegreeLoweringInfo {
                        target_degree,
                        num_main_cols: table.last_main_column_index,
                        num_aux_cols: table.last_aux_column_index,
                    };
                    let (new_main_init, new_aux_init) = ConstraintCircuitMonad::lower_to_degree(
                        &mut table.initial_constraints,
                        info,
                    );
                    let (new_main_cons, new_aux_cons) = ConstraintCircuitMonad::lower_to_degree(
                        &mut table.consistency_constraints,
                        info,
                    );
                    let (new_main_tran, new_aux_tran) = ConstraintCircuitMonad::lower_to_degree(
                        &mut table.transition_constraints,
                        info,
                    );
                    let (new_main_term, new_aux_term) = ConstraintCircuitMonad::lower_to_degree(
                        &mut table.terminal_constraints,
                        info,
                    );

                    initial_constraints.extend(new_main_init);
                    consistency_constraints.extend(new_main_cons);
                    transition_constraints.extend(new_main_tran);
                    terminal_constraints.extend(new_main_term);

                    initial_constraints.extend(new_aux_init);
                    consistency_constraints.extend(new_aux_cons);
                    transition_constraints.extend(new_aux_tran);
                    terminal_constraints.extend(new_aux_term);
                }

                let table_max_degree = [
                    ConstraintCircuitMonad::multicircuit_degree(&initial_constraints),
                    ConstraintCircuitMonad::multicircuit_degree(&consistency_constraints),
                    ConstraintCircuitMonad::multicircuit_degree(&transition_constraints),
                    ConstraintCircuitMonad::multicircuit_degree(&terminal_constraints),
                ]
                .into_iter()
                .max()
                .unwrap_or(-1);

                let num_init = initial_constraints.len();
                let num_cons = consistency_constraints.len();
                let num_tran = transition_constraints.len();
                let num_term = terminal_constraints.len();

                all_initial_constraints.extend(initial_constraints);
                all_consistency_constraints.extend(consistency_constraints);
                all_transition_constraints.extend(transition_constraints);
                all_terminal_constraints.extend(terminal_constraints);

                ft = format!(
                    "{ft}| {:<46} | {:>8} | {:12} | {:>11} | {:>9} |",
                    table.name, num_init, num_cons, num_tran, num_term,
                );
                if target_degree.is_none() {
                    ft = format!("{ft} {table_max_degree:>10} |");
                }
                ft = format!("{ft}\n");
                total_initial += num_init;
                total_consistency += num_cons;
                total_transition += num_tran;
                total_terminal += num_term;
                total_max_degree = total_max_degree.max(table_max_degree);
            }
            ft = format!(
                "{ft}| {:<46} | {:>8} | {:>12} | {:>11} | {:>9} |",
                "**TOTAL**",
                format!("**{total_initial}**"),
                format!("**{total_consistency}**"),
                format!("**{total_transition}**"),
                format!("**{total_terminal}**"),
            );
            if target_degree.is_none() {
                ft = format!("{ft} {:>10} |", format!("**{}**", total_max_degree));
            }
            ft = format!("{ft}\n");

            let num_nodes_in_all_initial_constraints =
                ConstraintCircuitMonad::num_visible_nodes(&all_initial_constraints);
            let num_nodes_in_all_consistency_constraints =
                ConstraintCircuitMonad::num_visible_nodes(&all_consistency_constraints);
            let num_nodes_in_all_transition_constraints =
                ConstraintCircuitMonad::num_visible_nodes(&all_transition_constraints);
            let num_nodes_in_all_terminal_constraints =
                ConstraintCircuitMonad::num_visible_nodes(&all_terminal_constraints);
            ft = format!(
                "{ft}| {:<46} | {:>8} | {:>12} | {:>11} | {:>9} |",
                "(# nodes)",
                format!("({num_nodes_in_all_initial_constraints})"),
                format!("({num_nodes_in_all_consistency_constraints})"),
                format!("({num_nodes_in_all_transition_constraints})"),
                format!("({num_nodes_in_all_terminal_constraints})"),
            );
            if target_degree.is_none() {
                ft = format!("{ft} {:>10} |", "");
            }
            ft = format!("{ft}\n");
        }

        let how_to_update = "<!-- To update, please run `cargo test`. -->";
        SpecSnippet {
            start_marker: "<!-- auto-gen info start constraints_overview -->",
            stop_marker: "<!-- auto-gen info stop constraints_overview -->",
            snippet: format!("{how_to_update}\n{ft}"),
        }
    }

    fn generate_tasm_air_evaluation_cost_overview() -> SpecSnippet {
        let dummy_static_layout = StaticTasmConstraintEvaluationMemoryLayout {
            free_mem_page_ptr: BFieldElement::ZERO,
            curr_main_row_ptr: BFieldElement::ZERO,
            curr_aux_row_ptr: BFieldElement::ZERO,
            next_main_row_ptr: BFieldElement::ZERO,
            next_aux_row_ptr: BFieldElement::ZERO,
            challenges_ptr: BFieldElement::ZERO,
        };
        let dummy_dynamic_layout = DynamicTasmConstraintEvaluationMemoryLayout {
            free_mem_page_ptr: BFieldElement::ZERO,
            challenges_ptr: BFieldElement::ZERO,
        };

        let static_tasm = static_air_constraint_evaluation_tasm(dummy_static_layout);
        let dynamic_tasm = dynamic_air_constraint_evaluation_tasm(dummy_dynamic_layout);

        let mut snippet = "\
        | Type         | Processor | Op Stack |   RAM |\n\
        |:-------------|----------:|---------:|------:|\n"
            .to_string();

        for (label, tasm) in [("static", static_tasm), ("dynamic", dynamic_tasm)] {
            let program = triton_program!({ &tasm });

            let processor = program.clone().into_iter().count();
            let stack = program
                .clone()
                .into_iter()
                .map(|instruction| instruction.op_stack_size_influence().abs())
                .sum::<i32>();

            let ram_table_influence = |instruction| match instruction {
                Instruction::ReadMem(st) | Instruction::WriteMem(st) => st.num_words(),
                Instruction::SpongeAbsorbMem => tip5::RATE,
                Instruction::XbDotStep => 4,
                Instruction::XxDotStep => 6,
                _ => 0,
            };
            let ram = program
                .clone()
                .into_iter()
                .map(ram_table_influence)
                .sum::<usize>();

            snippet = format!(
                "{snippet}\
            | {label:<12} | {processor:>9} | {stack:>8} | {ram:>5} |\n\
            "
            );
        }

        SpecSnippet {
            start_marker: "<!-- auto-gen info start tasm_air_evaluation_cost -->",
            stop_marker: "<!-- auto-gen info stop tasm_air_evaluation_cost -->",
            snippet,
        }
    }

    fn generate_opcode_pressure_overview() -> SpecSnippet {
        // todo: de-duplicate this from `triton_isa::instruction::tests`
        #[derive(Debug, Copy, Clone, EnumCount, EnumIter, VariantNames)]
        enum InstructionBucket {
            HasArg,
            ShrinksStack,
            IsU32,
        }

        impl InstructionBucket {
            pub fn contains(self, instruction: Instruction) -> bool {
                match self {
                    InstructionBucket::HasArg => instruction.arg().is_some(),
                    InstructionBucket::ShrinksStack => instruction.op_stack_size_influence() < 0,
                    InstructionBucket::IsU32 => instruction.is_u32_instruction(),
                }
            }

            pub fn flag(self) -> usize {
                match self {
                    InstructionBucket::HasArg => 1,
                    InstructionBucket::ShrinksStack => 1 << 1,
                    InstructionBucket::IsU32 => 1 << 2,
                }
            }
        }

        fn flag_set(instruction: Instruction) -> usize {
            InstructionBucket::iter()
                .map(|bucket| usize::from(bucket.contains(instruction)) * bucket.flag())
                .fold(0, |acc, bit_flag| acc | bit_flag)
        }
        // todo: end of duplication

        const NUM_FLAG_SETS: usize = 1 << InstructionBucket::COUNT;
        let mut num_opcodes_per_flag_set = [0; NUM_FLAG_SETS];
        for instruction in Instruction::iter() {
            num_opcodes_per_flag_set[flag_set(instruction)] += 1;
        }

        let cell_width = InstructionBucket::VARIANTS
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap();
        let mut snippet = String::new();
        for name in InstructionBucket::VARIANTS.iter().rev() {
            let cell_title = format!("| {name:>cell_width$} ");
            snippet.push_str(&cell_title);
        }
        let num_opcodes_title = format!("| {:>cell_width$} |\n", "Num Opcodes");
        snippet.push_str(&num_opcodes_title);

        let dash = "-";
        for _ in 0..=InstructionBucket::COUNT {
            let separator = format!("|-{dash:->cell_width$}:");
            snippet.push_str(&separator);
        }
        snippet.push_str("|\n");

        for (line_no, num_opcodes) in (0..).zip(num_opcodes_per_flag_set) {
            for bucket in InstructionBucket::iter().rev() {
                let bucket_active_in_flag_set = if line_no & bucket.flag() > 0 {
                    "y"
                } else {
                    "n"
                };
                let cell = format!("| {bucket_active_in_flag_set:>cell_width$} ");
                snippet.push_str(&cell);
            }
            let num_opcodes = format!("| {num_opcodes:>cell_width$} |\n");
            snippet.push_str(&num_opcodes);
        }

        let max_opcodes = format!(
            "\nMaximum number of opcodes per row is {}.\n",
            1 << (InstructionBit::COUNT - InstructionBucket::COUNT)
        );
        snippet.push_str(&max_opcodes);

        SpecSnippet {
            start_marker: "<!-- auto-gen info start opcode_pressure -->",
            stop_marker: "<!-- auto-gen info stop opcode_pressure -->",
            snippet,
        }
    }

    /// intended use: `cargo t print_all_master_table_indices -- --nocapture`
    #[macro_rules_attr::apply(test)]
    fn print_all_master_table_indices() {
        macro_rules! print_columns {
            (main $table:ident for $name:literal) => {{
                for column in $table::iter() {
                    let idx = column.master_main_index();
                    let name = $name;
                    println!("| {idx:>3} | {name:<11} | {column}");
                }
            }};
            (aux $table:ident for $name:literal) => {{
                for column in $table::iter() {
                    let idx = column.master_aux_index();
                    let name = $name;
                    println!("| {idx:>3} | {name:<11} | {column}");
                }
            }};
        }

        println!();
        println!("| idx | table       | main column");
        println!("|----:|:------------|:-----------");
        print_columns!(main ProgramMainColumn        for "program");
        print_columns!(main ProcessorMainColumn      for "processor");
        print_columns!(main OpStackMainColumn        for "op stack");
        print_columns!(main RamMainColumn            for "ram");
        print_columns!(main JumpStackMainColumn      for "jump stack");
        print_columns!(main HashMainColumn           for "hash");
        print_columns!(main CascadeMainColumn        for "cascade");
        print_columns!(main LookupMainColumn         for "lookup");
        print_columns!(main U32MainColumn            for "u32");
        print_columns!(main DegreeLoweringMainColumn for "degree low.");

        println!();
        println!("| idx | table       | auxiliary column");
        println!("|----:|:------------|:----------------");
        print_columns!(aux ProgramAuxColumn          for "program");
        print_columns!(aux ProcessorAuxColumn        for "processor");
        print_columns!(aux OpStackAuxColumn          for "op stack");
        print_columns!(aux RamAuxColumn              for "ram");
        print_columns!(aux JumpStackAuxColumn        for "jump stack");
        print_columns!(aux HashAuxColumn             for "hash");
        print_columns!(aux CascadeAuxColumn          for "cascade");
        print_columns!(aux LookupAuxColumn           for "lookup");
        print_columns!(aux U32AuxColumn              for "u32");
        print_columns!(aux DegreeLoweringAuxColumn   for "degree low.");
    }

    fn dummy_master_aux_table() -> MasterAuxTable {
        let domains = ProverDomains {
            trace: ArithmeticDomain::of_length(1 << 8).unwrap(),
            randomized_trace: ArithmeticDomain::of_length(1 << 9).unwrap(),
            quotient: ArithmeticDomain::of_length(1 << 10).unwrap(),
            quotient_overflow: None,
            fri: ArithmeticDomain::of_length(1 << 11).unwrap(),
        };
        let trace_table = Array2::zeros((domains.trace.len(), MasterAuxTable::NUM_COLUMNS));

        MasterAuxTable {
            num_trace_randomizers: 16,
            domains,
            trace_table,
            trace_randomizer_seed: StdRng::seed_from_u64(5323196155778693784).random(),
            batch_randomizer_trace_randomizers: [const { OnceLock::new() }; NUM_BATCH_RANDOMIZERS],
            low_degree_extended_table: None,
            working_table: None,
            trace_is_interpolated: false,
        }
    }

    #[macro_rules_attr::apply(test)]
    fn master_aux_table_mut() {
        let mut master_table = dummy_master_aux_table();

        let num_rows = master_table.domains().trace.len();
        Array2::from_elem((num_rows, ProgramAuxColumn::COUNT), 1.into())
            .move_into(&mut master_table.table_mut(TableId::Program));
        Array2::from_elem((num_rows, ProcessorAuxColumn::COUNT), 2.into())
            .move_into(&mut master_table.table_mut(TableId::Processor));
        Array2::from_elem((num_rows, OpStackAuxColumn::COUNT), 3.into())
            .move_into(&mut master_table.table_mut(TableId::OpStack));
        Array2::from_elem((num_rows, RamAuxColumn::COUNT), 4.into())
            .move_into(&mut master_table.table_mut(TableId::Ram));
        Array2::from_elem((num_rows, JumpStackAuxColumn::COUNT), 5.into())
            .move_into(&mut master_table.table_mut(TableId::JumpStack));
        Array2::from_elem((num_rows, HashAuxColumn::COUNT), 6.into())
            .move_into(&mut master_table.table_mut(TableId::Hash));
        Array2::from_elem((num_rows, CascadeAuxColumn::COUNT), 7.into())
            .move_into(&mut master_table.table_mut(TableId::Cascade));
        Array2::from_elem((num_rows, LookupAuxColumn::COUNT), 8.into())
            .move_into(&mut master_table.table_mut(TableId::Lookup));
        Array2::from_elem((num_rows, U32AuxColumn::COUNT), 9.into())
            .move_into(&mut master_table.table_mut(TableId::U32));

        let trace_domain_element = |column| {
            let maybe_element = master_table.trace_table.get((0, column));
            let xfe = maybe_element.unwrap().to_owned();
            xfe.unlift().unwrap().value()
        };

        assert_eq!(1, trace_domain_element(AUX_PROGRAM_TABLE_START));
        assert_eq!(2, trace_domain_element(AUX_PROCESSOR_TABLE_START));
        assert_eq!(3, trace_domain_element(AUX_OP_STACK_TABLE_START));
        assert_eq!(4, trace_domain_element(AUX_RAM_TABLE_START));
        assert_eq!(5, trace_domain_element(AUX_JUMP_STACK_TABLE_START));
        assert_eq!(6, trace_domain_element(AUX_HASH_TABLE_START));
        assert_eq!(7, trace_domain_element(AUX_CASCADE_TABLE_START));
        assert_eq!(8, trace_domain_element(AUX_LOOKUP_TABLE_START));
        assert_eq!(9, trace_domain_element(AUX_U32_TABLE_START));
    }

    /// The batched, single-pass out-of-domain evaluation must agree with
    /// evaluating every column's randomized interpolant.
    #[macro_rules_attr::apply(test)]
    fn out_of_domain_rows_agree_with_evaluating_column_interpolants() {
        let artifacts =
            crate::stark::tests::program_executing_every_instruction().generate_proof_artifacts();
        let main = &artifacts.master_main_table;
        let aux = &artifacts.master_aux_table;
        let point = xfe!([7, 11, 13]);
        let next_point = main.domains().trace.generator() * point;
        let points = [point, next_point];

        let main_rows = main.out_of_domain_rows(&points);
        let aux_rows = aux.out_of_domain_rows(&points);
        for (i, &z) in points.iter().enumerate() {
            assert_eq!(MasterMainTable::NUM_COLUMNS, main_rows[i].len());
            for (col, &actual) in main_rows[i].iter().enumerate() {
                let expected = main
                    .randomized_column_interpolant(col)
                    .evaluate::<_, XFieldElement>(z);
                assert_eq!(expected, actual, "main column {col}, point {i}");
            }
            assert_eq!(MasterAuxTable::NUM_COLUMNS, aux_rows[i].len());
            for (col, &actual) in aux_rows[i].iter().enumerate() {
                let expected = aux
                    .randomized_column_interpolant(col)
                    .evaluate::<_, XFieldElement>(z);
                assert_eq!(expected, actual, "aux column {col}, point {i}");
            }
        }
    }

    /// Test whether the AIR constraint evaluators are the same between
    ///  (a) the time when this test was written or last updated; and
    ///  (b) the time when the test is being executed.
    ///
    /// This test catches (with high probability) unintended changes, whether
    /// due to nondeterminisms (on a single machine or across various
    /// machines) or due to changes to the definitions of the constraints.
    /// If the change to the constraints was intentional, this test should
    /// be updated.
    ///
    /// This test might fail in the course of CI for a pull request, if in the
    /// meantime the constraints are modified on master. In this case, rebasing
    /// the topic branch on top of master is recommended.
    #[macro_rules_attr::apply(test)]
    fn air_constraints_evaluators_have_not_changed() {
        let mut rng = StdRng::seed_from_u64(3508729174085202315);

        // pseudorandomly populate circuit inputs
        let main_row_current_base = Array1::from(rng.random::<MainRow<BFieldElement>>().to_vec());
        let main_row_current_ext = Array1::from(rng.random::<MainRow<XFieldElement>>().to_vec());
        let aux_row_current = Array1::from(rng.random::<AuxiliaryRow>().to_vec());
        let main_row_next_base = Array1::from(rng.random::<MainRow<BFieldElement>>().to_vec());
        let main_row_next_ext = Array1::from(rng.random::<MainRow<XFieldElement>>().to_vec());
        let aux_row_next = Array1::from(rng.random::<AuxiliaryRow>().to_vec());
        let challenges = Challenges {
            challenges: rng.random(),
        };

        // invoke all possible AIR circuit evaluators
        let initial_base = MasterAuxTable::evaluate_initial_constraints(
            main_row_current_base.view(),
            aux_row_current.view(),
            &challenges,
        );
        let initial_extension = MasterAuxTable::evaluate_initial_constraints(
            main_row_current_ext.view(),
            aux_row_current.view(),
            &challenges,
        );
        let consistency_base = MasterAuxTable::evaluate_consistency_constraints(
            main_row_current_base.view(),
            aux_row_current.view(),
            &challenges,
        );
        let consistency_extension = MasterAuxTable::evaluate_consistency_constraints(
            main_row_current_ext.view(),
            aux_row_current.view(),
            &challenges,
        );
        let transition_base = MasterAuxTable::evaluate_transition_constraints(
            main_row_current_base.view(),
            aux_row_current.view(),
            main_row_next_base.view(),
            aux_row_next.view(),
            &challenges,
        );
        let transition_extension = MasterAuxTable::evaluate_transition_constraints(
            main_row_current_ext.view(),
            aux_row_current.view(),
            main_row_next_ext.view(),
            aux_row_next.view(),
            &challenges,
        );
        let terminal_base = MasterAuxTable::evaluate_terminal_constraints(
            main_row_current_base.view(),
            aux_row_current.view(),
            &challenges,
        );
        let terminal_extension = MasterAuxTable::evaluate_terminal_constraints(
            main_row_current_ext.view(),
            aux_row_current.view(),
            &challenges,
        );

        // interpret result as coefficient vector of polynomial
        let coefficients = [
            initial_base,
            initial_extension,
            consistency_base,
            consistency_extension,
            transition_base,
            transition_extension,
            terminal_base,
            terminal_extension,
        ]
        .concat();
        let polynomial = Polynomial::new(coefficients);

        // evaluate polynomial in pseudorandom indeterminate
        let value = polynomial.evaluate(rng.random::<XFieldElement>());
        let expected = xfe!([
            15273871912185644681_u64,
            11828122448468928557_u64,
            10350918637595545192_u64,
        ]);
        assert_eq!(
            expected, value,
            "expected: {expected}\nobserved: {value}\n\
            If there was an intentional change to the constraints, don't forget to \
            update the value of `expected`."
        );
    }

    #[macro_rules_attr::apply(proptest)]
    fn offsetting_randomizer_seed_is_linear(
        seed: <StdRng as SeedableRng>::Seed,
        total: u128,
        #[strategy(0..=#total)] partial: u128,
    ) {
        let expected = offset_rng_seed(seed, total);
        let offset_seed = offset_rng_seed(offset_rng_seed(seed, partial), total - partial);
        prop_assert_eq!(expected, offset_seed);
    }

    #[macro_rules_attr::apply(test)]
    fn batch_randomizers_can_be_prepared_without_the_other_columns() {
        let artifacts = TestableProgram::new(triton_program!(halt)).generate_proof_artifacts();
        let aux_table = artifacts.master_aux_table;
        let only_randomizers = artifacts.master_main_table.prepare_batch_randomizers();

        let randomizers_start = MasterAuxTable::NUM_COLUMNS - NUM_BATCH_RANDOMIZERS;
        assert_eq!(
            aux_table.trace_table.slice(s![.., randomizers_start..]),
            only_randomizers.trace_table,
        );
        for i in 0..MasterAuxTable::NUM_COLUMNS {
            assert_eq!(
                aux_table.trace_randomizer_for_column(i),
                only_randomizers.trace_randomizer_for_column(i),
            );
        }
    }

    #[macro_rules_attr::apply(test)]
    fn main_table_without_trace_table_knows_everything_but_the_trace() {
        let program = triton_program!(halt);
        let artifacts = TestableProgram::new(program.clone()).generate_proof_artifacts();
        let table = artifacts.master_main_table;
        let (aet, _) = crate::vm::VM::trace_execution(program, [].into(), [].into()).unwrap();
        let without_trace = MasterMainTable::new_without_trace_table(
            &aet,
            table.domains,
            table.num_trace_randomizers,
            table.trace_randomizer_seed,
        );

        assert_eq!(0, without_trace.trace_table.ncols());
        assert_eq!(table.trace_table.nrows(), without_trace.trace_table.nrows());
        for i in 0..MasterMainTable::NUM_COLUMNS {
            assert_eq!(
                table.trace_randomizer_for_column(i),
                without_trace.trace_randomizer_for_column(i),
            );
        }
    }

    /// Verify for a dummy trace table that the trace randomizer for every pair
    /// of columns have large Hamming distances. If this test fails, then the
    /// random number generator is not cryptographically secure or is misused
    /// somehow.
    #[macro_rules_attr::apply(test)]
    fn trace_randomizers_have_large_hamming_distances() {
        let aux_table = dummy_master_aux_table();

        // It is a priori possible that the first few coefficients are
        // correlated but then the latter coefficients are independent. We do
        // not want the latter coefficients to mask a far-from-random signal. So
        // we look at the first `num_coefficients`-many coefficients only.
        // This parameter must lie in 1..=aux_table.num_trace_randomizers.
        let num_coefficients = 1;

        // Binomial distribution with
        // n = total number of bits
        // p = q = 1/2
        let n = num_coefficients * EXTENSION_DEGREE * BFieldElement::BYTES * 8;
        let mean = n / 2;
        let variance = n / 4;
        let stddev = (variance as f64).sqrt();
        // four-sigma rule: four nines certainty
        let threshold = (mean as f64) - 4.0 * stddev;

        for i in 0..MasterAuxTable::NUM_COLUMNS {
            let randomizer_i = aux_table.trace_randomizer_for_column(i);
            for j in i + 1..MasterAuxTable::NUM_COLUMNS {
                let randomizer_j = aux_table.trace_randomizer_for_column(j);

                let first_few_coefficients = |poly: &Polynomial<XFieldElement>| {
                    poly.coefficients()
                        .iter()
                        .take(num_coefficients)
                        .flat_map(|xfe| xfe.coefficients)
                        .map(|bfe| bfe.value())
                        .collect_vec()
                        .into_iter()
                };

                let distance = first_few_coefficients(&randomizer_i)
                    .zip_eq(first_few_coefficients(&randomizer_j))
                    .map(|(lhs, rhs)| lhs ^ rhs)
                    .map(|u| u.count_ones())
                    .sum::<u32>();

                assert!(
                    f64::from(distance) > threshold,
                    "distance: {distance}\nthreshold: {threshold}"
                );
            }
        }
    }

    /// The batch randomizer column must be uniform of degree less than 2 N
    /// where N is the length of the trace domain.
    ///
    /// Writing the column's randomized interpolant as
    /// `b(X) = a(X) + Z(X)·r(X)`, that constraint requires N uniform
    /// coefficients in both `a` and `r`.
    ///
    ///  - `r` is the column's trace randomizer, of which this column needs N
    ///    instead of the h that suffice for every other column.
    ///  - `a` interpolates the column's trace-domain values, which must be
    ///    random rather than zero.
    ///
    /// Neither half alone is enough, and a proof in which one of them regresses
    /// still verifies. See the specification's chapter on Zero-Knowledge,
    /// section “Batch-Randomizer”.
    #[macro_rules_attr::apply(test)]
    fn batch_randomizer_column_is_uniform_over_the_randomized_trace_domain() {
        let aux_table = TestableProgram::new(triton_program!(halt))
            .generate_proof_artifacts()
            .master_aux_table;

        let trace_len = aux_table.domains().trace.len();
        let batch_randomizer = MasterAuxTable::NUM_COLUMNS - NUM_BATCH_RANDOMIZERS;

        // `r` has N coefficients, unlike every other column, which has h
        assert_eq!(
            trace_len,
            aux_table.num_trace_randomizers_for_column(batch_randomizer)
        );
        assert_eq!(
            aux_table.num_trace_randomizers(),
            aux_table.num_trace_randomizers_for_column(batch_randomizer - 1)
        );
        let full_degree = isize::try_from(trace_len).unwrap() - 1;
        let r = aux_table.trace_randomizer_for_column(batch_randomizer);
        assert_eq!(full_degree, r.degree());

        // `a` has N coefficients, too
        let column = aux_table.trace_table().column(batch_randomizer).to_vec();
        let a = aux_table.domains().trace.interpolate(&column);
        assert_eq!(full_degree, a.degree());
    }
}
