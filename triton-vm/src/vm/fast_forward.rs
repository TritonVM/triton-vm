//! Running Triton VM as fast as possible: nothing is recorded but what it
//! takes to [record the execution in parallel][in_segments] afterwards.
//!
//! [in_segments]: super::VM::trace_execution_of_state_in_segments

use std::collections::HashMap;

use isa::instruction::Instruction;
use num_traits::ConstZero;
use twenty_first::prelude::*;

use crate::aet::segments::TraceLen;
use crate::table::u32::U32TableEntry;
use crate::vm::Environment;

/// An [`Environment`] that only keeps track of the machine's RAM, of the words
/// the machine reads from it, if so desired, and of how long the trace of
/// the execution has become.
pub(crate) struct FastForward {
    memory: Memory,

    /// The words that were read from RAM, in the order in which they were
    /// read. Together with the state of the machine at some point of its
    /// execution, this is all it takes to repeat the execution from there:
    /// what is written to RAM can only come back as a word read.
    words_read: Option<Vec<BFieldElement>>,

    /// The number of rows that the tables of the co-processors would have,
    /// had the execution been recorded.
    trace_len: TraceLen,
}

impl FastForward {
    /// For a machine with the given RAM. The RAM itself is left alone: in the
    /// end, it has to be told what has
    /// [changed](Self::write_modified_ram_to).
    pub fn new(ram: &HashMap<BFieldElement, BFieldElement>) -> Self {
        Self {
            memory: Memory::new(ram),
            words_read: None,
            trace_len: TraceLen::default(),
        }
    }

    /// Like [`Self::new`], and keep the [words read](Self::words_read).
    pub fn recording_words_read(ram: &HashMap<BFieldElement, BFieldElement>) -> Self {
        Self {
            words_read: Some(vec![]),
            ..Self::new(ram)
        }
    }

    /// The words read from RAM so far, in order, if they are being recorded.
    pub fn words_read(&self) -> &[BFieldElement] {
        self.words_read.as_deref().unwrap_or_default()
    }

    /// The number of rows that the Hash Table would have by now, had the
    /// execution been recorded.
    #[inline]
    pub fn num_hash_table_rows(&self) -> usize {
        self.trace_len.hash + self.trace_len.sponge
    }

    /// The number of rows that the tables of the co-processors would have by
    /// now, had the execution been recorded. No rows of the Processor Table
    /// are counted: the environment knows nothing about the machine's steps.
    pub fn trace_len(&self) -> TraceLen {
        self.trace_len
    }

    /// Bring the RAM this environment was created for up to date.
    pub fn write_modified_ram_to(&self, ram: &mut HashMap<BFieldElement, BFieldElement>) {
        self.memory.write_modified_words_to(ram);
    }
}

impl Environment for FastForward {
    #[inline]
    fn read_ram(
        &mut self,
        _: &HashMap<BFieldElement, BFieldElement>,
        _: u32,
        pointer: BFieldElement,
    ) -> BFieldElement {
        let word = self.memory.read(pointer);
        self.trace_len.ram += 1;
        if let Some(words_read) = &mut self.words_read {
            words_read.push(word);
        }
        word
    }

    #[inline]
    fn write_ram(
        &mut self,
        _: &mut HashMap<BFieldElement, BFieldElement>,
        _: u32,
        pointer: BFieldElement,
        value: BFieldElement,
    ) {
        self.memory.write(pointer, value);
        self.trace_len.ram += 1;
    }

    #[inline]
    fn permute(&mut self, instruction: Instruction, tip5: &mut Tip5) {
        tip5.permutation();
        match instruction {
            Instruction::Hash => self.trace_len.hash += tip5::NUM_ROUNDS + 1,
            _ => self.trace_len.sponge += tip5::NUM_ROUNDS + 1,
        }
    }

    #[inline]
    fn reset_sponge(&mut self) {
        self.trace_len.sponge += 1;
    }

    #[inline]
    fn call_u32(&mut self, _: impl FnOnce() -> U32TableEntry) {}

    #[inline]
    fn change_op_stack_height(&mut self, _: u32, stack: &[BFieldElement], previous_len: usize) {
        self.trace_len.op_stack += stack.len().abs_diff(previous_len);
    }
}

/// The RAM of a machine that is in a hurry.
///
/// Looking up a word in a [`HashMap`] takes a lot longer than the average
/// instruction. Programs like to access consecutive addresses, though, and
/// that is what this memory is made for: it keeps consecutive words together,
/// on a page, and remembers where the page is that was accessed last. Only
/// when another page is accessed, that page has to be looked up, in a hash
/// table whose hash function is a single multiplication.
struct Memory {
    /// The pages that hold at least one word that is in the RAM, in no
    /// particular order.
    pages: Vec<Page>,

    /// Where the pages are: a hash table with open addressing and linear
    /// probing. At least half of its slots are vacant.
    page_table: Vec<PageTableEntry>,

    /// The number of bits of a page number's hash that do not matter.
    hash_shift: u32,

    /// The number of the page that was accessed last, or
    /// [`PageTableEntry::NO_PAGE`].
    last_page_number: u64,

    /// The index of the page that was accessed last.
    last_page: usize,
}

/// [`Page::LEN`] consecutive words of the [`Memory`].
#[derive(Debug, Clone)]
struct Page {
    /// The address of the page's first word, in units of pages.
    number: u64,

    /// The words that were never written are 0.
    words: [BFieldElement; Self::LEN],

    /// One bit for every word: whether it was written since the memory was
    /// created.
    is_modified: u16,
}

impl Page {
    /// A page is two cache lines of words. Longer pages would be a waste on
    /// programs that access addresses far apart.
    const LEN: usize = 1 << Self::LOG2_LEN;
    const LOG2_LEN: u32 = 4;

    fn new(number: u64) -> Self {
        Self {
            number,
            words: [BFieldElement::ZERO; Self::LEN],
            is_modified: 0,
        }
    }
}

/// A slot of the [`Memory`]'s hash table.
#[derive(Debug, Copy, Clone)]
struct PageTableEntry {
    /// The number of the page, or [`Self::NO_PAGE`].
    page_number: u64,

    /// The index of the page.
    page: u32,
}

impl PageTableEntry {
    /// Greater than the number of any page.
    const NO_PAGE: u64 = u64::MAX;

    const VACANT: Self = Self {
        page_number: Self::NO_PAGE,
        page: 0,
    };
}

impl Memory {
    const MIN_LOG2_PAGE_TABLE_LEN: u32 = 6;

    /// A memory with the content of the given RAM, none of which counts as
    /// modified.
    fn new(ram: &HashMap<BFieldElement, BFieldElement>) -> Self {
        let log2_page_table_len = Self::MIN_LOG2_PAGE_TABLE_LEN;
        let mut memory = Self {
            pages: vec![],
            page_table: vec![PageTableEntry::VACANT; 1 << log2_page_table_len],
            hash_shift: u64::BITS - log2_page_table_len,
            last_page_number: PageTableEntry::NO_PAGE,
            last_page: 0,
        };
        for (address, &value) in ram {
            let (page_number, index_in_page) = Self::page_number_and_index(address.value());
            let page = memory.page_or_new_page(page_number);
            memory.pages[page].words[index_in_page] = value;
        }
        memory
    }

    #[inline]
    fn page_number_and_index(address: u64) -> (u64, usize) {
        let page_number = address >> Page::LOG2_LEN;
        let index_in_page = address as usize % Page::LEN;
        (page_number, index_in_page)
    }

    /// The slot of the hash table that holds the page with the given number,
    /// or, if there is no such page, the vacant slot that would.
    #[inline]
    fn page_table_slot(&self, page_number: u64) -> usize {
        // Fibonacci hashing: the golden ratio spreads consecutive pages,
        // and pages at regular distances in general, evenly over the table.
        const GOLDEN_RATIO: u64 = 0x9e37_79b9_7f4a_7c15;

        let last_slot = self.page_table.len() - 1;
        let mut slot = (page_number.wrapping_mul(GOLDEN_RATIO) >> self.hash_shift) as usize;
        loop {
            let slot_page_number = self.page_table[slot].page_number;
            if slot_page_number == page_number || slot_page_number == PageTableEntry::NO_PAGE {
                return slot;
            }
            slot = (slot + 1) & last_slot;
        }
    }

    /// The index of the page with the given number, if there is such a page.
    #[inline]
    fn page(&self, page_number: u64) -> Option<usize> {
        let entry = self.page_table[self.page_table_slot(page_number)];
        (entry.page_number == page_number).then_some(entry.page as usize)
    }

    /// The index of the page with the given number, which is a page of
    /// zeros if there has been no such page.
    fn page_or_new_page(&mut self, page_number: u64) -> usize {
        let mut slot = self.page_table_slot(page_number);
        if self.page_table[slot].page_number == page_number {
            return self.page_table[slot].page as usize;
        }

        if 2 * (self.pages.len() + 1) > self.page_table.len() {
            self.grow_page_table();
            slot = self.page_table_slot(page_number);
        }
        let page = u32::try_from(self.pages.len()).expect("the RAM must be reasonably small");
        self.page_table[slot] = PageTableEntry { page_number, page };
        self.pages.push(Page::new(page_number));

        page as usize
    }

    /// Double the number of slots of the hash table.
    #[cold]
    fn grow_page_table(&mut self) {
        self.hash_shift -= 1;
        self.page_table = vec![PageTableEntry::VACANT; 2 * self.page_table.len()];
        for page in 0..self.pages.len() {
            let page_number = self.pages[page].number;
            let slot = self.page_table_slot(page_number);
            let page = page as u32;
            self.page_table[slot] = PageTableEntry { page_number, page };
        }
    }

    /// The word at the given address, which is 0 if it was never written.
    #[inline]
    fn read(&mut self, pointer: BFieldElement) -> BFieldElement {
        let (page_number, index_in_page) = Self::page_number_and_index(pointer.value());
        if page_number != self.last_page_number {
            let Some(page) = self.page(page_number) else {
                return BFieldElement::ZERO;
            };
            self.last_page_number = page_number;
            self.last_page = page;
        }
        self.pages[self.last_page].words[index_in_page]
    }

    #[inline]
    fn write(&mut self, pointer: BFieldElement, value: BFieldElement) {
        let (page_number, index_in_page) = Self::page_number_and_index(pointer.value());
        if page_number != self.last_page_number {
            self.last_page = self.page_or_new_page(page_number);
            self.last_page_number = page_number;
        }
        let page = &mut self.pages[self.last_page];
        page.words[index_in_page] = value;
        page.is_modified |= 1 << index_in_page;
    }

    /// Write every word that was written since the memory was created to
    /// the given RAM.
    fn write_modified_words_to(&self, ram: &mut HashMap<BFieldElement, BFieldElement>) {
        for page in self.pages.iter().filter(|page| page.is_modified != 0) {
            for (index_in_page, &word) in page.words.iter().enumerate() {
                if page.is_modified & (1 << index_in_page) != 0 {
                    let address = (page.number << Page::LOG2_LEN) | index_in_page as u64;
                    ram.insert(BFieldElement::new(address), word);
                }
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest_arbitrary_adapter::arb;
    use test_strategy::proptest;

    use super::*;

    /// An address, with a preference for addresses that are close to each
    /// other.
    fn address() -> impl Strategy<Value = BFieldElement> {
        let region = prop_oneof![
            Just(0_u64),
            Just(1 << 32),
            Just(BFieldElement::P - 300),
            any::<u64>(),
        ];
        (region, 0..300_u64).prop_map(|(region, offset)| BFieldElement::new(region) + bfe!(offset))
    }

    #[proptest]
    fn memory_behaves_like_a_hash_map(
        #[strategy(vec((address(), arb()), 0..200))] initial_words: Vec<(
            BFieldElement,
            BFieldElement,
        )>,
        #[strategy(vec((address(), arb(), any::<bool>()), 0..3000))] accesses: Vec<(
            BFieldElement,
            BFieldElement,
            bool,
        )>,
    ) {
        let initial_ram = initial_words.into_iter().collect::<HashMap<_, _>>();
        let mut expected_ram = initial_ram.clone();
        let mut memory = Memory::new(&initial_ram);
        for (address, value, is_write) in accesses {
            if is_write {
                expected_ram.insert(address, value);
                memory.write(address, value);
            } else {
                let expected = expected_ram.get(&address).copied().unwrap_or_default();
                prop_assert_eq!(expected, memory.read(address));
            }
        }

        // reading leaves no trace
        let mut ram = initial_ram;
        memory.write_modified_words_to(&mut ram);
        prop_assert_eq!(expected_ram, ram);
    }

    #[test]
    fn memory_grows() {
        let mut memory = Memory::new(&HashMap::new());
        let page_table_len = memory.page_table.len();
        let addresses = (0..3 * page_table_len as u64).map(|i| bfe!(i * i * Page::LEN as u64));
        for address in addresses.clone() {
            memory.write(address, address + bfe!(1));
        }
        assert!(memory.page_table.len() >= 2 * memory.pages.len());
        assert!(memory.page_table.len() > page_table_len);

        let mut ram = HashMap::new();
        memory.write_modified_words_to(&mut ram);
        assert_eq!(3 * page_table_len, ram.len());
        for address in addresses {
            assert_eq!(address + bfe!(1), memory.read(address));
            assert_eq!(address + bfe!(1), ram[&address]);
        }
    }
}
