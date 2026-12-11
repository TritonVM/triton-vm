# Data Structures

## Memory

The term *memory* refers to a data structure that gives read access (and possibly write access, too) to elements indicated by an *address*.
Regardless of the data structure, the address lives in the B-field.
There are four separate notions of memory:

1. *Program Memory*, from which the VM reads [instructions](instructions.md).
1. *Op Stack Memory*, which stores the operational stack.
1. *RAM*, to which the VM can read and write field elements.
1. *Jump Stack Memory*, which stores the entire jump stack.

## Program Memory

Program memory holds the [instructions](instructions.md) of the program currently executed by
Triton VM.
It is immutable.

A *word* is an element of the B-field.
Program memory holds one word per address: the opcode of every instruction, followed by the instruction's argument if it has one.
Let $L$ be the number of words, so that the addresses are $0, \ldots, L - 1$.
The VM decodes the instruction at address `ip` from these words, by the following definition.
Word `ip` is the opcode.
If the instruction takes an argument, word `ip + 1` is the argument.
If `ip + 1` $= L$, the argument is 1, which is also the first word of the program's [padding](program-attestation.md).

Decoding crashes the VM in three cases: if `ip` $\geqslant L$, if no instruction has the opcode, and if the argument lies outside the range that the [instruction's description](instructions.md) allows, such as 9 for `pop`.

The decoding rule holds at every address, including the address of another instruction's argument, which a `call` can jump to.
There, the argument is decoded as an opcode.
For example, the opcodes of `call`, `push` and `halt` are 49, 1 and 0, so the program `call 3 push 0 halt` has the words 49, 3, 1, 0, 0.
Address 3 holds the argument of `push 0`.
Execution of `call 3` continues at address 3 with word 0, which is the opcode of `halt`.

The proof system relates the same words to the [registers](registers.md) `ci`, the current instruction, and `nia`, the next instruction or argument.
For each address $r < L$, the [Program Table](program-table.md) offers the triple of $r$, word $r$, and word $r + 1$, where word $L$ is taken to be 1.
The [Processor Table](processor-table.md) looks up `ip`, `ci` and `nia` of every row that is not a padding row among these triples with a [Lookup Argument](lookup-argument.md) (Processor Table initial constraint 21 and transition constraint 3).

Step 9 of section [Soundness of the Padding Indicators](program-table.md#soundness-of-the-padding-indicators) shows that the Program Table offers exactly these triples for the words in its rows with `IsHashInputPadding` 0.
So $L$ is the number $n$ of these rows.
That section also shows that these words are the program whose digest the claim states, except with the soundness errors of the Lookup and Evaluation Arguments, and assuming that Tip5 is collision resistant.
So the proof system reads `ci` and `nia` at `ip` by the same rule as the VM.

The proof system also rejects the three cases in which decoding crashes the VM.
An `ip` $\geqslant L$ has no triple.
A padding row copies `ip`, `ci` and `nia` from the row before it, which was looked up.
In every row but the last, the Processor Table's transition constraint 10 rejects a `ci` that is not the opcode of an instruction.
The last row holds `halt` by the Processor Table's terminal constraint 1.
The [instruction groups](instruction-groups.md) `decompose_arg` and `prohibit_illegal_num_words` reject an argument outside its range.
They apply to a row whose instruction takes an argument, because its next row is not a padding row.
Otherwise the padding constraints would keep `ci`, and Processor Table transition constraint 2 would keep `IsPadding` 1, up to the last row.
The last row would then hold this instruction, but terminal constraint 1 requires `halt`, which takes no argument.

## Operational Stack

The stack is a last-in;first-out data structure that allows the program to store intermediate variables, pass arguments, and keep pointers to objects held in RAM.
In this document, the operational stack is either referred to as just “stack” or, if more clarity is desired, “op stack.”

From the Virtual Machine's point of view, the stack is a single, continuous object.
The first 16 elements of the stack can be accessed very conveniently.
Elements deeper in the stack require removing some of the higher elements, possibly after storing them in RAM.

For reasons of arithmetization, the stack is actually split into two distinct parts:
1. the _operational stack registers_ `st0` through `st15`, and
1. the _Op Stack Underflow Memory_.

The motivation and the interplay between the two parts is described and exemplified in [arithmetization of the Op Stack table](operational-stack-table.md).

## Random Access Memory

Triton VM has dedicated Random Access Memory.
It can hold up to $p$ many base field elements, where $p$ is the Oxfoi prime[^1].
Programs can read from and write to RAM using instructions [`read_mem`](instructions.md#read_mem--n)
and [`write_mem`](instructions.md#write_mem--n).

The initial RAM is determined by the entity running Triton VM.
Populating RAM this way can be beneficial for a program's execution and proving time, especially if substantial amounts of data from the input streams needs to be persisted in RAM.
This initialization is one form of secret input, and one of two mechanisms that make Triton VM a non-deterministic virtual machine.
The other mechanism is [dedicated instructions](about-instructions.md#non-deterministic-instructions).

## Jump Stack

Another last-in;first-out data structure, similar to the op stack.
The jump stack keeps track of return and destination addresses.
It changes only when control follows a [`call`](instructions.md#call--d) or
[`return`](instructions.md#return) instruction, and might change through the
[`recurse_or_return`](instructions.md#recurse_or_return) instruction.
Furthermore, executing instructions [`return`](instructions.md#return),
[`recurse`](instructions.md#recurse), and [`recurse_or_return`](instructions.md#recurse_or_return)
require a non-empty jump stack.

[^1]: Of course, the machine running Triton VM might have stricter limitations:
storing or accessing $(2^{64} - 2^{32} + 1)\cdot 63.99$ bits $\approx 127$ EiB of data is a non-trivial engineering feat.
