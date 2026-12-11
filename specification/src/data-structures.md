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

Program memory holds one word per address: the opcode of every instruction, followed by the instruction's argument if it has one.
The instruction at address `ip` is decoded from these words.
Word `ip` is its opcode.
If the instruction takes an argument, word `ip + 1` is the argument.
If `ip + 1` is past the end of the program, the argument is 1, the first word of the program's [padding](program-attestation.md).

The VM crashes in three cases: if `ip` is at or past the end of the program, if no instruction has the opcode, and if the argument lies outside the range that the [instruction's description](instructions.md) allows, such as 9 for `pop`.

The decoding rule holds at every address, including the address of another instruction's argument, which a `call` can jump to.
There, the argument is decoded as an opcode.
For example, the opcodes of `call`, `push` and `halt` are 49, 1 and 0, so the program `call 3 push 0 halt` has the words 49, 3, 1, 0, 0.
Address 3 holds the argument of `push 0`.
Execution of `call 3` continues at address 3 with word 0, which is the opcode of `halt`.

The [Program Table](program-table.md) and the [Processor Table](processor-table.md) decode instructions in the same way.
The instruction Lookup Argument relates the [registers](registers.md) `ci` and `nia` to words `ip` and `ip + 1`.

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
