# Program Table

The Program Table contains the entire program as a read-only list of [instruction opcodes](instructions.md) and their arguments.
The [processor](processor-table.md) looks up instructions and arguments using its [instruction pointer `ip`](registers.md).

For [program attestation](program-attestation.md), the program is [padded](program-attestation.md#mechanics) and sent to the [Hash Table](hash-table.md) in chunks of size 10, which is the $\texttt{rate}$ of the [Tip5 hash function][tip5].
Program padding is one 1 followed by the minimal number of 0’s necessary to make the padded input length a multiple of the $\texttt{rate}$[^padding].

## Main Columns

The Program Table consists of 7 main columns.
Those columns marked with an asterisk (\*) are only used for [program attestation](program-attestation.md).

| Column                      | Description                                                                               |
|:----------------------------|:------------------------------------------------------------------------------------------|
| `Address`                   | an instruction's address                                                                  |
| `Instruction`               | the (opcode of the) instruction                                                           |
| `LookupMultiplicity`        | how often an instruction has been executed                                                |
| \*`IndexInChunk`            | `Address` modulo the Tip5 $\texttt{rate}$, which is 10                                    |
| \*`MaxMinusIndexInChunkInv` | the inverse-or-zero of $\texttt{rate} - 1 - \texttt{IndexInChunk}$                        |
| \*`IsHashInputPadding`      | padding indicator for absorbing the program into the Sponge                               |
| `IsTablePadding`            | padding indicator for rows only required due to the dominating length of some other table |

## Auxiliary Columns

A [Lookup Argument](lookup-argument.md) with the [Processor Table](processor-table.md) establishes that the processor has loaded the correct instruction (and its argument) from program memory.
To establish the program memory's side of the Lookup Argument, the Program Table has auxiliary column `InstructionLookupServerLogDerivative`.

For sending the padded program to the [Hash Table](hash-table.md), a combination of two [Evaluation Arguments](evaluation-argument.md) is used.
The first, `PrepareChunkRunningEvaluation`, absorbs one chunk of $\texttt{rate}$ (_i.e._ 10) instructions at a time, after which it is reset and starts absorbing again.
The second, `SendChunkRunningEvaluation`, absorbs one such prepared chunk every 10 instructions.

## Padding

A padding row is a copy of the Program Table's last row with the following modifications:
1. column `Address` is increased by 1,
1. column `Instruction` is set to 0, 
1. column `LookupMultiplicity` is set to 0,
1. column `IndexInChunk` is set to `Address` mod $\texttt{rate}$,
1. column `MaxMinusIndexInChunkInv` is set to the inverse-or-zero of $\texttt{rate} - 1 - \texttt{IndexInChunk}$,
1. column `IsHashInputPadding` is set to 1, and
1. column `IsTablePadding` is set to 1.

Above procedure is iterated until the [necessary number of rows](arithmetization.md#padding) have been added.

## A Note on the Instruction [Lookup Argument](lookup-argument.md)

For almost all [table-linking arguments](table-linking.md), the initial row contains the argument's initial value after having applied the first update.
For example, the initial row for a [Lookup Argument](lookup-argument.md) usually contains $\frac{x}{\alpha - y}$ for some $x$ and $y$.
As an exception, the Program Table's instruction [Lookup Argument](lookup-argument.md) always records 0 in the initial row.

Recall that the Lookup Argument is not just about the instruction, but also about the instruction's argument if it has one, or the next instruction if it has none.
In the Program Table, this argument (or the next instruction) is recorded in the next row from the instruction in question.
Therefore, verifying correct application of the logarithmic derivative's update rule requires access to both the current and the next row.

Out of all [constraint types](arithmetization.md#arithmetic-intermediate-representation), only Transition Constraints have access to more than one row at a time.
This implies that the correct application of the first update of the instruction [Lookup Argument](lookup-argument.md) cannot be verified by an initial constraint.
Therefore, the recorded initial value must be independent of the second row.

Consequently, the final value for the [Lookup Argument](lookup-argument.md) is recorded in the first row just after the program description ends.
This row is guaranteed to exist because of the mechanics for [program attestation](program-attestation.md):
the program has to be padded with at least one 1 before it is hashed.

# Arithmetic Intermediate Representation

Let all household items (🪥, 🛁, etc.) be challenges, concretely evaluation points, supplied by the verifier.
Let all fruit & vegetables (🥝, 🥥, etc.) be challenges, concretely weights to compress rows, supplied by the verifier.
Both types of challenges are X-field elements, _i.e._, elements of $\mathbb{F}_{p^3}$.

## Initial Constraints

1. The `Address` is 0.
1. The `IndexInChunk` is 0.
1. The indicator `IsHashInputPadding` is 0.
1. The `InstructionLookupServerLogDerivative` is 0.
1. `PrepareChunkRunningEvaluation` has absorbed `Instruction` with respect to challenge 🪑.
1. `SendChunkRunningEvaluation` is 1.

### Initial Constraints as Polynomials

1. `Address`
1. `IndexInChunk`
1. `IsHashInputPadding`
1. `InstructionLookupServerLogDerivative`
1. `PrepareChunkRunningEvaluation - 🪑 - Instruction`
1. `SendChunkRunningEvaluation - 1`

## Consistency Constraints

1. The `MaxMinusIndexInChunkInv` is zero or the inverse of $\texttt{rate} - 1 -{}$ `IndexInChunk`.
1. The `IndexInChunk` is $\texttt{rate} - 1$ or the `MaxMinusIndexInChunkInv` is the inverse of $\texttt{rate} - 1 -{}$ `IndexInChunk`.
1. Indicator `IsHashInputPadding` is either 0 or 1.
1. Indicator `IsTablePadding` is either 0 or 1.
1. If `IsTablePadding` is 1, then `IsHashInputPadding` is 1.

### Consistency Constraints as Polynomials

1. `(1 - MaxMinusIndexInChunkInv · (rate - 1 - IndexInChunk)) · MaxMinusIndexInChunkInv`
1. `(1 - MaxMinusIndexInChunkInv · (rate - 1 - IndexInChunk)) · (rate - 1 - IndexInChunk)`
1. `IsHashInputPadding · (IsHashInputPadding - 1)`
1. `IsTablePadding · (IsTablePadding - 1)`
1. `IsTablePadding · (1 - IsHashInputPadding)`

## Transition Constraints

1. The `Address` increases by 1.
1. If the `IndexInChunk` is not $\texttt{rate} - 1$, it increases by 1. Else, the `IndexInChunk` in the next row is 0.
1. The indicator `IsHashInputPadding` is 0 or remains unchanged.
1. The padding indicator `IsTablePadding` is 0 or remains unchanged.
1. If `IsHashInputPadding` is 0 in the current row and 1 in the next row, then `Instruction` in the next row is 1.
1. If `IsHashInputPadding` is 1 in the current row then `Instruction` in the next row is 0.
1. If `IsHashInputPadding` is 1 in the current row and `IndexInChunk` is $\texttt{rate} - 1$ in the current row then `IsTablePadding` is 1 in the next row.
1. If `IsTablePadding` is 0 in the current row and 1 in the next row, then `IndexInChunk` in the next row is 0.
1. If `IsTablePadding` is 1 in the next row, then `IsHashInputPadding` is 1 in the current row.
1. If the current row is not a padding row, the logarithmic derivative accumulates the current row's address, the current row's instruction, and the next row's instruction with respect to challenges 🥝, 🥥, and 🫐 and indeterminate 🪥 respectively.
Otherwise, it remains unchanged.
1. If the `IndexInChunk` in the current row is not $\texttt{rate} - 1$, then `PrepareChunkRunningEvaluation` absorbs the `Instruction` in the next row with respect to challenge 🪑.
Otherwise, `PrepareChunkRunningEvaluation` resets and absorbs the `Instruction` in the next row with respect to challenge 🪑.
1. If the next row is not a padding row and the `IndexInChunk` in the next row is $\texttt{rate} - 1$, then `SendChunkRunningEvaluation` absorbs `PrepareChunkRunningEvaluation` in the next row with respect to variable 🪣.
Otherwise, it remains unchanged.

### Transition Constraints as Polynomials

1. `Address' - Address - 1`
1. `MaxMinusIndexInChunkInv · (IndexInChunk' - IndexInChunk - 1)`<br />
    ` + (1 - MaxMinusIndexInChunkInv · (rate - 1 - IndexInChunk)) · IndexInChunk'`
1. `IsHashInputPadding · (IsHashInputPadding' - IsHashInputPadding)`
1. `IsTablePadding · (IsTablePadding' - IsTablePadding)`
1. `(IsHashInputPadding - 1) · IsHashInputPadding' · (Instruction' - 1)`
1. `IsHashInputPadding · Instruction'`
1. `IsHashInputPadding · (1 - MaxMinusIndexInChunkInv · (rate - 1 - IndexInChunk)) · (IsTablePadding' - 1)`
1. `(IsTablePadding' - IsTablePadding) · IndexInChunk'`
1. `(1 - IsHashInputPadding) · IsTablePadding'`
1. `(1 - IsHashInputPadding) · ((InstructionLookupServerLogDerivative' - InstructionLookupServerLogDerivative) · (🪥 - 🥝·Address - 🥥·Instruction - 🫐·Instruction') - LookupMultiplicity)`<br />
    ` + IsHashInputPadding · (InstructionLookupServerLogDerivative' - InstructionLookupServerLogDerivative)`
1. `(rate - 1 - IndexInChunk) · (PrepareChunkRunningEvaluation' - 🪑·PrepareChunkRunningEvaluation - Instruction')`<br />
    ` + (1 - MaxMinusIndexInChunkInv · (rate - 1 - IndexInChunk)) · (PrepareChunkRunningEvaluation' - 🪑 - Instruction')`
1. `(IsTablePadding' - 1) · (1 - MaxMinusIndexInChunkInv' · (rate - 1 - IndexInChunk')) · (SendChunkRunningEvaluation' - 🪣·SendChunkRunningEvaluation - PrepareChunkRunningEvaluation')`<br />
    ` + (SendChunkRunningEvaluation' - SendChunkRunningEvaluation) · IsTablePadding'`<br />
    ` + (SendChunkRunningEvaluation' - SendChunkRunningEvaluation) · (rate - 1 - IndexInChunk')`<br />

### Soundness of the Padding Indicators

In this section, the *word* in a row is the value of its column `Instruction`, $N$ is the height of the table, and $r$ ranges over its rows.
Let $n$ be the number of rows in which `IsHashInputPadding` is 0, and let $P$ be the words in these rows.
The section shows two facts.

1. The instruction [Lookup Argument](lookup-argument.md) offers the [Processor Table](processor-table.md) only the rows $0, \ldots, n - 1$, so the processor executes only words of $P$.
2. `SendChunkRunningEvaluation` absorbs exactly the padding of $P$: the words of $P$, then 1, then the fewest 0's that make the length a multiple of 10. This is how [Tip5][tip5] pads variable-length input (section 2.5).

The Hash Table hashes what `SendChunkRunningEvaluation` absorbs, and the claim, the public statement that a proof is about, states the resulting digest; see [program attestation](program-attestation.md).
So the program that the processor executes is the program whose digest the claim states.
This holds except with the soundness errors of the Lookup and Evaluation Arguments, and assuming that Tip5 is collision resistant.
The proof takes nine steps.

1. `IsHashInputPadding` is a bit in every row (consistency constraint 3), is 0 in row 0 (initial constraint 3), never changes from 1 to 0 (transition constraint 3), and is 1 in row $N - 1$ (terminal constraint 1).
   So it is 0 in rows $0, \ldots, n - 1$ and 1 in rows $n, \ldots, N - 1$, and $1 \leqslant n \leqslant N - 1$.
1. The word in row $n$ is 1 (transition constraint 5), and the word in every later row is 0 (transition constraint 6).
1. `MaxMinusIndexInChunkInv` is the inverse-or-zero of $9 - {}$`IndexInChunk` (consistency constraints 1 and 2).
   So transition constraint 2 increases `IndexInChunk` by 1 if it is not 9, and sets it to 0 if it is 9.
   With initial constraints 1 and 2 and transition constraint 1, `Address` is $r$ and `IndexInChunk` is $r \bmod 10$ in row $r$.
1. `IsTablePadding` is a bit (consistency constraint 4) that never changes from 1 to 0 (transition constraint 4).
   Let $m$ be the first row in which it is 1, or $m = N$ if there is none.
   By consistency constraint 5, $m \geqslant n$.
   If $m < N$, transition constraint 9 gives `IsHashInputPadding` 1 in row $m - 1$, so $m \geqslant n + 1$.
   If $m = N$, step 1 gives $m \geqslant n + 1$ as well.
1. Let $r_9$ be the first row $r \geqslant n$ with `IndexInChunk` 9.
   It exists, and $r_9 \leqslant m - 1$.
   If $m < N$, transition constraint 8 gives `IndexInChunk` 0 in row $m$, so `IndexInChunk` is 9 in row $m - 1$ by step 3, and $m - 1 \geqslant n$ by step 4.
   If $m = N$, `IsTablePadding` is 0 in row $N - 1$, and terminal constraint 2 gives `IndexInChunk` 9 there; $N - 1 \geqslant n$ by step 1.
1. Conversely, $m \leqslant r_9 + 1$.
   If $r_9 + 1 < N$, transition constraint 7 gives `IsTablePadding` 1 in row $r_9 + 1$.
   Otherwise, $m \leqslant N = r_9 + 1$.
1. So $m = r_9 + 1$.
   By step 3, $m$ is the least multiple of 10 that is greater than $n$.
   By step 2, rows $n, \ldots, m - 1$ hold the words 1, 0, …, 0.
1. So rows $0, \ldots, m - 1$ hold the padding of $P$.
   By initial constraint 5 and transition constraint 11, `PrepareChunkRunningEvaluation` in a row with `IndexInChunk` 9 has absorbed the words of the 10 rows that end there, and nothing else.
   By consistency constraints 1 and 2, `1 - MaxMinusIndexInChunkInv'·(rate - 1 - IndexInChunk')` is 1 if `IndexInChunk'` is 9 and 0 otherwise.
   If `IsTablePadding'` is 1, the last two terms of the polynomial of transition constraint 12 sum to `(SendChunkRunningEvaluation' - SendChunkRunningEvaluation)·(10 - IndexInChunk')`, and `10 - IndexInChunk'` is not 0 by step 3.
   So, by initial constraint 6 and transition constraint 12, `SendChunkRunningEvaluation` absorbs `PrepareChunkRunningEvaluation` of row $r + 1$ exactly if `IndexInChunk` is 9 and `IsTablePadding` is 0 in row $r + 1$.
   By step 4, these are the rows $r + 1 < m$ with `IndexInChunk` 9.
   So it absorbs the chunks of rows $0, \ldots, m - 1$, in order, and nothing after row $m - 1$.
1. By initial constraint 4 and transition constraint 10, `InstructionLookupServerLogDerivative` accumulates exactly the rows $r < n$, each with its address $r$, its word, and the word in row $r + 1$.
   For row $n - 1$, that next word is 1, which is also what the VM uses as the argument past the end of the program (see [program memory](data-structures.md#program-memory)).

Version 9.1.0 lacked transition constraint 9, so `IsHashInputPadding` and `IsTablePadding` could both become 1 in row $m = n$.
Transition constraint 8 gives `IndexInChunk` 0 in row $m$, so $m$ is a multiple of 10 by step 3.

Let $Q$ be a program and $\bar Q$ its padding, that is, $Q$ followed by 1 and $j$ zeros, with $j \in [0, 9]$ such that the length of $\bar Q$ is a multiple of 10.
A prover could put $\bar Q$ into the rows with `IsHashInputPadding` 0, so that $P = \bar Q$ and $m = n$.

By the second to seventh sentences of step 8 and the first two sentences of step 4, none of which uses transition constraint 9, `SendChunkRunningEvaluation` then absorbs the chunks of $\bar Q$ and stops at row $n - 1$.
The chunk 1, 0, …, 0 that would pad $\bar Q$ itself is never absorbed, so the claim could state the digest of $Q$ while the processor executed the words of $\bar Q$.

For $j \geqslant 2$, the processor could execute the words 1, 0, 0 of $\bar Q$ as `push 0` followed by `halt`, since the opcodes of `push` and `halt` are 1 and 0.
An execution reaches these words by running past the last instruction of $Q$, or by a jump to an address of at least the length of $Q$.
The VM crashes there, as [program memory](data-structures.md#program-memory) describes, but the proof showed the program halting.
GitHub user tcp-raw reported this defect.

The specification of version 9.1.0 misprinted the polynomial of transition constraint 7, with factor `IsTablePadding'` in place of `IsTablePadding' - 1`.
The code had the correct factor.

## Terminal Constraints

1. The indicator `IsHashInputPadding` is 1.
1. The `IndexInChunk` is $\texttt{rate} - 1$ or the indicator `IsTablePadding` is 1.

### Terminal Constraints as Polynomials

1. `IsHashInputPadding - 1`
1. `(rate - 1 - IndexInChunk) · (IsTablePadding - 1)`

[tip5]: https://eprint.iacr.org/2023/107.pdf

[^padding]: See also section 2.5 “Fixed-Length versus Variable-Length” in the [Tip5 paper][tip5].
