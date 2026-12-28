# Processor Table

The Processor Table records all of Triton VM states during execution of a particular program.
The states are recorded in chronological order.
The first row is the initial state, the last (non-[padding](arithmetization.md#padding)) row is the terminal state, _i.e._, the state after having executed instruction `halt`.
It is impossible to generate a valid proof if the instruction executed last is anything but `halt`.

It is worth highlighting the initialization of the operational stack.
Stack elements `st0` through `st10` are initially 0.
However, stack elements `st11` through `st15`, _i.e._, the very bottom of the stack, are initialized with the hash digest of the program that is being executed.
This is primarily useful for recursive verifiers: 
they can compare their own program digest to the program digest of the proof they are verifying.
This way, a recursive verifier can easily determine if they are actually recursing, or whether the proof they are checking was generated using an entirely different program.
A more detailed explanation of the mechanics can be found on the page about [program attestation](program-attestation.md).

## Main Columns

The processor consists of all registers defined in the [Instruction Set Architecture](isa.md).
Each register is assigned a column in the processor table.
Among them are the 15 [helper variable registers](registers.md#helper-variables) `hv0` through `hv14`, one column each.

## Auxiliary Columns

The Processor Table has the following auxiliary columns, corresponding to [Evaluation Arguments](evaluation-argument.md), [Permutation Arguments](permutation-argument.md), and [Lookup Arguments](lookup-argument.md):

1. `RunningEvaluationStandardInput` for the Evaluation Argument with the input symbols.
1. `RunningEvaluationStandardOutput` for the Evaluation Argument with the output symbols.
1. `ObligationStreamEvalArg` for the Evaluation Argument with the symbols of the obligation stream, with indeterminate 📜.
1. `InstructionLookupClientLogDerivative` for the Lookup Argument with the [Program Table](program-table.md)
1. `RunningProductOpStackTable` for the Permutation Argument with the [Op Stack Table](operational-stack-table.md).
1. `RunningProductRamTable` for the Permutation Argument with the [RAM Table](random-access-memory-table.md). Note that virtual column `instruction_type` holds value 1 for reads and 0 for writes.
1. `RunningProductJumpStackTable` for the Permutation Argument with the [Jump Stack Table](jump-stack-table.md).
1. `HashLookupClientLogDerivative` for the Lookup Argument with the [Hash Table](hash-table.md): every `hash`, `merkle_step` and `merkle_step_mem` looks up the pair of its input and its digest.
1. `RunningEvaluationSponge` for the Evaluation Argument with the [Hash Table](hash-table.md) for copying the 10 next to-be-absorbed elements from the processor to the hash coprocessor or the 10 next squeezed elements from the hash coprocessor to the processor, depending on the instruction.
    Instructions `x_absorb_horner3` and `b_absorb_horner10` copy their 10 to-be-absorbed elements as `sponge_absorb` does.
1. `U32LookupClientLogDerivative` for the Lookup Argument with the [U32 Table](u32-table.md).
1. `ClockJumpDifferenceLookupServerLogDerivative` for the Lookup Argument of clock jump differences with the [Op Stack Table](operational-stack-table.md), the [RAM Table](random-access-memory-table.md), and the [Jump Stack Table](jump-stack-table.md).

### Permutation Argument with the Op Stack Table

The subset [Permutation Argument](permutation-argument.md) with the [Op Stack Table](operational-stack-table.md) `RunningProductOpStackTable` establishes consistency of the op stack underflow memory.
The number of factors incorporated into the running product at any given cycle depends on the executed instruction in this cycle:
for every element pushed to or popped from the stack, there is one factor.
Namely, if the op stack grows, every element spilling from `st15` into op stack underflow memory will be incorporated as one factor;
and if the op stack shrinks, every element from op stack underflow memory being transferred into `st15` will be one factor.

Notably, if an instruction shrinks the op stack by more than one element in a single clock cycle, each spilled element is incorporated as one factor.
The same holds true for instructions growing the op stack by more than one element in a single clock cycle.

One key insight for this Permutation Argument is that the processor will always have access to the elements that are to be read from or written to underflow memory:
if the instruction grows the op stack, then the elements in question currently reside in the directly accessible, top part of the stack;
if the instruction shrinks the op stack, then the elements in question will be in the top part of the stack in the next cycle.
In either case, the [Transition Constraint](arithmetization.md#arithmetic-intermediate-representation) for the Permutation Argument can incorporate the explicitly listed elements as well as the corresponding trivial-to-compute `op_stack_pointer`.

## Padding

A padding row is a copy of the Processor Table's last row with the following modifications:
1. column `clk` is increased by 1,
1. column `IsPadding` is set to 1,
1. column `cjd_mul` is set to 0,

A notable exception:
if the row with `clk` equal to 1 is a padding row, then the value of `cjd_mul` is not constrained in that row.
The reason for this exception is the lack of “awareness” of padding rows in the [Jump Stack Table](jump-stack-table.md):
it keeps looking up clock jump differences in its padding section.
All these clock jumps are guaranteed to have magnitude 1.

# Arithmetic Intermediate Representation

Let all household items (🪥, 🛁, etc.) be challenges, concretely evaluation points, supplied by the verifier.
Let all fruit & vegetables (🥝, 🥥, etc.) be challenges, concretely weights to compress rows, supplied by the verifier.
Both types of challenges are X-field elements, _i.e._, elements of $\mathbb{F}_{p^3}$.

A transition constraint reads two consecutive rows, the current row and the next row.
A cell of the next row is written with a prime, as in `st0'`.
Some transition constraints read cells of both rows; the one for `HashLookupClientLogDerivative` is an example.
Take the following part of some execution trace, in which $L$ is the value of `HashLookupClientLogDerivative` in row $i$.

| Clock Cycle | Current Instruction |  st0 |  …  | `HashLookupClientLogDerivative`                                                                         |
|:------------|:--------------------|-----:|:---:|:--------------------------------------------------------------------------------------------------------|
| $i$         | `hash`              |   17 |  …  | $L$                                                                                                     |
| $i+1$       | `bar`               | 1337 |  …  | $L + 1 / (🫖 - 🫛 \cdot \sum_{j=0}^9 🧄_j \cdot \mathtt{st}_j - \sum_{j=0}^4 🧄_j \cdot \mathtt{st}_j')$ |

Here $\mathtt{st}_j$ is `stj` in row $i$, and $\mathtt{st}_j'$ is `stj` in row $i+1$.
The update applies to the pair of rows ($i$, $i+1$), conditional on `ci` (not `ci'`).
It takes the input of `hash` from row $i$, and the digest from row $i+1$, where `hash` has put it into `st0` through `st4`.

## Initial Constraints

1. The cycle counter `clk` is 0.
1. The instruction pointer `ip` is 0.
1. The jump address stack pointer `jsp` is 0.
1. The jump address origin `jso` is 0.
1. The jump address destination `jsd` is 0.
1. The operational stack element `st0` is 0.
1. The operational stack element `st1` is 0.
1. The operational stack element `st2` is 0.
1. The operational stack element `st3` is 0.
1. The operational stack element `st4` is 0.
1. The operational stack element `st5` is 0.
1. The operational stack element `st6` is 0.
1. The operational stack element `st7` is 0.
1. The operational stack element `st8` is 0.
1. The operational stack element `st9` is 0.
1. The operational stack element `st10` is 0.
1. The [Evaluation Argument](evaluation-argument.md) of operational stack elements `st11` through `st15` with respect to indeterminate 🥬 equals the public part of program digest challenge, 🫑.
See [program attestation](program-attestation.md) for more details.
1. The `op_stack_pointer` is 16.
1. `RunningEvaluationStandardInput` is 1.
1. `RunningEvaluationStandardOutput` is 1.
1. `ObligationStreamEvalArg` is 1.
1. `InstructionLookupClientLogDerivative` has absorbed the first row with respect to challenges 🥝, 🥥, and 🫐 and indeterminate 🪥.
1. `RunningProductOpStackTable` is 1.
1. `RunningProductRamTable` has absorbed the first row with respect to challenges 🍍, 🍈, 🍎, and 🌽 and indeterminate 🛋.
1. `RunningProductJumpStackTable` has absorbed the first row with respect to challenges 🍇, 🍅, 🍌, 🍏, and 🍐 and indeterminate 🧴.
1. `HashLookupClientLogDerivative` is 0; see section [The Lookup Argument with the Hash Table](#the-lookup-argument-with-the-hash-table).
1. `RunningEvaluationSponge` is 1.
1. `U32LookupClientLogDerivative` is 0.
1. `ClockJumpDifferenceLookupServerLogDerivative` starts having accumulated the first contribution.

## Consistency Constraints

1. The composition of instruction bits `ib0` through `ib6` corresponds to the current instruction `ci`.
1. The instruction bit `ib0` is a bit.
1. The instruction bit `ib1` is a bit.
1. The instruction bit `ib2` is a bit.
1. The instruction bit `ib3` is a bit.
1. The instruction bit `ib4` is a bit.
1. The instruction bit `ib5` is a bit.
1. The instruction bit `ib6` is a bit.
1. The padding indicator `IsPadding` is either 0 or 1.
1. If the current padding row is a padding row and `clk` is not 1, then the clock jump difference lookup multiplicity is 0.

### Deselectors

Write $\mathtt{ib}_i$ for the instruction bits `ib0` through `ib6`.
The *deselector* of an instruction is the product, over $i = 0, \ldots, 6$, of $\mathtt{ib}_i$ if bit $i$ of the instruction's opcode is 1, and of $1 - \mathtt{ib}_i$ otherwise.
Consistency constraints 1 to 8 make `ib0` through `ib6` the bits of `ci`.
Then the deselector of an instruction is 1 if `ci` is its opcode, and 0 otherwise.
Let `hash_deselector` be the deselector of `hash`, whose opcode is 18.

The opcodes of `merkle_step` and `merkle_step_mem`, 36 and 44, differ only in bit 3.
Let `merkle_step_deselector₆` be the product of the six factors, common to both deselectors, that do not involve `ib3`.
It is 1 if `ci` is 36 or 44, and 0 otherwise.

## Transition Constraints

Due to their complexity, instruction-specific constraints are defined [in their own section](instruction-specific-transition-constraints.md).
The instruction-specific constraints of a pair of rows apply if the next row is not a padding row.
If it is a padding row, the padding constraints apply instead: `ip`, `ci`, `nia`, the jump stack and the op stack do not change, and the pair of rows accesses neither RAM nor input or output.
As polynomials, every instruction-specific constraint, including the constraints of the instruction's [groups](instruction-groups.md), is multiplied by the deselector of its instruction, so that it applies exactly in rows whose `ci` is that instruction; see section [Deselectors](#deselectors).
Every instruction-specific constraint is also multiplied by `1 - IsPadding'`, and every padding constraint by `IsPadding'`.
The padding constraints are `ip' - ip`, `ci' - ci`, `nia' - nia`, and the constraints of the [instruction groups](instruction-groups.md) `keep_jump_stack`, `keep_op_stack`, `no_ram`, and `no_io`.
The following additional constraints also apply to every pair of rows.

1. The cycle counter `clk` increases by 1.
1. The padding indicator `IsPadding` is 0 or remains unchanged.
1. If the next row is not a padding row, the logarithmic derivative for the Program Table absorbs the next row with respect to challenges 🥝, 🥥, and 🫐 and indeterminate 🪥. Otherwise, it remains unchanged.
1. The running sum for the logarithmic derivative of the clock jump difference lookup argument accumulates the next row's `clk` with the appropriate multiplicity `cjd_mul` with respect to indeterminate 🪞.
1. The running product for the Jump Stack Table absorbs the next row with respect to challenges 🍇, 🍅, 🍌, 🍏, and 🍐 and indeterminate 🧴.
1. If the current instruction is `hash`, `merkle_step`, or `merkle_step_mem`, the logarithmic derivative for the Lookup Argument with the Hash Table accumulates the pair of the instruction's input in the current row and its digest in the next row with respect to challenges 🧄₀ through 🧄₉ and 🫛 and indeterminate 🫖. Otherwise, it remains unchanged. Section [The Lookup Argument with the Hash Table](#the-lookup-argument-with-the-hash-table) defines input, digest, and the polynomial.
1. If the current instruction is `sponge_init`, then the running evaluation “Sponge” absorbs the current instruction and the Sponge's default initial state with respect to challenges 🧅 and 🧄₀ through 🧄₉ and indeterminate 🧽.
    Else if the current instruction is `sponge_absorb`, then the running evaluation “Sponge” absorbs the current instruction and the current row with respect to challenges 🧅 and 🧄₀ through 🧄₉ and indeterminate 🧽.
    Else if the current instruction is `x_absorb_horner3` or `b_absorb_horner10`, then the running evaluation “Sponge” absorbs the opcode of instruction `sponge_absorb` and the current row with respect to challenges 🧅 and 🧄₀ through 🧄₉ and indeterminate 🧽.
    Else if the current instruction is `sponge_squeeze`, then the running evaluation “Sponge” absorbs the current instruction and the next row with respect to challenges 🧅 and 🧄₀ through 🧄₉ and indeterminate 🧽.
    Else if the current instruction is `sponge_absorb_mem`, then the running evaluation “Sponge” absorbs the opcode of instruction `sponge_absorb` and stack elements `st1` through `st4` of the next row and helper variables `hv0` through `hv5` with respect to challenges 🧅 and 🧄₀ through 🧄₉ and indeterminate 🧽.
    Otherwise, the running evaluation remains unchanged.
1.  1. If the current instruction is `split`, then the logarithmic derivative for the Lookup Argument with the U32 Table accumulates `st0` and `st1` in the next row and `ci` in the current row with respect to challenges 🥜, 🌰, and 🥑, and indeterminate 🧷.
    1. If the current instruction is `lt`, `and`, `xor`, or `pow`, then the logarithmic derivative for the Lookup Argument with the U32 Table accumulates `st0`, `st1`, and `ci` in the current row and `st0` in the next row with respect to challenges 🥜, 🌰, 🥑, and 🥕, and indeterminate 🧷.
    1. If the current instruction is `log_2_floor`, then the logarithmic derivative for the Lookup Argument with the U32 Table accumulates `st0` and `ci` in the current row and `st0` in the next row with respect to challenges 🥜, 🥑, and 🥕, and indeterminate 🧷.
    1. If the current instruction is `div_mod`, then the logarithmic derivative for the Lookup Argument with the U32 Table accumulates both
        1. `st0` in the next row and `st1` in the current row as well as the constants `opcode(lt)` and `1` with respect to challenges 🥜, 🌰, 🥑, and 🥕, and indeterminate 🧷.
        1. `st0` in the current row and `st1` in the next row as well as `opcode(split)` with respect to challenges 🥜, 🌰, and 🥑, and indeterminate 🧷.
    1. If the current instruction is `merkle_step` or `merkle_step_mem`, then the logarithmic derivative for the Lookup Argument with the U32 Table accumulates `st5` from the current and next rows as well as `opcode(split)` with respect to challenges 🥜, 🌰, and 🥑, and indeterminate 🧷.
    1. If the current instruction is `pop_count`, then the logarithmic derivative for the Lookup Argument with the U32 Table accumulates `st0` and `ci` in the current row and `st0` in the next row with respect to challenges 🥜, 🥑, and 🥕, and indeterminate 🧷.
    1. Else, _i.e._, if the current instruction is not a u32 instruction, the logarithmic derivative for the Lookup Argument with the U32 Table remains unchanged.
1. Exactly one instruction's deselector is 1 in the current row, that is, the sum of the deselectors of all instructions is 1. (Deselectors are defined in section [Deselectors](#deselectors).)

### The Lookup Argument with the Hash Table

The *input* of an instruction is a sequence of 10 elements of the current row, $\mathtt{in}_0, \ldots, \mathtt{in}_9$:

- for `hash`, `st0` through `st9`;
- for `merkle_step` and `merkle_step_mem` with `hv5` = 0, `st0` through `st4` followed by `hv0` through `hv4`;
- for `merkle_step` and `merkle_step_mem` with `hv5` = 1, `hv0` through `hv4` followed by `st0` through `st4`.

As polynomials, the input of `merkle_step` and `merkle_step_mem` is $\mathtt{in}_j = (1 - \mathtt{hv5}) \cdot \mathtt{st}_j + \mathtt{hv5} \cdot \mathtt{hv}_j$ and $\mathtt{in}_{j+5} = (1 - \mathtt{hv5}) \cdot \mathtt{hv}_j + \mathtt{hv5} \cdot \mathtt{st}_j$ for $j = 0, \ldots, 4$.
The instruction-specific constraints of both instructions require `hv5` to be 0 or 1.
The *digest* of the instruction is `st0'` through `st4'`, the next row's `st0` through `st4`.
The *compressed pair* of the instruction is

$$
c = 🫛 \cdot \sum_{j=0}^{9} 🧄_j \cdot \mathtt{in}_j + \sum_{j=0}^{4} 🧄_j \cdot \mathtt{st}_j'.
$$

Write $c_\mathsf{hash}$ for the compressed pair with the input of `hash`, and $c_\mathsf{merkle}$ for the one with the input of `merkle_step`.
Writing `L` for `HashLookupClientLogDerivative`, transition constraint 6 is

```text
  (ci - 18)·(ci - 36)·(ci - 44)·(L' - L)
+ hash_deselector·((L' - L)·(🫖 - c_hash) - 1)
+ merkle_step_deselector₆·((L' - L)·(🫖 - c_merkle) - 1)
```

with the deselectors of section [Deselectors](#deselectors).
It determines `L'` from `L`, the two main rows, and the challenges.
There are three cases.

- `ci` is none of 18, 36 and 44. Then `hash_deselector` and `merkle_step_deselector₆` are 0, and the product `(ci - 18)·(ci - 36)·(ci - 44)` is not 0. So `L'` is `L`.
- `ci` is 18. Then the product is 0, `hash_deselector` is 1, and `merkle_step_deselector₆` is 0. So `L'` is $L + 1/(🫖 - c_\mathsf{hash})$.
- `ci` is 36 or 44. Then the product is 0, `hash_deselector` is 0, and `merkle_step_deselector₆` is 1. So `L'` is $L + 1/(🫖 - c_\mathsf{merkle})$.

If 🫖 equals the compressed pair, no value of `L'` satisfies the constraint, and the prover cannot complete the proof.
For a given trace and given weights, this happens for at most one value of 🫖 per row.

The constraint reads the input from the current row of a pair.
If row 0 holds `hash`, `merkle_step` or `merkle_step_mem`, the table has a row 1, because terminal constraint 1 requires `halt` in the last row.
Row 0 is then the current row of the pair of rows 0 and 1, so transition constraint 6 accounts for the instruction in row 0.
Hence no initial constraint needs to account for it, and initial constraint 26 sets `L` to 0, the initial value of a [Lookup Argument](lookup-argument.md).
Terminal constraint 1 requires `halt`, whose opcode is 0, in the table's last row.
The padding rows keep `ci` from the row before them, so if there are padding rows, the last row that is not a padding row holds `halt` as well.
So `ci` is 0 in that row and in all padding rows, and the constraint leaves `L` unchanged into and within the padding rows.

The [Hash Table](hash-table.md) holds the other side of this Lookup Argument.

## Terminal Constraints

1. In the last row, register “current instruction” `ci` is 0, corresponding to instruction `halt`.
