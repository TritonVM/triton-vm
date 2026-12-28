# Table Linking

Triton VM's tables are linked together using a variety of different cryptographic arguments.
The [section on arithmetization](arithmetization.md) incorporates all the necessary ingredients by defining the corresponding parts of the Arithmetic Execution Tables and the Arithmetic Intermediate Representation.
However, that presentation doesn't make it easy to follow and understand the specific arguments in use.
Therefor, the distinct “cross-table” or “table-linking” arguments are presented here in isolation.

## Compressing Multiple Elements

Mathematically, all arguments used in Triton VM are about single elements of the finite field $\mathbb{F}_p$.
In practice, it is very useful to argue about multiple elements.
A common trick is to “compress” multiple elements into a single one using random weights.
These weights are “supplied by the STARK verifier,” _i.e._, sampled using the Fiat-Shamir heuristic after the prover has committed to the elements in question.
For example, if $a$, $b$, and $c$ are to be incorporated into the cryptographic argument, then the prover

- commits to $a$, $b$, and $c$,
- samples weights $\alpha$, $\beta$, and $\gamma$ using the Fiat-Shamir heuristic,
- “compresses” the elements in question to $\delta = \alpha\cdot a + \beta\cdot b + \gamma\cdot c$, and
- uses $\delta$ in the cryptographic argument.

In the following, all cryptographic arguments are presented using single field elements.
Depending on the use case, this single element represents multiple, “compressed” elements.

## Processor Table and Hash Table

The instructions `hash`, `merkle_step`, and `merkle_step_mem` take their digests from the [Hash Table](hash-table.md) through one [Lookup Argument](lookup-argument.md).
The argument's entries are pairs of an input and a digest of the Tip5 permutation.

**The pairs.**
The *input* $a = (a_0, \dots, a_9)$ of such an instruction is the rate part of the state that Tip5 permutes.
For `hash`, it is `st0` through `st9` of the instruction's row.
For `merkle_step` and `merkle_step_mem`, it is the digest in `st0` through `st4` and the sibling digest in `hv0` through `hv4` of the instruction's row, in the order that `hv5` indicates; see instruction [`merkle_step`](instructions.md#merkle_step).
The *digest* $d = (d_0, \dots, d_4)$ is `st0` through `st4` of the next row.
In the Hash Table, every permutation in mode `hash` has a pair: the input is `state_0` through `state_9` in the permutation's first row, the row with `round_no` 0, and the digest is `state_0` through `state_4` in its last row, the row with `round_no` 5.

**Compression.**
Both tables compress a pair with the weights 🧄₀ through 🧄₉ and 🫛 into

$$
s(a) := \sum_{i=0}^{9} 🧄_i \cdot a_i , \qquad
c(a, d) := 🫛 \cdot s(a) + \sum_{i=0}^{4} 🧄_i \cdot d_i .
$$

The digest reuses the weights 🧄₀ through 🧄₄ of the input on purpose; the weight 🫛 keeps the two apart, as the section on soundness below shows.
The Hash Table computes $s(a)$ in the first row of a permutation, and its auxiliary column `HashInputCompression` carries $s(a)$ unchanged to the last row.

**The argument.**
The Processor Table's column `HashLookupClientLogDerivative` starts at 0.
For every row whose instruction is `hash`, `merkle_step`, or `merkle_step_mem`, its value in the next row is its value in that row plus $1 / (🫖 - c(a, d))$; otherwise, it does not change.
The Hash Table's column `HashLookupServerLogDerivative` starts at 0.
In the last row of every permutation in mode `hash`, its value is its value in the row before plus $m / (🫖 - c(a, d))$, where $m$ is the last row's `HashLookupMultiplicity`; otherwise, it does not change.
A terminal constraint requires

$$
\texttt{HashLookupClientLogDerivative} - \texttt{HashLookupServerLogDerivative} = 0 ,
$$

where the first column is read in the last row of the Processor Table and the second in the last row of the Hash Table.

### Soundness of the Hash Lookup

Suppose that the Hash Table satisfies its AIR constraints.
This section shows that then every pair that the Processor Table looks up is the pair of some permutation in mode `hash` in the Hash Table, except with the soundness error of the Lookup Argument.
The *Tip5 digest* of an input $a$ is the first five elements of the Tip5 permutation of the state $(a_0, \dots, a_9, 1, 1, 1, 1, 1, 1)$, which holds $a$ in the rate and 1 in each of the six elements of the capacity.
This is the state of the fixed-length domain of Tip5, `Tip5::new(Domain::FixedLength)`, with which the VM starts the permutation for `hash`, `merkle_step`, and `merkle_step_mem`, after it writes the input into the rate.
The first step below shows that each pair of the Hash Table consists of an input and its Tip5 digest.
Together with the statement above, it says that every digest the Processor Table looks up is the Tip5 digest of its input.
Constraint numbers in this section refer to the numbered lists of the chapter on the [Hash Table](hash-table.md).

First, every pair of the Hash Table is a pair of an input and its Tip5 digest.
This step depends on how the Hash Table applies the S-box of Tip5 to `state_0` through `state_3`, by splitting and looking up.
For each of these four elements, the columns `state_i_*_lkin` hold the four 16-bit limbs of the element before the S-box, and the columns `state_i_*_lkout` the limbs after it.
The Hash Table's consistency constraint 8 makes the decomposition of the element into these limbs unique.
The Lookup Argument of the Hash Table with the [Cascade Table](cascade-table.md), and that of the Cascade Table with the [Lookup Table](lookup-table.md), make each `lkout` limb the value that the split-and-lookup S-box of Tip5 assigns to the corresponding `lkin` limb.
They rely on the public Evaluation Argument of the Lookup Table, which fixes the table's content to that of Tip5.
So this step holds if the relations of these three arguments hold.
This step is the part of (AIR2) of section [Hypotheses on the Arithmetization](soundness.md#hypotheses-on-the-arithmetization) of the chapter on Soundness that concerns the permutations in mode `hash`.

Every row of the Hash Table has a `round_no` in $\{0, \dots, 5\}$, by induction over the rows.
The first row has `round_no` 0 by initial constraint 2.
If a row has `round_no` 5, the next row has `round_no` 0 by transition constraint 1.
Let a row have `round_no` $r \leqslant 4$.
If the row's `CI` is `sponge_init`, the next row has `round_no` 0 by transition constraint 3.
If the next row's `Mode` is `pad`, the next row has `round_no` 0 by consistency constraint 4.
Otherwise, transition constraint 2 gives the next row `round_no` $r + 1$: it increments `round_no` unless the next row's `Mode` is `pad`, the row's `CI` is `sponge_init`, or the row's `round_no` is 5.

This paragraph locates the rows of a permutation, starting from its last row.
By transition constraint 15, `HashLookupServerLogDerivative` accumulates a pair exactly in the rows with `round_no` 5 and `Mode` `hash`.
Let row $j$ be one of them.
Consider any row with `round_no` $r \geqslant 1$ and `Mode` `hash`.
It is not the first row, by initial constraint 2, so it has a predecessor.
The predecessor's `round_no` is not 5, by transition constraint 1, and its `CI` is not `sponge_init`, by transition constraint 3.
Since the row's `Mode` is not `pad`, transition constraint 2 then gives the predecessor `round_no` $r - 1$, and transition constraint 8 gives it the `Mode` `hash`.
Applied five times, from row $j$ backwards, this shows that the rows $j - 5$ through $j$ have `round_no` 0 through 5 and `Mode` `hash`.
By consistency constraint 2, their `CI` is the opcode of `hash`.

Transition constraint 3 is needed here.
Without it, a row with `Mode` `sponge`, `CI` `sponge_init`, `round_no` 0, and `HashInputCompression` $s(a)$ could precede a row with `Mode` `hash` and `round_no` 5.
No other constraint would forbid this pair of rows, and the second row would accumulate the pair $(a, D_0)$ for every $a$, where the digest $D_0$ does not depend on $a$.

In row $j - 5$, consistency constraint 7 sets each of `state_10` through `state_15`, the capacity, to 1.
So this row holds the state $(a_0, \dots, a_9, 1, \dots, 1)$, where the input $a$ is `state_0` through `state_9`.
For $r$ from 0 to 4, transition constraint 18 makes the state of row $j - 4 + r$ the result of round $r$ of the 5 rounds of Tip5 on the state of row $j - 5 + r$, with the round constants that consistency constraint 9 fixes.
The chapter on the Hash Table states constraint 18 only in words; its polynomials are those that `HashTable::tip5_constraints_as_circuits` in `triton-air/src/table/hash.rs` builds.
They take the S-box values of `state_0` through `state_3` from the `lkout` columns.
Transition constraint 17 looks up the limbs of every row whose `round_no` is not 5, whose `Mode` is not `pad`, and whose `CI` is not `sponge_init`, and so the limbs of each of the rows $j - 5$ through $j - 1$.
So `state_0` through `state_4` of row $j$ are the Tip5 digest of $a$.

Transition constraint 14 relates a row to its predecessor.
Row $j - 5$ has one, because it is not the first row of the table, whose `Mode` is `program_hashing` by initial constraint 1.
So transition constraint 14 applies to row $j - 5$, whose `round_no` is 0 and whose `Mode` is `hash`, and sets its `HashInputCompression` to $s(a)$.
The same constraint carries this value unchanged into the rows $j - 4$ through $j$, whose `round_no` is not 0.
So row $j$ accumulates the pair of $a$ and its Tip5 digest.

Second, the weight 🫛 separates input from digest.
The compression $c(a, d)$ is a polynomial of degree 2 in the 11 weights: the coefficient of $🫛 \cdot 🧄_i$ is $a_i$, and the coefficient of $🧄_i$ is $d_i$.
So two different pairs give two different polynomials.
Without 🫛, input and digest would share the weights 🧄₀ through 🧄₄.
Then adding any $e_i$ to $a_i$ and subtracting it from $d_i$, for $i < 5$, would give a different pair with the same compression for every choice of weights.

Third, let $(a^\ast, d^\ast)$ be a pair that the Processor Table looks up $k \geqslant 1$ times, and that is the pair of no permutation in the Hash Table.
The prover commits to the main tables before the verifier samples 🫖 and the weights, so all pairs and multiplicities are fixed field elements.
View the difference of the two columns' final values as a rational function of 🫖 and the weights.
By the second step, no other term of it has the denominator $🫖 - c(a^\ast, d^\ast)$.

Every denominator $🫖 - c(a, d)$ is monic of degree 1 in 🫖, with coefficients that are polynomials in the weights.
So two different denominators are coprime.
Collect the terms with the same denominator.
A sum $\sum_e m_e / (🫖 - c_e)$ with pairwise different $c_e$ and some $m_{e'} \neq 0$ is a non-zero rational function: multiplying it by the product of all denominators and setting $🫖 = c_{e'}$ leaves $m_{e'}$ times a product of non-zero differences $c_{e'} - c_e$.
In the difference of the two columns, the coefficient of $1 / (🫖 - c(a^\ast, d^\ast))$ is $k$, taken in $\mathbb{F}_p$, where $p = 2^{64} - 2^{32} + 1$.
It is non-zero, because $1 \leqslant k < p$: the Processor Table has $N$ rows and looks up at most one pair per row, and the verifier rejects $N > 2^{28}$.

So the difference of the two columns' final values is a non-zero rational function.
The terminal constraint holds only if the challenges are a root of its numerator, or of one of its denominators, where the corresponding transition constraint no longer determines the next value.
Section [Round 1](soundness.md#round-1-table-linking-challenges) of the chapter on Soundness bounds the probability of these events.

The argument does not need the multiplicities to count the lookups correctly, the pairs of the Hash Table to be distinct, or every pair of the Hash Table to be looked up.
The honest prover puts every distinct input into the Hash Table once, with the number of its lookups as multiplicity.
