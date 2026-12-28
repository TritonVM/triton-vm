# Instruction-Specific Transition Constraints

## Instruction `push` + `a`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The instruction's argument `a` is moved onto the stack.

### Polynomials

1. `st0' - nia`

## Instruction `pop` + `n`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)

## Instruction `divine` + `n`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)

## Instruction `pick` + `i`

This instruction makes use of [indicator polynomials](instruction-groups.md#indicator-polynomials-ind_ihv3-hv2-hv1-hv0).
In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

For 0 ⩽ `i` < 16:
1. Stack element `i` is moved to the top.
1. For 0 ⩽ `j` < `i`: stack element `j` is shifted down by 1.
1. For `j` > `i`: stack element `j` remains unchanged.

## Instruction `place` + `i`

This instruction makes use of [indicator polynomials](instruction-groups.md#indicator-polynomials-ind_ihv3-hv2-hv1-hv0).
In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

For 0 ⩽ `i` < 16:
1. Stack element 0 is moved to position `i`.
1. For 0 ⩽ `j` < `i`: stack element `j` is shifted up by 1.
1. For `j` > `i`: stack element `j` remains unchanged.

## Instruction `dup` + `i`

This instruction makes use of [indicator polynomials](instruction-groups.md#indicator-polynomials-ind_ihv3-hv2-hv1-hv0).
In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. If `i` is 0, then `st0` is put on top of the stack and <br />
    if `i` is 1, then `st1` is put on top of the stack and <br />
    if `i` is 2, then `st2` is put on top of the stack and <br />
    if `i` is 3, then `st3` is put on top of the stack and <br />
    if `i` is 4, then `st4` is put on top of the stack and <br />
    if `i` is 5, then `st5` is put on top of the stack and <br />
    if `i` is 6, then `st6` is put on top of the stack and <br />
    if `i` is 7, then `st7` is put on top of the stack and <br />
    if `i` is 8, then `st8` is put on top of the stack and <br />
    if `i` is 9, then `st9` is put on top of the stack and <br />
    if `i` is 10, then `st10` is put on top of the stack and <br />
    if `i` is 11, then `st11` is put on top of the stack and <br />
    if `i` is 12, then `st12` is put on top of the stack and <br />
    if `i` is 13, then `st13` is put on top of the stack and <br />
    if `i` is 14, then `st14` is put on top of the stack and <br />
    if `i` is 15, then `st15` is put on top of the stack.

### Polynomials

1. `ind_0(hv3, hv2, hv1, hv0)·(st0' - st0)`<br />
    `+ ind_1(hv3, hv2, hv1, hv0)·(st0' - st1)`<br />
    `+ ind_2(hv3, hv2, hv1, hv0)·(st0' - st2)`<br />
    `+ ind_3(hv3, hv2, hv1, hv0)·(st0' - st3)`<br />
    `+ ind_4(hv3, hv2, hv1, hv0)·(st0' - st4)`<br />
    `+ ind_5(hv3, hv2, hv1, hv0)·(st0' - st5)`<br />
    `+ ind_6(hv3, hv2, hv1, hv0)·(st0' - st6)`<br />
    `+ ind_7(hv3, hv2, hv1, hv0)·(st0' - st7)`<br />
    `+ ind_8(hv3, hv2, hv1, hv0)·(st0' - st8)`<br />
    `+ ind_9(hv3, hv2, hv1, hv0)·(st0' - st9)`<br />
    `+ ind_10(hv3, hv2, hv1, hv0)·(st0' - st10)`<br />
    `+ ind_11(hv3, hv2, hv1, hv0)·(st0' - st11)`<br />
    `+ ind_12(hv3, hv2, hv1, hv0)·(st0' - st12)`<br />
    `+ ind_13(hv3, hv2, hv1, hv0)·(st0' - st13)`<br />
    `+ ind_14(hv3, hv2, hv1, hv0)·(st0' - st14)`<br />
    `+ ind_15(hv3, hv2, hv1, hv0)·(st0' - st15)`

## Instruction `swap` + `i`

This instruction makes use of [indicator polynomials](instruction-groups.md#indicator-polynomials-ind_ihv3-hv2-hv1-hv0).
In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

For 0 ⩽ `i` < 16:
1. Stack element `i` is moved to the top.
1. The top stack element is moved to position `i`
1. For `j` ≠ `i`: stack element `j` remains unchanged.

## Instruction `nop`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)

## Instruction `skiz`

For the correct behavior of instruction [`skiz`](instructions.md#skiz), the instruction pointer `ip` needs to increment by either 1, or 2, or 3.
The concrete value depends on the top of the stack `st0` and the next instruction, held in `nia`.

Helper variable `hv0` helps with identifying whether `st0` is 0.
To this end, it holds the inverse-or-zero of `st0`, _i.e._, is 0 if and only if `st0` is 0, and is the inverse of `st0` otherwise.

Efficient arithmetization of instruction `skiz` makes use of one of the properties of
[opcodes](about-instructions.md#regarding-opcodes).
Concretely, the least significant bit of an opcode is 1 if and only if the instruction takes an argument.
The arithmetization of `skiz` can incorporate this simple flag by decomposing `nia` into helper variable registers `hv`,
similarly to how `ci` is (always) deconstructed into instruction bit registers `ib`.
Correct decomposition is guaranteed by employing a [range check](https://en.wikipedia.org/wiki/Bounds_checking).

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. Helper variable `hv1` is the inverse of `st0` or 0.
1. Helper variable `hv1` is the inverse of `st0` or `st0` is 0.
1. The next instruction `nia` is decomposed into helper variables `hv1` through `hv5`.
1. The indicator helper variable `hv1` is either 0 or 1.
    Here, `hv1 == 1` means that `nia` takes an argument.
1. The helper variable `hv2` is either 0 or 1 or 2 or 3.
1. The helper variable `hv3` is either 0 or 1 or 2 or 3.
1. The helper variable `hv4` is either 0 or 1 or 2 or 3.
1. The helper variable `hv5` is either 0 or 1 or 2 or 3.
1. If `st0` is non-zero, register `ip` is incremented by 1.
If `st0` is 0 and `nia` takes no argument, register `ip` is incremented by 2.
If `st0` is 0 and `nia` takes an argument, register `ip` is incremented by 3.

Written as Disjunctive Normal Form, the last constraint can be expressed as:

10. (Register `st0` is 0 or `ip` is incremented by 1), and
(`st0` has a multiplicative inverse or `hv1` is 1 or `ip` is incremented by 2), and
(`st0` has a multiplicative inverse or `hv1` is 0 or `ip` is incremented by 3).

Since the three cases are mutually exclusive, the three respective polynomials can be summed up into one.

### Polynomials

1. `(st0·hv0 - 1)·hv0`
1. `(st0·hv0 - 1)·st0`
1. `nia - hv1 - 2·hv2 - 8·hv3 - 32·hv4 - 128·hv5`
1. `hv1·(hv1 - 1)`
1. `hv2·(hv2 - 1)·(hv2 - 2)·(hv2 - 3)`
1. `hv3·(hv3 - 1)·(hv3 - 2)·(hv3 - 3)`
1. `hv4·(hv4 - 1)·(hv4 - 2)·(hv4 - 3)`
1. `hv5·(hv5 - 1)·(hv5 - 2)·(hv5 - 3)`
1. `(ip' - (ip + 1)·st0)`<br />
    ` + ((ip' - (ip + 2))·(st0·hv0 - 1)·(hv1 - 1))`<br />
    ` + ((ip' - (ip + 3))·(st0·hv0 - 1)·hv1)`

### Helper variable definitions for `skiz`

1. `hv0 = inverse(st0)` (if `st0 ≠ 0`)
1. `hv1 = nia mod 2`
1. `hv2 = (nia >> 1) mod 4`
1. `hv3 = (nia >> 3) mod 4`
1. `hv4 = (nia >> 5) mod 4`
1. `hv5 = nia >> 7`

## Instruction `call` + `d`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The jump stack pointer `jsp` is incremented by 1.
1. The jump's origin `jso` is set to the current instruction pointer `ip` plus 2.
1. The jump's destination `jsd` is set to the instruction's argument `d`.
1. The instruction pointer `ip` is set to the instruction's argument `d`.

### Polynomials

1. `jsp' - (jsp + 1)`
1. `jso' - (ip + 2)`
1. `jsd' - nia`
1. `ip' - nia`

## Instruction `return`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The jump stack pointer `jsp` is decremented by 1.
1. The instruction pointer `ip` is set to the last call's origin `jso`.

### Polynomials

1. `jsp' - (jsp - 1)`
1. `ip' - jso`

## Instruction `recurse`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The jump stack is not empty: `hv0` is the inverse of the jump stack pointer `jsp`.
1. The jump stack pointer `jsp` does not change.
1. The last jump's origin `jso` does not change.
1. The last jump's destination `jsd` does not change.
1. The instruction pointer `ip` is set to the last jump's destination `jsd`.

### Polynomials

1. `jsp·hv0 - 1`
1. `jsp' - jsp`
1. `jso' - jso`
1. `jsd' - jsd`
1. `ip' - jsd`

### Helper variable definitions for `recurse`

1. `hv0 = inverse(jsp)`

### Soundness of the jump stack check for `recurse`

Polynomial `jsp·hv0 - 1` vanishes if and only if `jsp ≠ 0` and `hv0` is the inverse of `jsp`.
It applies to a row that executes `recurse`, by the following argument.
The row is not the last row, which holds `halt` (terminal constraint 1 of the [Processor Table](processor-table.md)), and the next row is not a padding row.
If it were, the padding constraints of the [Processor Table](processor-table.md#transition-constraints) would keep `ci`, and its transition constraint 2 would keep `IsPadding` 1, up to the last row, where terminal constraint 1 requires `halt` instead.
So in a row that executes `recurse`, a value of `hv0` that satisfies the polynomial exists exactly if `jsp ≠ 0`, and then it is unique.

It remains to show that `jsp ≠ 0` holds in the field exactly if the VM's jump stack is not empty.
Let $p = 2^{64} - 2^{32} + 1$ be the modulus of the B-field, and let $N$ be the height of the Jump Stack Table.

The [Permutation Argument](permutation-argument.md) between the [Processor Table](processor-table.md) (initial constraint 24, transition constraint 5) and the [Jump Stack Table](jump-stack-table.md) (initial constraint 5, transition constraint 7 as polynomials) shows that the values of `jsp` in the Processor Table are values of `jsp` in the Jump Stack Table.
This holds except with the soundness error of the Permutation Argument.

In the Jump Stack Table, `jsp` is 0 in the first row (initial constraint 2), and it increases by 0 or 1 from each row to the next (transition constraint 1 as polynomials, `(jsp' - (jsp + 1))·(jsp' - jsp)`).
So every value of `jsp` is an integer in $[0, N)$.
The verifier rejects a padded height above $2^{28}$, and every table has the padded height as its height (see section [The Interactive Oracle Proof](soundness.md#the-interactive-oracle-proof) of the chapter Soundness).
So $N \leqslant 2^{28} < p$.

In the Processor Table, `jsp` is 0 in the first row (initial constraint 3).
It increases by 1 on `call`, and decreases by 1 on `return` and on `recurse_or_return` with `ST5 = ST6`, by their constraints in this chapter.
`recurse`, and `recurse_or_return` with `ST5 ≠ ST6`, keep it by their own constraints.
Every other instruction keeps it by its [instruction group](instruction-groups.md) `keep_jump_stack`, directly or through `step_1` or `step_2`.
No other value of `ci` occurs, by Processor Table transition constraint 9.
Pairs whose next row is a padding row keep it by the padding constraints (see [Processor Table](processor-table.md#transition-constraints)).

A decrease from 0 would give $p - 1$, which is not in $[0, N)$, so `jsp` never decreases from 0.
An increase from a value below $N$ gives at most $N < p$.
So no step wraps around modulo $p$, and `jsp` equals the number of `call`s minus the number of returns so far, where a return is a `return` or a `recurse_or_return` with `ST5 = ST6`.
This is the length of the VM's jump stack.

Version 9.1.0 lacked this constraint, so a proof could show `recurse` on an empty jump stack setting `ip` to `jsd`, where the VM crashes.
GitHub user tcp-raw reported this defect.

## Instruction `recurse_or_return`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The jump stack is not empty: `hv1` is the inverse of the jump stack pointer `jsp`, that is, `jsp·hv1 - 1` is 0.
1. If `ST5` equals `ST6`, then `ip` in the next row equals `jso` in the current row.
1. If `ST5` equals `ST6`, then `jsp` decrements by one.
1. If `ST5` equals `ST6`, then `hv0` in the current row is 0.
1. If `ST5` is unequal to `ST6`, then `hv0` in the current row is the inverse of `(ST6 - ST5)`.
1. If `ST5` is unequal to `ST6`, then `ip` in the next row is equal to `jsd` in the current row.
1. If `ST5` is unequal to `ST6`, then `jsp` remains unchanged.
1. If `ST5` is unequal to `ST6`, then `jso` remains unchanged.
1. If `ST5` is unequal to `ST6`, then `jsd` remains unchanged.

### Helper variable definitions for `recurse_or_return`

To help arithmetizing the equality check between `ST5` and `ST6`, helper variable `hv0` is the inverse-or-zero of `(ST6 - ST5)`.
To prove that the jump stack is not empty, helper variable `hv1` is the inverse of `jsp`.

### Soundness of the jump stack check for `recurse_or_return`

The VM crashes on `recurse_or_return` if the jump stack is empty, whatever the values of `ST5` and `ST6`.
The constraint `jsp·hv1 - 1 = 0` of description item 1 holds whatever `ST5` and `ST6` are.
By the argument [for `recurse`](#soundness-of-the-jump-stack-check-for-recurse), with `recurse_or_return` in place of `recurse`, a value of `hv1` that satisfies it exists exactly if the jump stack is not empty, and then it is unique.

Even without this constraint, `recurse_or_return` with `ST5 = ST6` was rejected on an empty jump stack: it sets `jsp` to $0 - 1 = p - 1$, which no row of the Jump Stack Table holds.
With `ST5 ≠ ST6`, it does not change `jsp`.
Version 9.1.0 lacked this constraint, so a proof could show it setting `ip` to `jsd` on an empty jump stack, where the VM crashes.
GitHub user tcp-raw reported this defect.

## Instruction `assert`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The current top of the stack `st0` is 1.

### Polynomials

1. `st0 - 1`

## Instruction `halt`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The instruction executed in the following step is instruction `halt`.

### Polynomials

1. `ci' - ci`

## Instruction `read_mem` + `n`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The RAM pointer `st0` is decremented by `n`.
1. If `n` is 1, then `st1` is moved into `st2`<br />
    else if `n` is 2, then `st1` is moved into `st3`<br />
    else if `n` is 3, then `st1` is moved into `st4`<br />
    else if `n` is 4, then `st1` is moved into `st5`<br />
    else if `n` is 5, then `st1` is moved into `st6`.
1. If `n` is 1, then `st2` is moved into `st3`<br />
    else if `n` is 2, then `st2` is moved into `st4`<br />
    else if `n` is 3, then `st2` is moved into `st5`<br />
    else if `n` is 4, then `st2` is moved into `st6`<br />
    else if `n` is 5, then `st2` is moved into `st7`.
1. If `n` is 1, then `st3` is moved into `st4`<br />
    else if `n` is 2, then `st3` is moved into `st5`<br />
    else if `n` is 3, then `st3` is moved into `st6`<br />
    else if `n` is 4, then `st3` is moved into `st7`<br />
    else if `n` is 5, then `st3` is moved into `st8`.
1. If `n` is 1, then `st4` is moved into `st5`<br />
    else if `n` is 2, then `st4` is moved into `st6`<br />
    else if `n` is 3, then `st4` is moved into `st7`<br />
    else if `n` is 4, then `st4` is moved into `st8`<br />
    else if `n` is 5, then `st4` is moved into `st9`.
1. If `n` is 1, then `st5` is moved into `st6`<br />
    else if `n` is 2, then `st5` is moved into `st7`<br />
    else if `n` is 3, then `st5` is moved into `st8`<br />
    else if `n` is 4, then `st5` is moved into `st9`<br />
    else if `n` is 5, then `st5` is moved into `st10`.
1. If `n` is 1, then `st6` is moved into `st7`<br />
    else if `n` is 2, then `st6` is moved into `st8`<br />
    else if `n` is 3, then `st6` is moved into `st9`<br />
    else if `n` is 4, then `st6` is moved into `st10`<br />
    else if `n` is 5, then `st6` is moved into `st11`.
1. If `n` is 1, then `st7` is moved into `st8`<br />
    else if `n` is 2, then `st7` is moved into `st9`<br />
    else if `n` is 3, then `st7` is moved into `st10`<br />
    else if `n` is 4, then `st7` is moved into `st11`<br />
    else if `n` is 5, then `st7` is moved into `st12`.
1. If `n` is 1, then `st8` is moved into `st9`<br />
    else if `n` is 2, then `st8` is moved into `st10`<br />
    else if `n` is 3, then `st8` is moved into `st11`<br />
    else if `n` is 4, then `st8` is moved into `st12`<br />
    else if `n` is 5, then `st8` is moved into `st13`.
1. If `n` is 1, then `st9` is moved into `st10`<br />
    else if `n` is 2, then `st9` is moved into `st11`<br />
    else if `n` is 3, then `st9` is moved into `st12`<br />
    else if `n` is 4, then `st9` is moved into `st13`<br />
    else if `n` is 5, then `st9` is moved into `st14`.
1. If `n` is 1, then `st10` is moved into `st11`<br />
    else if `n` is 2, then `st10` is moved into `st12`<br />
    else if `n` is 3, then `st10` is moved into `st13`<br />
    else if `n` is 4, then `st10` is moved into `st14`<br />
    else if `n` is 5, then `st10` is moved into `st15`.
1. If `n` is 1, then `st11` is moved into `st12`<br />
    else if `n` is 2, then `st11` is moved into `st13`<br />
    else if `n` is 3, then `st11` is moved into `st14`<br />
    else if `n` is 4, then `st11` is moved into `st15`<br />
    else if `n` is 5, then the op stack pointer grows by 5.
1. If `n` is 1, then `st12` is moved into `st13`<br />
    else if `n` is 2, then `st12` is moved into `st14`<br />
    else if `n` is 3, then `st12` is moved into `st15`<br />
    else if `n` is 4, then the op stack pointer grows by 4<br />
    else if `n` is 5, then with the Op Stack Table accumulates `st11` through `st15`.
1. If `n` is 1, then `st13` is moved into `st14`<br />
    else if `n` is 2, then `st13` is moved into `st15`<br />
    else if `n` is 3, then the op stack pointer grows by 3<br />
    else if `n` is 4, then the running product with the Op Stack Table accumulates `st12` through `st15`<br />
    else if `n` is 5, then the running product with the RAM Table accumulates next row's `st1` through `st5`.
1. If `n` is 1, then `st14` is moved into `st15`<br />
    else if `n` is 2, then the op stack pointer grows by 2<br />
    else if `n` is 3, then the running product with the Op Stack Table accumulates `st13` through `st15`<br />
    else if `n` is 4, then the running product with the RAM Table accumulates next row's `st1` through `st4`<br />
1. If `n` is 1, then the op stack pointer grows by 1<br />
    else if `n` is 2, then the running product with the Op Stack Table accumulates `st14` and `st15`<br />
    else if `n` is 3, then the running product with the RAM Table accumulates next row's `st1` through `st3`.
1. If `n` is 1, then the running product with the Op Stack Table accumulates `st15`<br />
    else if `n` is 2, then the running product with the RAM Table accumulates next row's `st1` and `st2`.
1. If `n` is 1, then the running product with the RAM Table accumulates next row's `st1`.

## Instruction `write_mem` + `n`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The RAM pointer `st0` is incremented by `n`.
1. If `n` is 1, then `st2` is moved into `st1`<br />
    else if `n` is 2, then `st3` is moved into `st1`<br />
    else if `n` is 3, then `st4` is moved into `st1`<br />
    else if `n` is 4, then `st5` is moved into `st1`<br />
    else if `n` is 5, then `st6` is moved into `st1`.
1. If `n` is 1, then `st3` is moved into `st2`<br />
    else if `n` is 2, then `st4` is moved into `st2`<br />
    else if `n` is 3, then `st5` is moved into `st2`<br />
    else if `n` is 4, then `st6` is moved into `st2`<br />
    else if `n` is 5, then `st7` is moved into `st2`.
1. If `n` is 1, then `st4` is moved into `st3`<br />
    else if `n` is 2, then `st5` is moved into `st3`<br />
    else if `n` is 3, then `st6` is moved into `st3`<br />
    else if `n` is 4, then `st7` is moved into `st3`<br />
    else if `n` is 5, then `st8` is moved into `st3`.
1. If `n` is 1, then `st5` is moved into `st4`<br />
    else if `n` is 2, then `st6` is moved into `st4`<br />
    else if `n` is 3, then `st7` is moved into `st4`<br />
    else if `n` is 4, then `st8` is moved into `st4`<br />
    else if `n` is 5, then `st9` is moved into `st4`.
1. If `n` is 1, then `st6` is moved into `st5`<br />
    else if `n` is 2, then `st7` is moved into `st5`<br />
    else if `n` is 3, then `st8` is moved into `st5`<br />
    else if `n` is 4, then `st9` is moved into `st5`<br />
    else if `n` is 5, then `st10` is moved into `st5`.
1. If `n` is 1, then `st7` is moved into `st6`<br />
    else if `n` is 2, then `st8` is moved into `st6`<br />
    else if `n` is 3, then `st9` is moved into `st6`<br />
    else if `n` is 4, then `st10` is moved into `st6`<br />
    else if `n` is 5, then `st11` is moved into `st6`.
1. If `n` is 1, then `st8` is moved into `st7`<br />
    else if `n` is 2, then `st9` is moved into `st7`<br />
    else if `n` is 3, then `st10` is moved into `st7`<br />
    else if `n` is 4, then `st11` is moved into `st7`<br />
    else if `n` is 5, then `st12` is moved into `st7`.
1. If `n` is 1, then `st9` is moved into `st8`<br />
    else if `n` is 2, then `st10` is moved into `st8`<br />
    else if `n` is 3, then `st11` is moved into `st8`<br />
    else if `n` is 4, then `st12` is moved into `st8`<br />
    else if `n` is 5, then `st13` is moved into `st8`.
1. If `n` is 1, then `st10` is moved into `st9`<br />
    else if `n` is 2, then `st11` is moved into `st9`<br />
    else if `n` is 3, then `st12` is moved into `st9`<br />
    else if `n` is 4, then `st13` is moved into `st9`<br />
    else if `n` is 5, then `st14` is moved into `st9`.
1. If `n` is 1, then `st11` is moved into `st10`<br />
    else if `n` is 2, then `st12` is moved into `st10`<br />
    else if `n` is 3, then `st13` is moved into `st10`<br />
    else if `n` is 4, then `st14` is moved into `st10`<br />
    else if `n` is 5, then `st15` is moved into `st10`.
1. If `n` is 1, then `st12` is moved into `st11`<br />
    else if `n` is 2, then `st13` is moved into `st11`<br />
    else if `n` is 3, then `st14` is moved into `st11`<br />
    else if `n` is 4, then `st15` is moved into `st11`<br />
    else if `n` is 5, then the op stack pointer shrinks by 5.
1. If `n` is 1, then `st13` is moved into `st12`<br />
    else if `n` is 2, then `st14` is moved into `st12`<br />
    else if `n` is 3, then `st15` is moved into `st12`<br />
    else if `n` is 4, then the op stack pointer shrinks by 4<br />
    else if `n` is 5, then the running product with the Op Stack Table accumulates next row's `st11` through `st15`.
1. If `n` is 1, then `st14` is moved into `st13`<br />
    else if `n` is 2, then `st15` is moved into `st13`<br />
    else if `n` is 3, then the op stack pointer shrinks by 3<br />
    else if `n` is 4, then the running product with the Op Stack Table accumulates next row's `st12` through `st15`<br />
    else if `n` is 5, then the running product with the RAM Table accumulates `st1` through `st5`.
1. If `n` is 1, then `st15` is moved into `st14`<br />
    else if `n` is 2, then the op stack pointer shrinks by 2<br />
    else if `n` is 3, then the running product with the Op Stack Table accumulates next row's `st13` through `st15`<br />
    else if `n` is 4, then the running product with the RAM Table accumulates `st1` through `st4`.
1. If `n` is 1, then the op stack pointer shrinks by 1<br />
    else if `n` is 2, then the running product with the Op Stack Table accumulates next row's `st14` and `st15`<br />
    else if `n` is 3, then the running product with the RAM Table accumulates `st1` through `st2`.
1. If `n` is 1, then the running product with the Op Stack Table accumulates next row's `st15`<br />
    else if `n` is 2, then the running product with the RAM Table accumulates `st1` and `st1`.
1. If `n` is 1, then the running product with the RAM Table accumulates `st1`.

## Instruction `hash`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
The [Lookup Argument with the Hash Table](processor-table.md#the-lookup-argument-with-the-hash-table) guarantees that `st0'` through `st4'` are the digest of `st0` through `st9`.

### Description

1. `st10` is moved into `st5`.
1. `st11` is moved into `st6`.
1. `st12` is moved into `st7`.
1. `st13` is moved into `st8`.
1. `st14` is moved into `st9`.
1. `st15` is moved into `st10`.
1. The op stack pointer shrinks by 5.
1. The running product with the Op Stack Table accumulates next row's `st11` through `st15`.

### Polynomials

1. `st5' - st10`
1. `st6' - st11`
1. `st7' - st12`
1. `st8' - st13`
1. `st9' - st14`
1. `st10' - st15`
1. `op_stack_pointer' - op_stack_pointer + 5`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍊 - 🍉·op_stack_pointer' - 🫒·st15')`<br />
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 1) - 🫒·st14')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 2) - 🫒·st13')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 3) - 🫒·st12')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 4) - 🫒·st11')`

## Instruction `assert_vector`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. `st0` is equal to `st5`.
1. `st1` is equal to `st6`.
1. `st2` is equal to `st7`.
1. `st3` is equal to `st8`.
1. `st4` is equal to `st9`.
1. `st10` is moved into `st5`.
1. `st11` is moved into `st6`.
1. `st12` is moved into `st7`.
1. `st13` is moved into `st8`.
1. `st14` is moved into `st9`.
1. `st15` is moved into `st10`.
1. The op stack pointer shrinks by 5.
1. The running product with the Op Stack Table accumulates next row's `st11` through `st15`.

### Polynomials

1. `st5 - st0`
1. `st6 - st1`
1. `st7 - st2`
1. `st8 - st3`
1. `st9 - st4`
1. `st5' - st10`
1. `st6' - st11`
1. `st7' - st12`
1. `st8' - st13`
1. `st9' - st14`
1. `st10' - st15`
1. `op_stack_pointer' - op_stack_pointer + 5`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍊 - 🍉·op_stack_pointer' - 🫒·st15')`<br />
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 1) - 🫒·st14')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 2) - 🫒·st13')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 3) - 🫒·st12')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 4) - 🫒·st11')`

## Instruction `sponge_init`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [Hash Table](hash-table.md).

## Instruction `sponge_absorb`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Beyond that, correct transition is guaranteed by the [Hash Table](hash-table.md).

### Description

1. `st10` is moved into `st0`.
1. `st11` is moved into `st1`.
1. `st12` is moved into `st2`.
1. `st13` is moved into `st3`.
1. `st14` is moved into `st4`.
1. `st15` is moved into `st5`.
1. The op stack pointer shrinks by 10.
1. The running product with the Op Stack Table accumulates next row's `st6` through `st15`.

### Polynomials

1. `st0' - st10`
1. `st1' - st11`
1. `st2' - st12`
1. `st3' - st13`
1. `st4' - st14`
1. `st5' - st15`
1. `op_stack_pointer' - op_stack_pointer + 10`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍊 - 🍉·op_stack_pointer' - 🫒·st15')`<br />
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 1) - 🫒·st14')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 2) - 🫒·st13')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 3) - 🫒·st12')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 4) - 🫒·st11')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 5) - 🫒·st10')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 6) - 🫒·st9')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 7) - 🫒·st8')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 8) - 🫒·st7')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 9) - 🫒·st6')`

## Instruction `sponge_absorb_mem`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Beyond that, correct transition is guaranteed by the [Hash Table](hash-table.md) and the [RAM Table](random-access-memory-table.md).

### Description

1. `st0` is incremented by 10.
1. `st1'` through `st4'` holds `RAM[st0 + 0]` through `RAM[st0 + 3]`.
1. `hv0` through `hv5` holds `RAM[st0 + 4]` through `RAM[st0 + 9]`.

## Instruction `sponge_squeeze`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Beyond that, correct transition is guaranteed by the [Hash Table](hash-table.md).

### Description

1. `st0` is moved into `st10`.
1. `st1` is moved into `st11`.
1. `st2` is moved into `st12`.
1. `st3` is moved into `st13`.
1. `st4` is moved into `st14`.
1. `st5` is moved into `st15`.
1. The op stack pointer grows by 10.
1. The running product with the Op Stack Table accumulates `st6` through `st15`.

### Polynomials

1. `st10' - st0`
1. `st11' - st1`
1. `st12' - st2`
1. `st13' - st3`
1. `st14' - st4`
1. `st15' - st5`
1. `op_stack_pointer' - op_stack_pointer - 10`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍉·op_stack_pointer - 🫒·st15)`<br />
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 1) - 🫒·st14)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 2) - 🫒·st13)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 3) - 🫒·st12)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 4) - 🫒·st11)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 5) - 🫒·st10)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 6) - 🫒·st9)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 7) - 🫒·st8)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 8) - 🫒·st7)`<br/>
    `·(🪤 - 🍋·clk - 🍉·(op_stack_pointer + 9) - 🫒·st6)`

## Instruction `add`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The sum of the top two stack elements is moved into the top of the stack.

### Polynomials

1. `st0' - (st0 + st1)`

## Instruction `mul`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The product of the top two stack elements is moved into the top of the stack.

### Polynomials

1. `st0' - st0·st1`

## Instruction `invert`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The top of the stack's inverse is moved into the top of the stack.

### Polynomials

1. `st0'·st0 - 1`

## Instruction `eq`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. Helper variable `hv0` is the inverse of the difference of the stack's two top-most elements or 0.
1. Helper variable `hv0` is the inverse of the difference of the stack's two top-most elements or the difference is 0.
1. The new top of the stack is 1 if the difference between the stack's two top-most elements is not invertible, 0 otherwise.

### Polynomials

1. `hv0·(hv0·(st1 - st0) - 1)`
1. `(st1 - st0)·(hv0·(st1 - st0) - 1)`
1. `st0' - (1 - hv0·(st1 - st0))`

### Helper variable definitions for `eq`

1. `hv0 = inverse(rhs - lhs)` if `rhs ≠ lhs`.
1. `hv0 = 0` if `rhs = lhs`.

## Instruction `split`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Part of the correct transition, namely the range check on the instruction's result, is guaranteed by the [U32 Table](u32-table.md).

### Description

1. The top of the stack is decomposed as 32-bit chunks into the stack's top-most two elements.
1. Helper variable `hv0` holds the inverse of $2^{32} - 1$ subtracted from the high 32 bits or the low 32 bits are 0.

### Polynomials

1. `st0 - (2^32·st1' + st0')`
1. `st0'·(hv0·(st1' - (2^32 - 1)) - 1)`

### Helper variable definitions for `split`

Given the high 32 bits of `st0` as `hi = st0 >> 32` and the low 32 bits of `st0` as `lo = st0 & 0xffff_ffff`,

1. `hv0 = (hi - (2^32 - 1))` if `lo ≠ 0`.
1. `hv0 = 0` if `lo = 0`.

## Instruction `lt`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [U32 Table](u32-table.md).

## Instruction `and`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [U32 Table](u32-table.md).

## Instruction `xor`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [U32 Table](u32-table.md).

## Instruction `log2floor`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [U32 Table](u32-table.md).

## Instruction `pow`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [U32 Table](u32-table.md).

## Instruction `div_mod`

Recall that instruction `div_mod` takes stack `_ d n` and computes `_ q r` where `n` is the numerator, `d` is the denominator, `r` is the remainder, and `q` is the quotient.
The following two properties are guaranteed by the [U32 Table](u32-table.md):
1. The remainder `r` is smaller than the denominator `d`, and
1. all four of `n`, `d`, `q`, and `r` are u32s.

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. Numerator is quotient times denominator plus remainder: `n == q·d + r`.

### Polynomials

1. `st0 - st1·st1' - st0'`
1. `st2' - st2`

## Instruction `pop_count`

This instruction is fully constrained by its [instruction groups](instruction-groups.md)
Beyond that, correct transition is guaranteed by the [U32 Table](u32-table.md).

## Instruction `xx_add`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The result of adding `st0` to `st3` is moved into `st0`.
1. The result of adding `st1` to `st4` is moved into `st1`.
1. The result of adding `st2` to `st5` is moved into `st2`.
1. `st6` is moved into `st3`.
1. `st7` is moved into `st4`.
1. `st8` is moved into `st5`.
1. `st9` is moved into `st6`.
1. `st10` is moved into `st7`.
1. `st11` is moved into `st8`.
1. `st12` is moved into `st9`.
1. `st13` is moved into `st10`.
1. `st14` is moved into `st11`.
1. `st15` is moved into `st12`.
1. The op stack pointer shrinks by 3.
1. The running product with the Op Stack Table accumulates next row's `st13` through `st15`.

### Polynomials

1. `st0' - (st0 + st3)`
1. `st1' - (st1 + st4)`
1. `st2' - (st2 + st5)`
1. `st3' - st6`
1. `st4' - st7`
1. `st5' - st8`
1. `st6' - st9`
1. `st7' - st10`
1. `st8' - st11`
1. `st9' - st12`
1. `st10' - st13`
1. `st11' - st14`
1. `st12' - st15`
1. `op_stack_pointer' - op_stack_pointer + 3`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍊 - 🍉·op_stack_pointer' - 🫒·st15')`<br />
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 1) - 🫒·st14')`<br/>
    `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 2) - 🫒·st13')`

## Instruction `xx_mul`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The coefficient of x^0 of multiplying the two X-Field elements on the stack is moved into `st0`.
1. The coefficient of x^1 of multiplying the two X-Field elements on the stack is moved into `st1`.
1. The coefficient of x^2 of multiplying the two X-Field elements on the stack is moved into `st2`.
1. `st6` is moved into `st3`.
1. `st7` is moved into `st4`.
1. `st8` is moved into `st5`.
1. `st9` is moved into `st6`.
1. `st10` is moved into `st7`.
1. `st11` is moved into `st8`.
1. `st12` is moved into `st9`.
1. `st13` is moved into `st10`.
1. `st14` is moved into `st11`.
1. `st15` is moved into `st12`.
1. The op stack pointer shrinks by 3.
1. The running product with the Op Stack Table accumulates next row's `st13` through `st15`.

### Polynomials

1. `st0' - (st0·st3 - st2·st4 - st1·st5)`
1. `st1' - (st1·st3 + st0·st4 - st2·st5 + st2·st4 + st1·st5)`
1. `st2' - (st2·st3 + st1·st4 + st0·st5 + st2·st5)`
1. `st3' - st6`
1. `st4' - st7`
1. `st5' - st8`
1. `st6' - st9`
1. `st7' - st10`
1. `st8' - st11`
1. `st9' - st12`
1. `st10' - st13`
1. `st11' - st14`
1. `st12' - st15`
1. `op_stack_pointer' - op_stack_pointer + 3`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍊 - 🍉·op_stack_pointer' - 🫒·st15')`<br />
   `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 1) - 🫒·st14')`<br/>
   `·(🪤 - 🍋·clk - 🍊 - 🍉·(op_stack_pointer' + 2) - 🫒·st13')`

## Instruction `x_invert`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The coefficient of x^0 of multiplying X-Field element on top of the current stack and on top of the next stack is 1.
1. The coefficient of x^1 of multiplying X-Field element on top of the current stack and on top of the next stack is 0.
1. The coefficient of x^2 of multiplying X-Field element on top of the current stack and on top of the next stack is 0.

### Polynomials

1. `st0·st0' - st2·st1' - st1·st2' - 1`
1. `st1·st0' + st0·st1' - st2·st2' + st2·st1' + st1·st2'`
1. `st2·st0' + st1·st1' + st0·st2' + st2·st2'`

## Instruction `xb_mul`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. The result of multiplying the top of the stack with the X-Field element's coefficient for x^0 is moved into `st0`.
1. The result of multiplying the top of the stack with the X-Field element's coefficient for x^1 is moved into `st1`.
1. The result of multiplying the top of the stack with the X-Field element's coefficient for x^2 is moved into `st2`.
1. `st4` is moved into `st3`.
1. `st5` is moved into `st4`.
1. `st6` is moved into `st5`.
1. `st7` is moved into `st6`.
1. `st8` is moved into `st7`.
1. `st9` is moved into `st8`.
1. `st10` is moved into `st9`.
1. `st11` is moved into `st10`.
1. `st12` is moved into `st11`.
1. `st13` is moved into `st12`.
1. `st14` is moved into `st13`.
1. `st15` is moved into `st14`.
1. The op stack pointer shrinks by 3.
1. The running product with the Op Stack Table accumulates next row's `st15`.

### Polynomials

1. `st0' - st0·st1`
1. `st1' - st0·st2`
1. `st2' - st0·st3`
1. `st3' - st4`
1. `st4' - st5`
1. `st5' - stt`
1. `st6' - st7`
1. `st7' - st8`
1. `st8' - st9`
1. `st9' - st10`
1. `st10' - st11`
1. `st11' - st12`
1. `st12' - st13`
1. `st13' - st14`
1. `st14' - st15`
1. `op_stack_pointer' - op_stack_pointer + 1`
1. `RunningProductOpStackTable' - RunningProductOpStackTable·(🪤 - 🍋·clk - 🍊 - 🍉·op_stack_pointer' - 🫒·st15')`

## Instruction `read_io` + `n`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. If `n` is 1, the running evaluation for standard input accumulates next row's `st0`<br />
    else if `n` is 2, the running evaluation for standard input accumulates next row's `st0` and `st1`<br />
    else if `n` is 3, the running evaluation for standard input accumulates next row's `st0` through `st2`<br />
    else if `n` is 4, the running evaluation for standard input accumulates next row's `st0` through `st3`<br />
    else if `n` is 5, the running evaluation for standard input accumulates next row's `st0` through `st4`.
1. The running evaluation for the obligation stream remains unchanged.

### Polynomials

1. `ind_1(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardInput' - 🛏·RunningEvaluationStandardInput - st0')`<br />
    `+ ind_2(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardInput' - 🛏·(🛏·RunningEvaluationStandardInput - st0') - st1')`<br />
    `+ ind_3(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardInput' - 🛏·(🛏·(🛏·RunningEvaluationStandardInput - st0') - st1') - st2')`<br />
    `+ ind_4(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardInput' - 🛏·(🛏·(🛏·(🛏·RunningEvaluationStandardInput - st0') - st1') - st2') - st3')`<br />
    `+ ind_5(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardInput' - 🛏·(🛏·(🛏·(🛏·(🛏·RunningEvaluationStandardInput - st0') - st1') - st2') - st3') - st4')`
1. `ObligationStreamEvalArg' - ObligationStreamEvalArg`

## Instruction `write_io` + `n`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. If `n` is 1, the running evaluation for standard output accumulates `st0`<br />
    else if `n` is 2, the running evaluation for standard output accumulates `st0` and `st1`<br />
    else if `n` is 3, the running evaluation for standard output accumulates `st0` through `st2`<br />
    else if `n` is 4, the running evaluation for standard output accumulates `st0` through `st3`<br />
    else if `n` is 5, the running evaluation for standard output accumulates `st0` through `st4`.
1. The running evaluation for the obligation stream remains unchanged.

### Polynomials

1. `ind_1(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardOutput' - 🧯·RunningEvaluationStandardOutput - st0)`<br />
    `+ ind_2(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardOutput' - 🧯·(🧯·RunningEvaluationStandardOutput - st0) - st1)`<br />
    `+ ind_3(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardOutput' - 🧯·(🧯·(🧯·RunningEvaluationStandardOutput - st0) - st1) - st2)`<br />
    `+ ind_4(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardOutput' - 🧯·(🧯·(🧯·(🧯·RunningEvaluationStandardOutput - st0) - st1) - st2) - st3)`<br />
    `+ ind_5(hv3, hv2, hv1, hv0)·(RunningEvaluationStandardOutput' - 🧯·(🧯·(🧯·(🧯·(🧯·RunningEvaluationStandardOutput - st0) - st1) - st2) - st3) - st4)`
1. `ObligationStreamEvalArg' - ObligationStreamEvalArg`

## Instruction `write_pcs` + `n`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Instructions `read_io` and `write_io` keep the running evaluation for the obligation stream unchanged; this instruction keeps those for standard input and output unchanged.

### Description

1. If `n` is 1, the running evaluation for the obligation stream accumulates `st0`<br />
    else if `n` is 2, the running evaluation for the obligation stream accumulates `st0` and `st1`<br />
    else if `n` is 3, the running evaluation for the obligation stream accumulates `st0` through `st2`<br />
    else if `n` is 4, the running evaluation for the obligation stream accumulates `st0` through `st3`<br />
    else if `n` is 5, the running evaluation for the obligation stream accumulates `st0` through `st4`.
1. The running evaluation for standard input remains unchanged.
1. The running evaluation for standard output remains unchanged.

### Polynomials

1. `ind_1(hv3, hv2, hv1, hv0)·(ObligationStreamEvalArg' - 📜·ObligationStreamEvalArg - st0)`<br />
    `+ ind_2(hv3, hv2, hv1, hv0)·(ObligationStreamEvalArg' - 📜·(📜·ObligationStreamEvalArg - st0) - st1)`<br />
    `+ ind_3(hv3, hv2, hv1, hv0)·(ObligationStreamEvalArg' - 📜·(📜·(📜·ObligationStreamEvalArg - st0) - st1) - st2)`<br />
    `+ ind_4(hv3, hv2, hv1, hv0)·(ObligationStreamEvalArg' - 📜·(📜·(📜·(📜·ObligationStreamEvalArg - st0) - st1) - st2) - st3)`<br />
    `+ ind_5(hv3, hv2, hv1, hv0)·(ObligationStreamEvalArg' - 📜·(📜·(📜·(📜·(📜·ObligationStreamEvalArg - st0) - st1) - st2) - st3) - st4)`
1. `RunningEvaluationStandardInput' - RunningEvaluationStandardInput`
1. `RunningEvaluationStandardOutput' - RunningEvaluationStandardOutput`

## Instruction `merkle_step`

Recall that in a Merkle tree, the indices of left (respectively right) leaves have 0 (respectively 1) as their least significant bit.
This motivates the use of a helper variable to hold that least significant bit.

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
The [Lookup Argument with the Hash Table](processor-table.md#the-lookup-argument-with-the-hash-table), also used for instruction `hash`, guarantees correct transition of the top of the stack.

### Description

1. Helper variable `hv5` is either 0 or 1.
1. `st5` is shifted by 1 bit to the right. In other words, twice `st5` in the next row plus `hv5` equals `st5` in the current row.

### Helper variable definitions for `merkle_step`

1. `hv0` through `hv4` hold the sibling digest of the node indicated by `st5`, as read from the interface for non-deterministic input.
1. `hv5` holds the result of `st5 % 2`, the Merkle tree node index's least significant bit, indicating whether it is a left or right node.

## Instruction `merkle_step_mem`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
The [Lookup Argument with the Hash Table](processor-table.md#the-lookup-argument-with-the-hash-table), also used for instruction `hash`, guarantees correct transition of the top of the stack.
See also [`merkle_step`](#instruction-merkle_step).

### Description

1. Stack element `st6` does not change.
1. Stack element `st7` is incremented by 5.
1. Helper variable `hv5` is either 0 or 1.
1. `st5` is shifted by 1 bit to the right. In other words, twice `st5` in the next row plus `hv5` equals `st5` in the current row.
1. The running product with the RAM Table accumulates `hv0` through `hv4` using the (appropriately adjusted) RAM pointer held in `st7`.

### Helper variable definitions for `merkle_step_mem`

1. `hv0` through `hv4` hold the sibling digest of the node indicated by `st5`, as read from RAM at the address held in `st7`.
1. `hv5` holds the result of `st5 % 2`, the Merkle tree node index's least significant bit, indicating whether it is a left or right node.

## Instruction `xx_dot_step`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. Store `(RAM[st0], RAM[st0+1], RAM[st0+2])` in `(hv0, hv1, hv2)`.
1. Store `(RAM[st1], RAM[st1+1], RAM[st1+2])` in `(hv3, hv4, hv5)`.
1. Add `(hv0 + hv1·x + hv2·x²) · (hv3 + hv4·x + hv5·x²)` into `(st2, st3, st4)`
1. Increase the pointers: `st0` and `st1` by 3 each.

## Instruction `xb_dot_step`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

1. Store `RAM[st0]` in `hv0`.
1. Store `(RAM[st1], RAM[st1+1], RAM[st1+2])` in `(hv1, hv2, hv3)`.
1. Add `hv0 · (hv1 + hv2·x + hv3·x²)` into `(st2, st3, st4)`
1. Increase the pointers: `st0` and `st1` by 1 and 3, respectively.

## Instruction `b_horner3`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

Throughout this section and the next, `z₁`, `z₂`, `z₃` and `acc` are the extension field elements
`(st4, st5, st6)`, `(st7, st8, st9)`, `(st10, st11, st12)` and `(st1, st2, st3)`, each written with
the coefficient of `x⁰` first, and `acc'` is `(st1', st2', st3')`.

### Description

1. Store `(RAM[st0], RAM[st0-1], RAM[st0-2])` in `(hv0, hv1, hv2)`.
1. `acc'` is `acc·z₃ + hv0·z₂ + hv1·z₁ + hv2`.
1. Decrease the pointer: `st0` by 3.

The instruction group `op_stack_remains_except_top_n` with `n = 4` leaves `st4` through `st15` and
the stack height unchanged.

### Soundness of the Horner step

This section proves (AIR1) and (AIR2) of section [Hypotheses on the Arithmetization](soundness.md#hypotheses-on-the-arithmetization) of the chapter on Soundness for `b_horner3`.

**(AIR2).** Let a main table satisfy the constraints, with the relation of every argument holding.
Constraint 1 is a factor of the Ram Table's permutation argument; since that relation holds, the
Ram Table contains a read of each of the three addresses `st0`, `st0-1` and `st0-2` at the clock
cycle of this row, returning `hv0`, `hv1` and `hv2`. By (AIR2) for the Ram Table, a read returns the
word last written to that address, or zero if there was no write, so `hv0`, `hv1` and `hv2` are the
words at those addresses. Constraints 2 and 3 then read off as the chapter
[Instructions](instructions.md) specifies the instruction, with `RAM[st0]` for `hv0`, `RAM[st0-1]`
for `hv1` and `RAM[st0-2]` for `hv2`. The group `op_stack_remains_except_top_n` leaves the rest of
the stack and its height unchanged, as the specification does. The group `step_1` advances the
instruction pointer by the instruction's size, which is 1, and leaves the jump stack unchanged; the
group `no_io` leaves the input and output arguments unchanged. The instruction reads no other state
and writes none, so the row records the step the specification describes.

**(AIR1).** The instruction adds no accumulator column. It contributes a factor to
`RamTablePermArg`, an accumulator the predecessor already has. Constraint 1 has the form
`RamTablePermArg · f - RamTablePermArg' = 0`, where `f` is the product of three terms, each a
challenge minus a compression of `clk`, the constant that marks a read, one of the three addresses,
and one of `hv0`, `hv1`, `hv2`. Every quantity in `f` is a main-table cell of this row or a
challenge, so `f` is determined, and the constraint determines `RamTablePermArg'` from
`RamTablePermArg`. The accumulator's first row and its padding rows are unchanged by this instruction. A program may
begin with `b_horner3`, so the initial constraints do apply to such a row, but the initial
constraint for `RamTablePermArg` does not mention a helper variable or a stack register that this
instruction writes, so the instruction does not alter it. A `b_horner3` row never precedes a
padding row: the padding branch of the transition constraints forces `ci` to be unchanged into
padding, and the terminal constraint `last_ci_is_halt` forces the last instruction to be `halt`.
Were it to precede one, the accumulator would still be determined, because the padding branch
applies `instruction_group_no_ram`.

**Free cells.** The helper variables `hv3` through `hv14` occur in no constraint of `b_horner3`,
so the prover may put anything in them; the VM writes zero. They are don't-care cells, but showing
it takes more than the absence of a constraint of this instruction, because two constraints
outside any instruction's own set read helper variables: the transition constraints
`running_evaluation_sponge_updates_correctly` and `log_derivative_hash_lookup_updates_correctly`,
which read `hv0` to `hv5` of the current row. Each is gated
by a selector that is a product of factors `ci - opcode` over the instructions it concerns, taken on
the current row, whose helper variables it reads. None of those opcodes is 96, so on a `b_horner3` row every
such selector is nonzero and the corresponding deselectors vanish, which leaves the accumulator
unchanged whatever `hv3` to `hv14` hold. This argument needs `ci_corresponds_to_ib0_thru_ib6` and the binarity of the
instruction bits, which pin `ci` to the opcode the bits encode. The predecessor's `xb_dot_step`
leaves `hv4` through `hv14` free in the same way. The instruction adds no other free cell: `hv0`, `hv1`
and `hv2` are fixed by the Ram Table's argument, `st0'` by constraint 3, and `(st1', st2', st3')` by
constraint 2.

## Instruction `x_horner3`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.

### Description

Let `c₀`, `c₁` and `c₂` be the extension field elements `(hv2, hv1, hv0)`, `(hv5, hv4, hv3)` and
`(st15', st14', st13')`, each written with the coefficient of `x⁰` first.

1. Store `(RAM[st0], RAM[st0-1], …, RAM[st0-5])` in `(hv0, hv1, …, hv5)` and
   `(RAM[st0-6], RAM[st0-7], RAM[st0-8])` in `(st13', st14', st15')`.
1. `acc'` is `acc·z₃ + c₀·z₂ + c₁·z₁ + c₂`.
1. Decrease the pointer: `st0` by 9.
1. `st4` through `st12` do not change.

### Soundness of the Horner step

This section proves (AIR1) and (AIR2) of section [Hypotheses on the Arithmetization](soundness.md#hypotheses-on-the-arithmetization) of the chapter on Soundness for `x_horner3`.

**(AIR2).** The argument is that of `b_horner3`, with nine addresses in place of three. Constraint 1
is a factor of the Ram Table's permutation argument with nine terms, so the Ram Table contains a
read of each of `st0` down to `st0-8` at this clock cycle, returning `hv0` to `hv5` and the next
row's `st13`, `st14`, `st15`. Three of the nine words are witnessed on the next row's stack rather
than in a helper variable; the permutation argument binds all nine the same way, so which cell holds
a word does not affect the argument. Constraints 2 and 3 then read off as the chapter
[Instructions](instructions.md) specifies the instruction. Constraint 4 and the instruction group
`keep_op_stack_height` leave `st4` through `st12` and the stack height unchanged, which is what the
specification states; `st13`, `st14` and `st15` change, and the specification says so. As for
`b_horner3`, the groups `step_1` and `no_io` advance the instruction pointer by one and leave the
jump stack, the input and the output unchanged.

**(AIR1).** As for `b_horner3`, with a product of nine terms. Three of those terms compress a cell
of the next row, `st13'`, `st14'` or `st15'`, which a transition constraint may read. Every quantity
in the factor is therefore a cell of one of the two rows or a challenge, so the factor is determined
and the constraint determines `RamTablePermArg'` from `RamTablePermArg`.

**Free cells.** The helper variables `hv6` through `hv14` occur in no constraint of `x_horner3`; they
are don't-care cells by the argument for `b_horner3`. The instruction adds no other free cell.
The helper variables `hv0` through `hv5` are fixed by the Ram Table's argument, as are `st13'`,
`st14'` and `st15'`; `st0'` is fixed by constraint 3 and
`(st1', st2', st3')` by constraint 2. The cells `st13`, `st14`, `st15` of the *current* row are
whatever the program left there, which the instruction overwrites; they are the program's cells, not
cells this instruction leaves open.

## Instruction `x_absorb_horner3`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Beyond that, correct transition of the Sponge state is guaranteed by the [Hash Table](hash-table.md):
transition constraint 7 of the [Processor Table](processor-table.md#transition-constraints) sends
`st0` through `st9` to it with the opcode of `sponge_absorb`, as for instruction `sponge_absorb`.

In this section and in section [Instruction `b_absorb_horner10`](#instruction-b_absorb_horner10),
`α`, `acc`, `α'` and `acc'` are the extension field elements
`(st13, st14, st15)`, `(st10, st11, st12)`, `(st13', st14', st15')` and `(st10', st11', st12')`, and
`h₀` and `h₁` are `(hv0, hv1, hv2)` and `(hv3, hv4, hv5)`, each written with the coefficient of `x⁰`
first. Each constraint below is an equation of extension field elements and stands for three
polynomials, one per coefficient.

### Description

Let `c₀`, `c₁` and `c₂` be the extension field elements `(st0, st1, st2)`, `(st3, st4, st5)` and
`(st6, st7, st8)`, each written with the coefficient of `x⁰` first.

1. `h₀` is `α·α`.
1. `h₁` is `h₀·α`.
1. `α'` is `α`.
1. `acc'` is `acc·h₁ + c₀·h₀ + c₁·α + c₂`.

The helper variables hold `α²` and `α³`, so that every polynomial has degree at most 2 in the cells
of the two rows, before the multiplication by the instruction's deselector. The instruction group `keep_op_stack_height` and constraints 3 and 4 determine the stack
height and `st10'` through `st15'`. No constraint mentions `st0'` through `st9'`, which hold the ten
elements of secret input, or `hv6` through `hv14`.

### Soundness of `x_absorb_horner3`

This section proves (AIR1) and (AIR2) of section [Hypotheses on the Arithmetization](soundness.md#hypotheses-on-the-arithmetization) of the chapter on Soundness for `x_absorb_horner3`.

**(AIR2).** Let a main table satisfy the constraints, with the relation of every argument holding.
Constraints 1 and 2 give `h₀ = α²` and `h₁ = α³`. Constraint 4 then reads
`acc' = acc·α³ + c₀·α² + c₁·α + c₂`, the accumulator that the chapter
[Instructions](instructions.md#x_absorb_horner3) specifies, and constraint 3 keeps `α`. The group
`keep_op_stack_height` keeps the op stack pointer and the running product with the Op Stack Table,
so no element moves between the stack registers and op stack underflow memory. Together with
constraints 3 and 4, this leaves the stack as the specification states, except for `st0'` through
`st9'`. The specification sets those to the next ten elements of secret input; the AIR does not bind
secret input, as for `divine`, so no constraint fixes them (see the free cells below). Processor Table
transition constraint 7 absorbs the opcode of `sponge_absorb` and `st0` through `st9` into
`RunningEvaluationSponge`. Since the relation of the Evaluation Argument with the Hash Table holds,
the Hash Table records an absorption of `st0` through `st9`, the record that `sponge_absorb` with the
same ten elements produces, so the Sponge state changes as for `sponge_absorb`. The groups `step_1`,
`no_ram` and `no_io` advance the instruction pointer by one and leave the jump stack, RAM, the input
and the output unchanged.

The AIR rejects an `x_absorb_horner3` on an uninitialized Sponge, on which the VM crashes. In the
Hash Table, the rows in mode `sponge` follow the rows in mode `program_hashing`, by Hash Table
initial constraint 1 and transition constraints 9 to 11, and Hash Table
transition constraint 6 makes the first of them a `sponge_init`, whose `round_no` is 0 by Hash Table
consistency constraint 5. Hash Table transition constraint 16 accumulates into
`RunningEvaluationSponge` only rows with `round_no` 0 whose `CI` is not `hash`, which by Hash Table
consistency constraint 2 are rows in mode `sponge`. The Evaluation Argument preserves the order of
its entries. So if the Processor Table sends any entry, its first entry is a `sponge_init`. An
`x_absorb_horner3` sends one, so it comes after a `sponge_init`.

The row is not followed by a padding row, so the constraints above apply to it. As for `b_horner3`,
the padding branch of the transition constraints keeps `ci` unchanged into padding, padding rows are
followed only by padding rows, and the terminal constraint `last_ci_is_halt` requires the last row's
`ci` to be the opcode of `halt`, 0, not 112.

**(AIR1).** The instruction adds no accumulator column. It changes the update of
`RunningEvaluationSponge`, Processor Table transition constraint 7, in two places. The product of
factors `ci - opcode` that selects the unchanged accumulator gains the factors `ci - 112` and
`ci - 120`. The sum of the deselectors of `x_absorb_horner3` and `b_absorb_horner10` multiplies the
update `RunningEvaluationSponge' - 🧽·RunningEvaluationSponge - 🧅·opcode(sponge_absorb) - 🧄₀·st0 - … - 🧄₉·st9`.
On a row whose `ci` is 112 or 120, the product is 0, the sum of the two deselectors is 1, and every
other deselector in the constraint is 0, so the constraint determines `RunningEvaluationSponge'`
from the current row and the challenges. On a row with any other `ci`, both new deselectors are 0
and both new factors are nonzero, so the constraint reads as before. The initial constraint of
`RunningEvaluationSponge` is unchanged. Padding rows hold `halt`, so the constraint keeps the
accumulator into and within them, as before.

**Free cells.** The cells `st0'` through `st9'` are free: no constraint and no argument fixes them.
This is intended. They hold secret input, which is not part of the claim, as do the elements that
`divine` pushes. A later `x_absorb_horner3` or `b_absorb_horner10` that absorbs them binds them to
the Sponge state from then on. The helper variables `hv6` through `hv14` occur in no constraint of
`x_absorb_horner3`. No constraint outside an instruction's own set reads them either: the Processor
Table's constraints `running_evaluation_sponge_updates_correctly` and
`log_derivative_hash_lookup_updates_correctly` read only `hv0` through `hv5`. So they are don't-care
cells, and the VM writes zero. The argument for `b_horner3` does not carry over, because 112 is one
of the opcodes that the Sponge constraint selects. The helper variables `hv0` through `hv5` are
fixed by constraints 1 and 2, and `st10'` through `st15'` by constraints 3 and 4.

## Instruction `b_absorb_horner10`

In addition to its [instruction groups](instruction-groups.md), this instruction has the following constraints.
Beyond that, correct transition of the Sponge state is guaranteed by the [Hash Table](hash-table.md),
as for [`x_absorb_horner3`](#instruction-x_absorb_horner3).

The symbols `α`, `acc`, `α'`, `acc'`, `h₀` and `h₁` are those of `x_absorb_horner3`, and `a₁`, `a₂`
and `a₃` are the extension field elements `(hv6, hv7, hv8)`, `(hv9, hv10, hv11)` and
`(hv12, hv13, hv14)`, each written with the coefficient of `x⁰` first. A product of a base field
element `stj` with an extension field element multiplies each of its coefficients by `stj`; a sum of
the two adds `stj` to its coefficient of `x⁰`.

### Description

1. `h₀` is `α·α`.
1. `h₁` is `h₀·α`.
1. `a₁` is `acc·h₁ + st0·h₀ + st1·α + st2`.
1. `a₂` is `a₁·h₁ + st3·h₀ + st4·α + st5`.
1. `a₃` is `a₂·h₁ + st6·h₀ + st7·α + st8`.
1. `α'` is `α`.
1. `acc'` is `a₃·α + st9`.

The helper variables hold `α²`, `α³`, and the accumulator after three, six and nine of the ten
Horner steps, so that every polynomial has degree at most 2 in the cells of the two rows, before
the multiplication by the instruction's deselector. The instruction
group `keep_op_stack_height` and constraints 6 and 7 determine the stack height and `st10'` through
`st15'`. No constraint mentions `st0'` through `st9'`, which hold the ten elements of secret input.

### Soundness of `b_absorb_horner10`

This section proves (AIR1) and (AIR2) of section [Hypotheses on the Arithmetization](soundness.md#hypotheses-on-the-arithmetization) of the chapter on Soundness for `b_absorb_horner10`.

**(AIR2).** Let a main table satisfy the constraints, with the relation of every argument holding.
Constraints 1 and 2 give `h₀ = α²` and `h₁ = α³`. Constraint 3 then gives
`a₁ = acc·α³ + st0·α² + st1·α + st2`, and constraints 4 and 5 give, in the same way,
`a₃ = acc·α⁹ + st0·α⁸ + st1·α⁷ + … + st7·α + st8`. Constraint 7 then reads
`acc' = acc·α¹⁰ + st0·α⁹ + st1·α⁸ + … + st8·α + st9`, the accumulator that the chapter
[Instructions](instructions.md#b_absorb_horner10) specifies, and constraint 6 keeps `α`. The rest of
the argument is that of `x_absorb_horner3`, including the rejection of an uninitialized Sponge and
the absence of a padding row after the row, with the opcode 120 in place of 112.

**(AIR1).** As for `x_absorb_horner3`: the change to `RunningEvaluationSponge` covers both
instructions, and its update for `ci` = 120 is the one for `ci` = 112.

**Free cells.** The cells `st0'` through `st9'` are free, as for `x_absorb_horner3`. The instruction
adds no other free cell: constraints 1 to 5 fix all fifteen helper variables, and constraints 6 and
7 fix `st10'` through `st15'`.
