# Obligation Soundness

This page extends the [knowledge error](soundness.md#round-by-round-soundness)
of Triton VM's [interactive oracle proof](soundness.md#the-interactive-oracle-proof)
(IOP) to claims with obligations. The verifier of the obligation rounds is
`ObligationPlan::verify` in `triton-vm/src/stark/obligations.rs`, together with
the term of the obligations in the check `CombinationCodewordMismatch` of
`Verifier::verify`. A claim without obligations has no obligation round, and for
it the chapters [Soundness](soundness.md) and
[STIR Soundness](stir-soundness.md) apply unchanged.

This page bounds the error when the low-degree test is STIR, the default. The
implemented FRI verifier tests a larger code than $\mathsf{RS}[D, d_y]$, as the
chapter on [FRI Soundness](fri-soundness.md) explains, and the argument of
section [Batch](#batch) does not carry over to it. So, if `Stark::ldt_choice`
selects FRI, prover and verifier treat every obligation as unsupported.

This page uses the notation of the chapter on [STIR Soundness](stir-soundness.md):
$\mathsf{RS}[L, d]$, the operators $\mathrm{Quotient}$ and $\mathrm{DegCor}$ of
the STIR paper, and the error $\mathrm{err}^\star$. The code that STIR tests is
$\mathsf{RS}[D, d_y] = \mathsf{RS}[L_0, d_0]$, with $d_y := \rho \vert D \vert$,
at the radius $\delta := \delta_0$ of that chapter, with the parameter $\eta$ that
its section [Concrete Numbers](stir-soundness.md#concrete-numbers) chooses. Let
$\ell$ and $\varepsilon_\mathsf{fw}$ be the list size and the false witness
probability of the chapter on Soundness for this $\eta$. Lemma 4.13 of the
STIR paper, which this page applies on $D$, needs
$\delta < \min\{1 - B^\star(\rho), 1 - \rho - 1/\vert D \vert\}$. This page
requires $\eta > 2/\vert D \vert$, which the values of $\eta$ that the chapter on
STIR Soundness chooses for its two trace lengths satisfy; for other trace
lengths, the bounds of this page hold if $\eta$ does. Then the condition holds.
In the proven regime, $\delta \leqslant 1 - \sqrt{\rho_-} - \eta$, with
$\rho_- = \rho - 1/\vert D \vert$ of the chapter on Soundness, and
$\sqrt{\rho} - \sqrt{\rho_-} = (1/\vert D \vert)/(\sqrt{\rho} + \sqrt{\rho_-}) < 2/\vert D \vert$,
since $\sqrt{\rho} + \sqrt{\rho_-} > 1/2$. So
$\delta < 1 - \sqrt{\rho} = 1/2 < 3/4 - 1/\vert D \vert$. In the conjectured
regime, $\delta = 1 - \rho - \eta < 1 - \rho - 1/\vert D \vert$. For this code,
$\mathrm{err}^\star(d_y, \rho, \delta, m) = (m - 1) \, \varepsilon_\mathsf{fw}$.

The bounds of this page use the assumption on curves of the chapter on STIR
Soundness, in its first form, also for the codes $\mathsf{RS}[D, d - m]$ of the
direct obligations and $\mathsf{RS}[L, B]$ of the obligation rounds below. For
these codes, $\mathrm{err}^\star$ uses the bound on the exceptional challenges of a line
of section [The Proximity Parameters](soundness.md#the-proximity-parameters) of
the chapter on Soundness, with the length and rate of the code, and with $\eta$
adjusted to the radius as in section
[The Proximity Parameters](fri-soundness.md#the-proximity-parameters) of the
chapter on FRI Soundness.

## Obligations

An *obligation* is a tuple
$\mathsf{C} = (\mathsf{root}, o, \log_2 \vert L \vert, d, c, (x_i)_{i < m}, (v_{i,l})_{i < m, l < c})$
of a Merkle root, the offset and length of a domain
$L = o \cdot \langle \omega_L \rangle$, a degree bound $d$, a width $c$, $m$
points $x_i \in \mathbb{E}$, and a value $v_{i,l} \in \mathbb{E}$ for each point
and each $l < c$. The obligations of a claim are part of the claim. The
functions of $\mathsf{C}$ are the functions
$u_0, \ldots, u_{c-1} \colon L \to \mathbb{E}$ such that leaf $r$ of the
Merkle tree with root $\mathsf{root}$ is the hash of the row
$(u_0(w), \ldots, u_{c-1}(w))$ at $w = o \cdot \omega_L^r$, its words laid out
as those of a row of the auxiliary table. The IOP treats the
$u_l$ as oracles that are fixed with the claim, before the first challenge. In
the non-interactive proof, the verifier absorbs the claim, obligations
included, into the Fiat-Shamir sponge before it squeezes the first challenge,
and the root binds the $u_l$ as the roots of the tables bind theirs, by section
[From IOP to Non-Interactive Proof](soundness.md#from-iop-to-non-interactive-proof).
Unlike those roots, the prover chooses the roots of the obligations together
with the claim. No theorem that section cites covers such roots, so this step is
a sketch: the claim counts as part of the prover's first message, and the
extractor of the compiled proof reads the row at every position whose leaf it
finds among the prover's queries to the hash function below the root, together
with the row hashed there, and sets the other rows to 0. A prover that opens one
of those other positions inverts the hash function. This extractor fails for a root
that is a constant of the program: the prover can copy that tree's
authentication paths without querying the hash function. The claim holds only
the program's digest, so the rule below is for a statement about one fixed
program, such as a recursive verifier, which a consumer of the claim knows and
whose digest it compares with the claim's. Then the extractor is given that
program. A constant root of the program is *computable from the program* if
the program fixes, as constants, every input of a deterministic computation of
the rows of a tree whose Merkle root is that constant, as a program that verifies a PLONK proof fixes the
preprocessed polynomials of the circuit, and the sizes and parameters that
determine their codewords, and holds the root of their tree (tasm-lib's
`verifier::plonk`). For such a root, the extractor
computes the rows from the program and sets every row to the row that the tree
hashes at that position. The $2 \vert L \vert - 1$ hash evaluations of each
such tree count in $Q$ of the bound of section
[From IOP to Non-Interactive Proof](soundness.md#from-iop-to-non-interactive-proof),
in both of its terms: $Q$ there is the prover's evaluations plus those of these
trees. At most $2^{16}$ trees on at most $2^{31}$ points each, the largest
values that `MAX_NUM_OBLIGATIONS` and `MAX_LOG2_DOMAIN_LENGTH` allow, add fewer
than $2^{48}$ evaluations, which changes the bound by less than $2^{-14}$ bits for a prover
that makes $2^{64}$, the example of that section. A prover that opens
another row at a position then finds a collision of the hash function. For a
constant root whose rows are not computable from the program, this chapter
gives no extractor, and its theorems do not cover obligations with such a
root.

Words $w_0, \ldots, w_{c-1}$ on $L$ are *jointly $\delta'$-close* to
$\mathsf{RS}[L, d']$ if there is a set of at least $(1 - \delta') \vert L \vert$
points of $L$ and, for each $l$, a polynomial of degree less than $d'$ that
agrees with $w_l$ on all of them; otherwise they are *jointly $\delta'$-far*.
For $c = 1$, this is $\delta'$-close. The assumption on curves states that, for
words that are jointly $\delta'$-far, $\sum_l \tau^l w_l$ is $\delta'$-close
with probability at most $\mathrm{err}^\star(d', d'/\vert L \vert, \delta', c)$
over a uniformly random $\tau \in \mathbb{E}$.

The obligation *holds at radius $\delta'$* if there are polynomials
$P_0, \ldots, P_{c-1}$ of degree less than $d$ with $P_l(x_i) = v_{i,l}$ for
all $i$ and $l$, and a set of at least $(1 - \delta') \vert L \vert$ points of
$L$ on which $u_l$ agrees with $P_l$ for every $l$. Such a tuple
$(P_l)_l$ is a *witness* of the obligation.

An obligation is *well formed* if $\log_2 \vert L \vert \leqslant 31$, so that
$\omega_L \in \mathbb{F}$ exists, $o \in \mathbb{F}$ is not 0,
$d \leqslant \vert L \vert / 2$, $1 \leqslant m \leqslant d - 2$, $c \geqslant 1$, there
are $c \cdot m$ values, and the points $x_i$ are distinct and lie outside $L$.
The bound $m \leqslant d - 2$ makes $\mathsf{RS}[L, d - m]$ more than the code
of constants, for which the bound on the exceptional challenges of a line that
$\mathrm{err}^\star$ uses is not defined. The verifier rejects a claim with an
obligation that is not well formed. It checks every condition but the
distinctness of the points in the plan, obligation by obligation, and the
distinctness where it computes the obligation's quotients: in the direct batch,
or in the obligation round after the rows. The recursive verifier finds
repeated points only there, in the barycentric weights, which take quadratic
time. For a
well-formed obligation, let $A_l$ be the polynomial of degree less than $m$
with $A_l(x_i) = v_{i,l}$, let $Z := \prod_i (X - x_i)$, and let

$$ q_l := \mathrm{Quotient}(u_l, \{x_i\}, A_l) = \frac{u_l - A_l}{Z} \colon L \to \mathbb{E} $$

be the *quotient words* of the obligation.

**Lemma (quotient).** A well-formed obligation holds at radius $\delta'$ if and
only if $q_0, \ldots, q_{c-1}$ are jointly $\delta'$-close to
$\mathsf{RS}[L, d - m]$.

*Proof.* $Z$ has no root in $L$, so each $q_l$ is defined. If $P_l$ is a
polynomial of degree less than $d$ with $P_l(x_i) = v_{i,l}$, then $P_l - A_l$
vanishes at every $x_i$, so $Q_l := (P_l - A_l)/Z$ is a polynomial of degree
less than $d - m$. Conversely, for a polynomial $Q_l$ of degree less than
$d - m$, $P_l := A_l + Z Q_l$ has degree less than $d$ and takes the values
$v_{i,l}$. In both directions, $u_l(w) = P_l(w)$ if and only if
$q_l(w) = Q_l(w)$, for every $w \in L$, since $Z(w) \neq 0$. So, for each $l$,
the agreement sets are equal, and a set on which all $u_l$ agree with their
$P_l$ is one on which all $q_l$ agree with their $Q_l$. ∎

The same argument applies to every quotient on this page whose points lie
outside the domain.

For $o' \in \mathbb{F} \setminus \{0\}$, the obligation *relabeled to $o'$*
has the domain $L' := o' \langle \omega_L \rangle$, the points
$x'_i := \kappa x_i$ with $\kappa := o'/o$, and otherwise the same root, degree
bound, width and values. It reads the committed words as words
$u'_l \colon L' \to \mathbb{E}$ with $u'_l(o' \omega_L^k) := u_l(o \omega_L^k)$.

**Lemma (relabeling).** An obligation holds at radius $\delta'$ if and only if
the obligation relabeled to $o'$ does, and it is well formed if and only if the
relabeled obligation is.

*Proof.* $P \mapsto P'$ with $P'(X) := P(X / \kappa)$ is a bijection of the
polynomials of degree less than $d$ onto themselves. $u'_l$ agrees with $P'_l$ at
$o' \omega_L^k$ if and only if $u_l$ agrees with $P_l$ at $o \omega_L^k$, and
$P'_l(x'_i) = P_l(x_i)$. So the witnesses of the two obligations correspond,
with the same agreement sets of indices. Multiplication by $\kappa$ maps $L$ onto
$L'$ and keeps distinct points distinct, so $x_i \notin L$ if and only if
$x'_i \notin L'$. ∎

The verifier decides every obligation relabeled: a direct one to $o_D$, so that
its domain is $D$, and every other one to $1$. The rest of this page writes
$L$, $x_i$ and $u_l$ for the relabeled domain, points and words. The relabeled
domain $\langle \omega_L \rangle$ of an obligation that is not direct is
disjoint from $D = o_D \langle \omega_D \rangle$: the two are cosets of
subgroups of order a power of 2, one of which contains the other, so they meet
only if $o_D^{2^k} = 1$ for $2^k = \max(\vert L \vert, \vert D \vert)$,
and $o_D = 7$ generates $\mathbb{F}^\times$, whose order $2^{32}(2^{32} - 1)$
does not divide $2^k \leqslant 2^{31}$.

## The Relation

A claim with obligations $\mathsf{C}_1, \ldots, \mathsf{C}_n$ is *true at radii*
$(\delta_j)_j$ if it is true in the sense of the chapter on Soundness, so that
the program writes the obligations, and every $\mathsf{C}_j$ holds at radius
$\delta_j$. The radii, and which obligations are direct, depend on the padded
height $N$, which the prover chooses (chapter on Soundness), through $D$ and
$\delta$; the relation is the one for the $N$ of the proof. A consumer of an
obligation may rely only on the largest radius it gets over the $N$ that the
verifier accepts. A witness of the claim is a witness in the sense of that chapter
together with a witness of each obligation.

An obligation is *direct* if $\vert L \vert = \vert D \vert$ and
$d - m \leqslant d_y$, whatever its offset. Let $J_D$ be the
set of the indices of the direct obligations, $n_D := \vert J_D \vert$, and
$J_R$ the set of the others. Each direct obligation gets the radius
$\delta_j := \delta$. Its code $\mathsf{RS}[D, d_j - m_j]$ has rate
$\rho'_j := (d_j - m_j) / \vert D \vert \leqslant \rho$, so the radius
conditions of the assumption on curves, which hold for $\rho$, hold for it.

For $j \in J_R$, let $B_j := d_j - m_j$ and $\rho_j := B_j / \vert L_j \vert$.
Its radius $\delta_j$ is any value with $\delta_j > 0$ and
$\delta_j < \min\{1 - \rho_j - 1/\vert L_j \vert, 1 - B^\star(\rho_j)\}$,
the condition of the STIR paper, Lemma 5.4, and, in the conjectured regime,
$\delta_j \leqslant r_\mathsf{E}(\rho_j)$, as in the chapter on STIR Soundness.
The bounds below hold for every such choice. A larger radius makes a weaker
statement; it lowers the query term $(1 - \delta_j)^t$ but raises the terms
$\mathrm{err}^\star$. Above the unique-decoding radius, an
obligation can have several witnesses.

## The Obligation Rounds

After round 4 of the chapter on Soundness, that is, after the challenges
$\mu, \nu, \gamma$, the IOP continues as follows.

1. **Direct batch**, if $n_D > 0$. The verifier samples
   $\theta_0, \psi_0, \tau_0 \in \mathbb{E}$. For $j \in J_D$, let
   $Q_j := \sum_l \tau_0^l q_{j,l}$, and let $j_1 < \ldots < j_{n_D}$ be the
   elements of $J_D$. The word
   $$ h_0 := \sum_{a = 1}^{n_D} \theta_0^a \, \mathrm{DegCor}(d_y, \psi_0, Q_{j_a}, d_{j_a} - m_{j_a}) $$
   on $D$ has degree less than $d_y$ if all direct obligations hold exactly.
   No word is committed for $h_0$.
2. **Obligation round of obligation $j$**, for each $j \in J_R$ in increasing
   order. Write $L = L_j$, $B = B_j$, $c = c_j$, and $q_l = q_{j,l}$.
   1. The verifier samples $\tau \in \mathbb{E}$. Let
      $f := \sum_l \tau^l q_l$ on $L$.
   2. The prover commits to a word $g$ on $D$. The honest $g$ is the
      evaluation of $\hat{f}$, of degree less than $B$, where $\hat{f}$ is the
      polynomial behind $f$.
   3. The verifier samples $\mathsf{s}$ out-of-domain points
      $r_1, \ldots, r_\mathsf{s} \in \mathbb{E}$, and the prover replies with
      the values $\beta_1, \ldots, \beta_\mathsf{s}$ claimed for $g$ there.
   4. The verifier samples $t$ indices into $L$, uniformly and independently.
      For each distinct queried point $w \in L$, it reads the row
      $(u_l(w))_l$, authenticated against the obligation's root, and computes
      $f(w)$ from it. Then it samples $\psi' \in \mathbb{E}$. The rows are not
      absorbed into the Fiat-Shamir sponge, so the queries and $\psi'$ form one
      verifier message.
   5. Let $G$ be the set of the out-of-domain points and the queried points,
      and $\mathsf{Ans}$ the map from each to its claimed or computed value.
      The word of the round is
      $$ h := \mathrm{DegCor}(d_y, \psi', \mathrm{Quotient}(g, G, \mathsf{Ans}), B - \vert G \vert) $$
      on $D$.
3. **Batch.** The verifier samples $\xi \in \mathbb{E}$. Let
   $w_1, \ldots, w_W$ be the words $h_0$, if $n_D > 0$, and $h$ of each
   obligation round, in this order. The low-degree test runs on
   $$ y' := y + \sum_{b = 1}^{W} \xi^b w_b $$
   instead of $y$. At each first-round query $x \in D$, the verifier computes
   $y'(x)$ from the opened rows of the three tables and from the rows at $x$ of
   every direct obligation and the values at $x$ of every word $g$, each
   authenticated against its root. The proof sends these after the rows of the
   three tables, first those of the direct obligations, in increasing order,
   then those of each $g$.

The numbers $t$ and $\mathsf{s}$ of an obligation round are those of
`Stark::obligation_num_queries` and `Stark::obligation_num_ood_points`. The
verifier rejects a claim with more than `MAX_NUM_OBLIGATIONS` $= 2^{16}$
obligations, a bound of the recursive verifier's memory, and it rejects an
obligation $j \in J_R$ unless these functions return numbers and all of the
following hold (`UnsupportedObligation`):

- $B \leqslant d_y$;
- $t \leqslant \vert L \vert$ and $t + \mathsf{s} < B$.

It also rejects an obligation, direct or not, whose proof items could exceed the
sizes that the recursive verifier reads: the bound `obligation_proof_len` on the
words of its items must be below `MAX_OBLIGATION_ITEM_LEN` $= 2^{22}$, and the
sum of the bounds of the obligations so far at most
`MAX_OBLIGATIONS_PROOF_LEN` $= 2^{25}$.

Relabeling makes $L$ disjoint from $D$, so every queried point lies outside
$D$. The first condition makes
$\mathsf{RS}[D, B]$ a subcode of $\mathsf{RS}[D, d_y]$, so that every word on
$D$ has at most $\ell$ codewords of $\mathsf{RS}[D, B]$ within distance
$\delta$, and it keeps the degree correction of $h$ non-negative. The condition
$t + \mathsf{s} < B$ keeps the degree bound $B - \vert G \vert$ of the quotient
positive. The analysis below does not use $t \leqslant \vert L \vert$.

## The State Function

The state function has one *component* for the claim without its obligations,
one for the direct obligations if $n_D > 0$, and one for each obligation in
$J_R$. Up to the challenge $\xi$, a partial transcript is not doomed if and only
if some earlier out-of-domain point of an obligation round is bad (see below),
or no component is doomed. Each component is defined as follows.

- **Claim without obligations.** The state function of section
  [Conditions](soundness.md#conditions) of the chapter on Soundness, up to round
  4. The obligation rounds do not change it.
- **Direct obligations.** Before $\theta_0, \psi_0, \tau_0$: not doomed if every
  direct obligation holds at radius $\delta$. After: not doomed if $h_0$ is
  $\delta$-close to $\mathsf{RS}[D, d_y]$.
- **Obligation $j \in J_R$.**
  - Before $\tau$: not doomed if $\mathsf{C}_j$ holds at radius $\delta_j$.
  - After $\tau$: not doomed if $f$ is $\delta_j$-close to
    $\mathsf{RS}[L, B]$.
  - After the out-of-domain points: not doomed if some out-of-domain point is
    *bad*, that is, lies in $D$ or in $L$, or equals another out-of-domain
    point of the round; or if the component was not doomed before them; or if
    two distinct codewords of $\mathsf{RS}[D, B]$ within distance $\delta$ of
    $g$ agree at every out-of-domain point.
  - After the queries and $\psi'$: not doomed if $h$ is $\delta$-close to
    $\mathsf{RS}[D, d_y]$.

After $\xi$, a partial transcript is not doomed if $y'$ agrees with
$\mathsf{RS}[D, d_y]$ on at least $(1 - \delta) \vert D \vert$ points and the
claimed values satisfy the quotient equation. From there on, the state function
is that of the chapter on STIR Soundness, with $y'$ in place of $y$.

Once an out-of-domain point of an obligation round is bad, the transcript is
not doomed in every later state, including those after $\xi$ and those of the
chapter on STIR Soundness. The conditions above and below are stated for
transcripts without a bad point, in which $G \cap D = \emptyset$, so that $h$
and $y'$ are defined on all of $D$. This counts a bad point as escaping doom,
as the chapter on STIR Soundness does; its probability is part of
$\varepsilon_{\mathsf{out},j}$.

If the claim has an obligation that is not well formed, or is rejected with
`UnsupportedObligation`, every partial transcript is doomed. These conditions
depend on the claim and on $\log_2 N$, which the prover sends before the first
challenge, and the verifier rejects every such transcript, so
the rest of this page assumes that every obligation is well formed and
supported.

Each condition depends only on the messages before its challenge and on the
challenge, so the prover's messages do not change the state. A false claim
starts doomed: either the component of the claim without obligations is doomed,
or some obligation does not hold, and its component is doomed.

Apart from a bad out-of-domain point, whose probability
$\varepsilon_{\mathsf{out},j}$ bounds whatever the state of the components, a
challenge of one component cannot lift the doom of another before $\xi$. So if
a challenge lifts the doom of the transcript otherwise, it lifts the doom of its
own component, and the error of each round below is the probability of that.

## Round-by-Round Errors

### Direct Batch

Let the component of the direct obligations be doomed before
$\theta_0, \psi_0, \tau_0$: for some $j \in J_D$, the words $q_{j,l}$ are
jointly $\delta$-far from $\mathsf{RS}[D, d_j - m_j]$, by the lemma on
quotients. Write
$g_a := \mathrm{DegCor}(d_y, \psi_0, Q_{j_a}, d_{j_a} - m_{j_a})$, so that
$h_0 = \theta_0 \sum_a \theta_0^{a-1} g_a$. If $h_0$ is $\delta$-close to
$\mathsf{RS}[D, d_y]$, one of four events occurs.

- $\theta_0 = 0$, with probability $1 / \vert \mathbb{E} \vert$.
- Some $g_a$ is $\delta$-far from $\mathsf{RS}[D, d_y]$, and
  $\sum_a \theta_0^{a-1} g_a$ is $\delta$-close. For all fixed $\psi_0$ and
  $\tau_0$, the probability over $\theta_0$ is at most
  $\mathrm{err}^\star(d_y, \rho, \delta, n_D)$, by the assumption on curves.
- Every $g_a$ is $\delta$-close, but some $Q_{j_a}$ is $\delta$-far from
  $\mathsf{RS}[D, d_{j_a} - m_{j_a}]$. For each $a$ and every fixed $\tau_0$,
  the probability over $\psi_0$ is at most
  $\mathrm{err}^\star(d_y, \rho, \delta, d_y - d_{j_a} + m_{j_a} + 1)$, by the
  STIR paper, Lemma 4.13.
- Every $Q_j$ is $\delta$-close to $\mathsf{RS}[D, d_j - m_j]$, but for some
  $j$ the words $q_{j,l}$ are jointly $\delta$-far. For each $j$, the
  probability over $\tau_0$ is at most
  $\mathrm{err}^\star(d_j - m_j, \rho'_j, \delta, c_j)$, by the assumption on
  curves.

So the error of the direct batch is at most

$$ \varepsilon_D := \frac{1}{\vert \mathbb{E} \vert} + \Bigl( n_D - 1 + \sum_{j \in J_D} (d_y - d_j + m_j) \Bigr) \varepsilon_\mathsf{fw} + \sum_{j \in J_D} \mathrm{err}^\star(d_j - m_j, \rho'_j, \delta, c_j) . $$

The last sum is 0 if every direct obligation has width 1.

### Obligation Rounds

Fix $j \in J_R$ and use the notation of its obligation round. An obligation
round is a full round of STIR with folding factor 1, from $f$ on $L$ to the
word $g$ on $D$; folding by 1 is the identity. The arguments below are those of
the chapter on STIR Soundness for full rounds $i \geqslant 2$, with
$f_{i-1} := f$ on $L_{i-1} := L$ and $v_i := g$ on $L_i := D$.

**Combination.** Let the component be doomed before $\tau$: the words $q_l$ are
jointly $\delta_j$-far from $\mathsf{RS}[L, B]$, by the lemma on quotients. Then
$f = \sum_l \tau^l q_l$ is $\delta_j$-close with probability at most

$$ \varepsilon_{\mathsf{comb},j} := \mathrm{err}^\star(B, \rho_j, \delta_j, c_j) , $$

by the assumption on curves. It is 0 for $c_j = 1$.

**Out-of-domain points.** The argument of section
[Out-of-Domain Rounds](stir-soundness.md#out-of-domain-rounds) of the chapter on
STIR Soundness applies, with the code $\mathsf{RS}[D, B]$, whose list size at
radius $\delta$ is at most $\ell$, and with the domains $D$ and $L$:

$$ \varepsilon_{\mathsf{out},j} := \binom{\ell}{2} \left( \frac{B}{\vert \mathbb{E} \vert - \vert D \vert} \right)^{\mathsf{s}} + \frac{\mathsf{s} (\vert D \vert + \vert L \vert) + \mathsf{s}^2}{\vert \mathbb{E} \vert} . $$

**Queries.** Let the component be doomed after the out-of-domain points: no
out-of-domain point is bad, $f$ is $\delta_j$-far from $\mathsf{RS}[L, B]$, and
at most one codeword $\hat{u}$ of $\mathsf{RS}[D, B]$ within distance $\delta$
of $g$ takes the values $\beta_i$ at the points $r_i$. Fix the queries. If $h$
is $\delta$-close to $\mathsf{RS}[D, d_y]$, then, except with probability
$\mathrm{err}^\star(d_y, \rho, \delta, d_y - B + \vert G \vert + 1)$ over
$\psi'$ (Lemma 4.13), the quotient $\mathrm{Quotient}(g, G, \mathsf{Ans})$ is
$\delta$-close to $\mathsf{RS}[D, B - \vert G \vert]$. No point of $G$ lies in
$D$: the out-of-domain points are not bad, and the queried points lie in $L$,
which is disjoint from $D$. By the lemma on quotients, $g$ then agrees on at
least $(1 - \delta) \vert D \vert$ points with a polynomial of degree less than
$B$ that takes the values $\mathsf{Ans}$ on $G$. That polynomial is $\hat{u}$,
by its values at the out-of-domain points. So $\hat{u}$ exists and agrees with
$f$ at every queried point. On $L$, $\hat{u}$ is a codeword of
$\mathsf{RS}[L, B]$, so it agrees with $f$ on less than a $1 - \delta_j$
fraction of $L$. It is fixed before the queries, and the $t$ independent,
uniform queries all land there with probability at most $(1 - \delta_j)^t$.
Since $\vert G \vert \leqslant t + \mathsf{s}$,

$$ \varepsilon_{\mathsf{shift},j} := (1 - \delta_j)^t + \left( d_y - B + t + \mathsf{s} \right) \varepsilon_\mathsf{fw} . $$

### Batch

Let the transcript be doomed before $\xi$: $y$ or some $w_b$ is $\delta$-far
from $\mathsf{RS}[D, d_y]$, or the claimed values violate the quotient equation.
In the last case, the transcript stays doomed after $\xi$, since the state
after $\xi$ requires the quotient equation. Otherwise, if $y'$ is $\delta$-close,
then $y, w_1, \ldots, w_W$ do not agree with codewords on one common set of at
least $(1 - \delta) \vert D \vert$ points, while their combination with the
powers of $\xi$ is close. By the assumption on curves, this has probability at
most

$$ \varepsilon_\xi := \mathrm{err}^\star(d_y, \rho, \delta, W + 1) = W \varepsilon_\mathsf{fw} . $$

### Low-Degree Test

The analysis of the low-degree test uses only that $y$ is a word on $D$ fixed
before the low-degree test starts, and that the verifier computes its value at
each first-round query exactly. Both hold for $y'$: the verifier computes
$y'(x)$ from authenticated values, and the formula of each $w_b$ at $x$ uses
only the rows at $x$ of the functions of the obligations, the values at $x$ of
the words $g$, the values $\mathsf{Ans}$ of the obligation rounds, and
challenges, all fixed before $\xi$. So the errors of the
chapter on STIR Soundness hold with $y'$ in place of $y$.

## Knowledge Soundness

The extractor of section [Knowledge Soundness](soundness.md#knowledge-soundness)
of the chapter on Soundness gets one more step. For each obligation $j$, it
looks for polynomials $Q_0, \ldots, Q_{c_j - 1}$ of degree less than
$d_j - m_j$ that agree with the quotient words $q_{j,l}$ on a common set of at
least $(1 - \delta_j) \vert L_j \vert$ points. It decodes each $q_{j,l}$ in
the code $\mathsf{RS}[L_j, d_j - m_j]$ at radius $\delta_j$ with the
Guruswami–Sudan algorithm, and builds the tuples column by column: it extends
each tuple of the first $l$ columns by each member of the list of column $l$,
and keeps the extensions that agree with the first $l + 1$ words on a common
set of that size. Each kept tuple is a codeword within distance $\delta_j$ of
the interleaved code $\mathsf{RS}[L_j, d_j - m_j]^{l + 1}$, whose relative
distance is that of $\mathsf{RS}[L_j, d_j - m_j]$, so at most the Johnson list
size of that code are kept. If a tuple of all $c_j$ columns is kept, the
extractor outputs the witness $P_l := A_{j,l} + Z_j Q_l$ of the relabeled
obligation, and $P_l(\kappa_j X)$, with $\kappa_j$ the factor of its
relabeling, is one of the obligation itself, by the lemma on relabeling. In the proven regime,
$\delta_j$ lies below the Johnson radius of that code, whose rate is at most
$\rho$ for a direct obligation and at most $\rho_j$ for the others, so the step
runs in polynomial time. In the conjectured regime, it needs the decoder that
the note of that section assumes, extended to the codes of the obligations: an
efficient decoder up to the Elias radius for every code
$\mathsf{RS}[L_j, d_j - m_j]^{c_j}$. The step uses no randomness.

By the lemma on quotients, this step finds a witness of $\mathsf{C}_j$ if and
only if $\mathsf{C}_j$ holds at radius $\delta_j$. So it succeeds for every
obligation if and only if every component of obligations starts not doomed. The empty transcript is doomed
for every claim, because the component of the claim without obligations is,
by the chapter on Soundness. Round 1 can lift the doom of the transcript only
if every component of an obligation is not doomed, that is, only if every
obligation holds; then the new step succeeds, and the extractor fails only if
its other steps do, which the chapter on Soundness bounds. In each obligation
round, the doom of a component of an obligation is lifted with at most the
probability bounded above, whether or not the extractor succeeds. So the
knowledge error is at most the bound of the next section.

## The Knowledge Error

The knowledge error of the IOP for a claim with obligations is at most

$$ \varepsilon_\mathsf{IOP} + \varepsilon_D + \sum_{j \in J_R} \left( \varepsilon_{\mathsf{comb},j} + \varepsilon_{\mathsf{out},j} + \varepsilon_{\mathsf{shift},j} \right) + \varepsilon_\xi , $$

with $\varepsilon_\mathsf{IOP}$ of the chapter on STIR Soundness, and with $\varepsilon_D := 0$ if
$n_D = 0$.

Some challenges follow each other with no prover message between them, and
then form one verifier message: $\mu, \nu, \gamma$, followed by
$\theta_0, \psi_0, \tau_0$ if $n_D > 0$, and by $\tau$ of the first obligation
round, or by $\xi$ if there is none; and the queries and $\psi'$ of each
obligation round, followed by $\tau$ of the next one, or by $\xi$ after the
last. The error of a verifier message is the sum of the terms of its
challenges, and the round-by-round error is the largest error of a verifier
message.

The error depends on the obligations. The terms that grow with the degree
correction are $(d_y - d_j + m_j) \varepsilon_\mathsf{fw}$ for a direct
obligation and $(d_y - B_j + t + \mathsf{s}) \varepsilon_\mathsf{fw}$ for an
obligation round. For comparison, round 4 contributes
$\varepsilon_{\mu\nu\gamma} = (\mathsf{P}_\mathsf{aux} + \mathsf{L}_\mathsf{main} + 6) \varepsilon_\mathsf{fw} = 492 \, \varepsilon_\mathsf{fw}$,
by section [Round 4](soundness.md#round-4-deep-batching) of the chapter on
Soundness, with its 4 quotient segments and the numbers
$\mathsf{P}_\mathsf{aux}$ and $\mathsf{L}_\mathsf{main}$ of its section
[Merkle Leaves](soundness.md#merkle-leaves). A direct obligation
with $d - m = d_y$ needs no correction, and an obligation round with
$B = d_y$ needs $t + \mathsf{s}$ terms. An obligation of lower degree adds
$d_y - B$ terms, up to $d_y$, which is about
$d_y / (\mathsf{P}_\mathsf{aux} + \mathsf{L}_\mathsf{main} + 6)$ times
$\varepsilon_{\mu\nu\gamma}$. The width adds
$\mathrm{err}^\star(B, \rho_j, \delta_j, c_j)$, which is $c_j - 1$ times the
false witness probability of the code of the obligation.

## Verifier Checks

| Check | Error | Function | Relied on by |
| :--- | :--- | :--- | :--- |
| Each obligation is well formed. | `MalformedObligation` | `ObligationPlan::new`; `ObligationPlan::verify` for repeated points | [Obligations](#obligations): the lemma on quotients |
| The low-degree test is STIR, there are at most `MAX_NUM_OBLIGATIONS` obligations, each obligation that is not direct is supported, and the bounds on the words of the proof items of the obligations hold. | `UnsupportedObligation` | `ObligationPlan::new` | [Obligation Rounds](#obligation-rounds); the requirement of STIR, for [Batch](#batch) and [Low-Degree Test](#low-degree-test) |
| Each obligation round sends $\mathsf{s}$ out-of-domain values and a row of $c$ values per distinct queried point, and the rows of each direct obligation and the values of each word $g$ are opened at every first-round query. | `IncorrectNumberOfObligationValues` | `ObligationPlan::verify`, `ObligationCheck::read_openings` | [Obligation Rounds](#obligation-rounds), [Low-Degree Test](#low-degree-test) |
| The opened rows are in the trees of the obligations and of the words $g$. | `ObligationAuthenticationFailure` | `ObligationCheck::read_openings` | every value of the functions of the obligations and of $g$ the analysis uses |
| $f_0(x) = y'(x)$ at the point $x$ of each first-round query | `CombinationCodewordMismatch` | `Verifier::verify`, with `ObligationCheck::value` | [Batch](#batch), [Low-Degree Test](#low-degree-test) |

The items of the obligation rounds are decoded and dequeued like all others; the
first three rows of the table of section
[Verifier Checks](soundness.md#verifier-checks) of the chapter on Soundness
cover them.

No out-of-domain point of an obligation round is bad: the verifier samples them
distinct and outside $\mathbb{F}$, which contains $D$, $L$ and every queried
point (section [Round-by-Round Errors](soundness.md#round-by-round-errors) of
the chapter on Soundness). The queried points are distinct, since prover and
verifier remove repeated indices, and lie in $L$, which relabeling makes
disjoint from $D$. So the points of $G$ are distinct and lie outside $D$, and neither `QuotientBatch::new` nor `QuotientBatch::value` divides by 0.
The term of $\varepsilon_{\mathsf{out},j}$ for bad points is an upper bound on
an event of probability 0.
