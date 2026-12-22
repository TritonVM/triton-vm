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
$\mathsf{RS}[L, d]$, the operators $\mathrm{Fold}$, $\mathrm{Quotient}$ and
$\mathrm{DegCor}$ of the STIR paper, the folding factor $\mathsf{k} = 8$, and the
error $\mathrm{err}^\star$. The code that STIR tests is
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
Soundness, in its first form, also for the codes $\mathsf{RS}[L, B]$ and
$\mathsf{RS}[L^\mathsf{k}, B/\mathsf{k}]$ of the fold rounds below. For these
codes, $\mathrm{err}^\star$ uses the bound on the exceptional challenges of a line
of section [The Proximity Parameters](soundness.md#the-proximity-parameters) of
the chapter on Soundness, with the length and rate of the code, and with $\eta$
adjusted to the radius as in section
[The Proximity Parameters](fri-soundness.md#the-proximity-parameters) of the
chapter on FRI Soundness.

## Obligations

An *obligation* is a tuple
$\mathsf{C} = (\mathsf{root}, o, \log_2 \vert L \vert, d, (x_i, v_i)_{i < m})$
of a Merkle root, the offset and length of a domain
$L = o \cdot \langle \omega_L \rangle$, a degree bound $d$, and $m$ points
$x_i \in \mathbb{E}$ with values $v_i \in \mathbb{E}$. The obligations of a
claim are part of the claim. The function of $\mathsf{C}$ is the function
$u \colon L \to \mathbb{E}$ whose values, each padded with two zeros, are the
leaves of the Merkle tree with root $\mathsf{root}$. The IOP treats $u$ as an
oracle that is fixed with the claim, before the first challenge. In the
non-interactive proof, the verifier absorbs the claim, obligations included,
into the Fiat-Shamir sponge before it squeezes the first challenge, and the
root binds $u$ as the roots of the tables bind theirs, by section
[From IOP to Non-Interactive Proof](soundness.md#from-iop-to-non-interactive-proof).
Unlike those roots, the prover chooses the roots of the obligations together
with the claim. No theorem that section cites covers such roots, so this step is
a sketch: the claim counts as part of the prover's first message, and the
extractor of the compiled proof reads $u$ at every position whose leaf it finds
among the prover's queries to the hash function below the root, and sets the
other positions to 0. A prover that opens one of those other positions inverts
the hash function.

For a radius $\delta' \in [0, 1)$, the obligation *holds at radius $\delta'$* if
there is a polynomial $P$ of degree less than $d$ with $P(x_i) = v_i$ for all
$i$ that agrees with $u$ on at least $(1 - \delta') \vert L \vert$ points of
$L$. Such a $P$ is a *witness* of the obligation.

An obligation is *well formed* if $\log_2 \vert L \vert \leqslant 31$, so that
$\omega_L \in \mathbb{F}$ exists, $o \in \mathbb{F}$ is not 0,
$\mathsf{k} \leqslant d \leqslant \vert L \vert / 2$, $1 \leqslant m < d$, and the
points $x_i$ are distinct and lie outside $L$. The verifier rejects a claim with
an obligation that is not well formed. For a well-formed obligation, let $A$ be
the polynomial of degree less than $m$ with $A(x_i) = v_i$, let
$Z := \prod_i (X - x_i)$, and let

$$ q := \mathrm{Quotient}(u, \{x_i\}, A) = \frac{u - A}{Z} \colon L \to \mathbb{E} $$

be the *quotient word* of the obligation.

**Lemma (quotient).** A well-formed obligation holds at radius $\delta'$ if and
only if $q$ is $\delta'$-close to $\mathsf{RS}[L, d - m]$.

*Proof.* $Z$ has no root in $L$, so $q$ is defined. If $P$ is a witness, then
$P - A$ vanishes at every $x_i$, so $Q := (P - A)/Z$ is a polynomial of degree
less than $d - m$. Conversely, for a polynomial $Q$ of degree less than $d - m$,
$P := A + ZQ$ has degree less than $d$ and takes the values $v_i$. In both
directions, $u(w) = P(w)$ if and only if $q(w) = Q(w)$, for every $w \in L$, since
$Z(w) \neq 0$. So the agreement sets are equal. ∎

The same argument applies to every quotient on this page whose points lie
outside the domain.

## The Relation

A claim with obligations $\mathsf{C}_1, \ldots, \mathsf{C}_n$ is *true at radii*
$(\delta_j)_j$ if it is true in the sense of the chapter on Soundness, so that
the program writes the obligations, and every $\mathsf{C}_j$ holds at radius
$\delta_j$. A witness of the claim is a witness in the sense of that chapter
together with a witness $P_j$ of each obligation.

An obligation is *direct* if $L = D$ and $d - m \leqslant d_y$. Let $J_D$ be the
set of the indices of the direct obligations, $n_D := \vert J_D \vert$, and
$J_F$ the set of the others. Each direct obligation gets the radius
$\delta_j := \delta$.

For $j \in J_F$, let $B_j$ be $d_j - m_j$ rounded up to a multiple of
$\mathsf{k}$, and $\rho_j := B_j / \vert L_j \vert$. Its radius $\delta_j$ is any
value with $\delta_j > 0$ and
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
   $\theta_0, \psi_0 \in \mathbb{E}$. Let $j_1 < \ldots < j_{n_D}$ be the
   elements of $J_D$. The word
   $$ h_0 := \sum_{a = 1}^{n_D} \theta_0^a \, \mathrm{DegCor}(d_y, \psi_0, q_{j_a}, d_{j_a} - m_{j_a}) $$
   on $D$ has degree less than $d_y$ if all direct obligations hold exactly.
   No word is committed for $h_0$.
2. **Fold round of obligation $j$**, for each $j \in J_F$ in increasing order.
   Write $L = L_j$, $B = B_j$, $u = u_j$, $q = q_j$.
   1. The verifier samples $\theta, \psi, z \in \mathbb{E}$. Let
      $f := \theta \cdot \mathrm{DegCor}(B, \psi, q, d_j - m_j)$ on $L$.
   2. The prover commits to a word $g$ on $D$. The honest $g$ is the evaluation
      of $\mathrm{PolyFold}(\hat{f}, \mathsf{k}, z)$, of degree less than
      $B/\mathsf{k}$, where $\hat{f}$ is the polynomial behind $f$.
   3. The verifier samples $\mathsf{s}$ out-of-domain points
      $r_1, \ldots, r_\mathsf{s} \in \mathbb{E}$, and the prover replies with
      the values $\beta_1, \ldots, \beta_\mathsf{s}$ claimed for $g$ there.
   4. The verifier samples $t$ indices into $L^\mathsf{k}$, uniformly and
      independently. For each distinct queried point $c \in L^\mathsf{k}$, it
      reads $u$ at the $\mathsf{k}$ points $w \in L$ with $w^\mathsf{k} = c$,
      authenticated against the obligation's root, and computes
      $\mathrm{Fold}(f, \mathsf{k}, z)(c)$ from them. Then it samples
      $\psi' \in \mathbb{E}$. The values of $u$ are not absorbed into the
      Fiat-Shamir sponge, so the queries and $\psi'$ form one verifier message.
   5. Let $G$ be the set of the out-of-domain points and the queried points,
      and $\mathsf{Ans}$ the map from each to its claimed or computed value.
      The word of the round is
      $$ h := \mathrm{DegCor}(d_y, \psi', \mathrm{Quotient}(g, G, \mathsf{Ans}), B/\mathsf{k} - \vert G \vert) $$
      on $D$.
3. **Batch.** The verifier samples $\xi \in \mathbb{E}$. Let
   $w_1, \ldots, w_W$ be the words $h_0$, if $n_D > 0$, and $h$ of each fold
   round, in this order. The low-degree test runs on
   $$ y' := y + \sum_{b = 1}^{W} \xi^b w_b $$
   instead of $y$. At each first-round query $x \in D$, the verifier computes
   $y'(x)$ from the opened rows and from the values at $x$ of the function of
   every direct obligation and of every word $g$, each authenticated against
   its root. The proof sends these values after the rows of the three tables,
   first those of the direct obligations, in increasing order, then those of
   each $g$.

The numbers $t$ and $\mathsf{s}$ of a fold round are those of
`Stark::obligation_num_queries` and `Stark::obligation_num_ood_points`. The
verifier rejects an obligation $j \in J_F$ unless these functions return
numbers and all of the following hold (`UnsupportedObligation`):

- $L^\mathsf{k} \cap D = \emptyset$;
- $B/\mathsf{k} \leqslant d_y$;
- $t \leqslant \vert L \vert / \mathsf{k}$ and $t + \mathsf{s} < B/\mathsf{k}$.

The first condition makes every queried point lie outside $D$. The second makes
$\mathsf{RS}[D, B/\mathsf{k}]$ a subcode of $\mathsf{RS}[D, d_y]$, so that every
word on $D$ has at most $\ell$ codewords of $\mathsf{RS}[D, B/\mathsf{k}]$
within distance $\delta$, and it keeps the degree correction of $h$
non-negative. The condition $t + \mathsf{s} < B/\mathsf{k}$ keeps the degree bound
$B/\mathsf{k} - \vert G \vert$ of the quotient positive. The analysis below does
not use $t \leqslant \vert L \vert / \mathsf{k}$.

## The State Function

The state function has one *component* for the claim without its obligations,
one for the direct obligations if $n_D > 0$, and one for each obligation in
$J_F$. Up to the challenge $\xi$, a partial transcript is not doomed if and only
if no component is doomed. Each component is defined as follows.

- **Claim without obligations.** The state function of section
  [Conditions](soundness.md#conditions) of the chapter on Soundness, up to round
  4. The obligation rounds do not change it.
- **Direct obligations.** Before $\theta_0, \psi_0$: not doomed if every direct
  obligation holds at radius $\delta$. After: not doomed if $h_0$ is
  $\delta$-close to $\mathsf{RS}[D, d_y]$.
- **Obligation $j \in J_F$.**
  - Before $\theta, \psi, z$: not doomed if $\mathsf{C}_j$ holds at radius
    $\delta_j$.
  - After $\theta, \psi, z$: not doomed if $\mathrm{Fold}(f, \mathsf{k}, z)$ is
    $\delta_j$-close to $\mathsf{RS}[L^\mathsf{k}, B/\mathsf{k}]$.
  - After the out-of-domain points: not doomed if some out-of-domain point is
    *bad*, that is, lies in $D$ or in $L^\mathsf{k}$, or equals another
    out-of-domain point of the round; or if the component was not doomed
    before them; or if two distinct codewords of $\mathsf{RS}[D, B/\mathsf{k}]$
    within distance $\delta$ of $g$ agree at every out-of-domain point.
  - After the queries and $\psi'$: not doomed if $h$ is $\delta$-close to
    $\mathsf{RS}[D, d_y]$.

After $\xi$, a partial transcript is not doomed if $y'$ agrees with
$\mathsf{RS}[D, d_y]$ on at least $(1 - \delta) \vert D \vert$ points and the
claimed values satisfy the quotient equation. From there on, the state function
is that of the chapter on STIR Soundness, with $y'$ in place of $y$.

Once an out-of-domain point of a fold round is bad, the transcript is not
doomed in every later state, including those after $\xi$ and those of the
chapter on STIR Soundness. The conditions above and below are stated for
transcripts without a bad point, in which $G \cap D = \emptyset$, so that $h$
and $y'$ are defined on all of $D$. This counts a bad point as escaping doom,
as the chapter on STIR Soundness does; its probability is part of
$\varepsilon_{\mathsf{out},j}$.

Each condition depends only on the messages before its challenge and on the
challenge, so the prover's messages do not change the state. A false claim
starts doomed: either the component of the claim without obligations is doomed,
or some obligation does not hold, and its component is doomed.

Before $\xi$, a challenge of one component cannot lift the doom of another. So if
a challenge lifts the doom of the transcript, it lifts the doom of its own
component, and the error of each round below is the probability of that.

## Round-by-Round Errors

### Direct Batch

Let the component of the direct obligations be doomed before $\theta_0, \psi_0$:
some $q_j$ with $j \in J_D$ is $\delta$-far from $\mathsf{RS}[D, d_j - m_j]$, by
the lemma on quotients. Write
$g_a := \mathrm{DegCor}(d_y, \psi_0, q_{j_a}, d_{j_a} - m_{j_a})$, so that
$h_0 = \theta_0 \sum_a \theta_0^{a-1} g_a$. If $h_0$ is $\delta$-close to
$\mathsf{RS}[D, d_y]$, one of three events occurs.

- $\theta_0 = 0$, with probability $1 / \vert \mathbb{E} \vert$.
- Some $g_a$ is $\delta$-far from $\mathsf{RS}[D, d_y]$, and
  $\sum_a \theta_0^{a-1} g_a$ is $\delta$-close. For every fixed $\psi_0$, the
  probability over $\theta_0$ is at most
  $\mathrm{err}^\star(d_y, \rho, \delta, n_D)$, by the assumption on curves of
  the chapter on STIR Soundness.
- Every $g_a$ is $\delta$-close, but some $q_{j_a}$ is $\delta$-far from
  $\mathsf{RS}[D, d_{j_a} - m_{j_a}]$. For each $a$, the probability over
  $\psi_0$ is at most
  $\mathrm{err}^\star(d_y, \rho, \delta, d_y - d_{j_a} + m_{j_a} + 1)$, by the
  STIR paper, Lemma 4.13.

So the error of the direct batch is at most

$$ \varepsilon_D := \frac{1}{\vert \mathbb{E} \vert} + \Bigl( n_D - 1 + \sum_{j \in J_D} (d_y - d_j + m_j) \Bigr) \varepsilon_\mathsf{fw} . $$

### Fold Rounds

Fix $j \in J_F$ and use the notation of its fold round. A fold round is a full
round of STIR, from $f$ on $L$ to the word $g$ on $D$. The arguments below are
those of the chapter on STIR Soundness for full rounds $i \geqslant 2$, with
$f_{i-1} := f$ on $L_{i-1} := L$ and $v_i := g$ on $L_i := D$. The verifier
computes each value of $\mathrm{Fold}(f, \mathsf{k}, z)$ from all $\mathsf{k}$
values of $u$ that it needs, so the admissible sets of the first STIR round are
not needed here.

**Folding.** Let the component be doomed before $\theta, \psi, z$: $q$ is
$\delta_j$-far from $\mathsf{RS}[L, d_j - m_j]$. Let
$f' := \mathrm{DegCor}(B, \psi, q, d_j - m_j)$, so that $f = \theta f'$, and
$\mathrm{Fold}(f, \mathsf{k}, z) = \theta \, \mathrm{Fold}(f', \mathsf{k}, z)$,
since $\mathrm{Fold}$ is linear. If $\theta \neq 0$ and the fold of $f$ is
$\delta_j$-close to $\mathsf{RS}[L^\mathsf{k}, B/\mathsf{k}]$, then either $f'$
is $\delta_j$-far from $\mathsf{RS}[L, B]$ and its fold is close, which has
probability at most $\mathrm{err}^\star(B/\mathsf{k}, \rho_j, \delta_j, \mathsf{k})$
over $z$ for every fixed $\psi$ (STIR paper, Lemma 4.9), or $f'$ is
$\delta_j$-close and $q$ is far, which has probability at most
$\mathrm{err}^\star(B, \rho_j, \delta_j, B - d_j + m_j + 1)$ over $\psi$ (Lemma
4.13). The code of the fold has rate $(B/\mathsf{k}) / \vert L^\mathsf{k} \vert = \rho_j$.
So

$$ \varepsilon_{\mathsf{fold},j} := \frac{1}{\vert \mathbb{E} \vert} + \mathrm{err}^\star(B, \rho_j, \delta_j, B - d_j + m_j + 1) + \mathrm{err}^\star(B/\mathsf{k}, \rho_j, \delta_j, \mathsf{k}) . $$

Since $B - d_j + m_j < \mathsf{k}$, neither curve has more than $\mathsf{k}$
words, so this term stays small, unlike the degree corrections of the next
paragraphs.

**Out-of-domain points.** The argument of section
[Out-of-Domain Rounds](stir-soundness.md#out-of-domain-rounds) of the chapter on
STIR Soundness applies, with the code $\mathsf{RS}[D, B/\mathsf{k}]$, whose list
size at radius $\delta$ is at most $\ell$, and with the domains $D$ and
$L^\mathsf{k}$, of $\vert D \vert$ and $\vert L \vert / \mathsf{k}$ points:

$$ \varepsilon_{\mathsf{out},j} := \binom{\ell}{2} \left( \frac{B/\mathsf{k}}{\vert \mathbb{E} \vert - \vert D \vert} \right)^{\mathsf{s}} + \frac{\mathsf{s} (\vert D \vert + \vert L \vert / \mathsf{k}) + \mathsf{s}^2}{\vert \mathbb{E} \vert} . $$

**Queries.** Let the component be doomed after the out-of-domain points: no
out-of-domain point is bad, $\mathrm{Fold}(f, \mathsf{k}, z)$ is $\delta_j$-far
from $\mathsf{RS}[L^\mathsf{k}, B/\mathsf{k}]$, and at most one codeword
$\hat{u}$ of $\mathsf{RS}[D, B/\mathsf{k}]$ within distance $\delta$ of $g$
takes the values $\beta_i$ at the points $r_i$. Fix the queries. If $h$ is
$\delta$-close to $\mathsf{RS}[D, d_y]$, then, except with probability
$\mathrm{err}^\star(d_y, \rho, \delta, d_y - B/\mathsf{k} + \vert G \vert + 1)$
over $\psi'$ (Lemma 4.13), the quotient
$\mathrm{Quotient}(g, G, \mathsf{Ans})$ is $\delta$-close to
$\mathsf{RS}[D, B/\mathsf{k} - \vert G \vert]$. No point of $G$ lies in $D$: the
out-of-domain points are not bad, and the queried points lie in $L^\mathsf{k}$,
which is disjoint from $D$. By the lemma on quotients, $g$ then agrees on at
least $(1 - \delta) \vert D \vert$ points with a polynomial of degree less than
$B/\mathsf{k}$ that takes the values $\mathsf{Ans}$ on $G$. That polynomial is
$\hat{u}$, by its values at the out-of-domain points. So $\hat{u}$ exists and
agrees with $\mathrm{Fold}(f, \mathsf{k}, z)$ at every queried point. On
$L^\mathsf{k}$, $\hat{u}$ is a codeword of $\mathsf{RS}[L^\mathsf{k}, B/\mathsf{k}]$,
so it agrees with the fold on less than a $1 - \delta_j$ fraction of
$L^\mathsf{k}$. It is fixed before the queries, and the $t$ independent,
uniform queries all land there with probability at most $(1 - \delta_j)^t$.
Since $\vert G \vert \leqslant t + \mathsf{s}$,

$$ \varepsilon_{\mathsf{shift},j} := (1 - \delta_j)^t + \left( d_y - \frac{B}{\mathsf{k}} + t + \mathsf{s} \right) \varepsilon_\mathsf{fw} . $$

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
only the values at $x$ of the functions $u_j$ and words $g$, the values
$\mathsf{Ans}$ of the fold rounds, and challenges, all fixed before $\xi$. So the errors of the
chapter on STIR Soundness hold with $y'$ in place of $y$.

## Knowledge Soundness

The extractor of section [Knowledge Soundness](soundness.md#knowledge-soundness)
of the chapter on Soundness gets one more step. For each obligation $j$, it
decodes the quotient word $q_j$ in the code $\mathsf{RS}[L_j, d_j - m_j]$ at
radius $\delta_j$ with the Guruswami–Sudan algorithm. If the list is not empty,
it takes any member $Q$ and outputs the witness $P_j := A_j + Z_j Q$. In the
proven regime, $\delta_j$ lies below the Johnson radius of that code, whose rate
is at most $\rho$ for a direct obligation and at most $\rho_j$ for the others,
so the step runs in polynomial time. In the conjectured regime, it needs the
decoder that the note of that section assumes, extended to the codes of the
obligations: an efficient decoder up to the Elias radius for every code
$\mathsf{RS}[L_j, d_j - m_j]$. The step uses no randomness.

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

$$ \varepsilon_\mathsf{IOP} + \varepsilon_D + \sum_{j \in J_F} \left( \varepsilon_{\mathsf{fold},j} + \varepsilon_{\mathsf{out},j} + \varepsilon_{\mathsf{shift},j} \right) + \varepsilon_\xi , $$

with $\varepsilon_\mathsf{IOP}$ of the chapter on STIR Soundness, and with $\varepsilon_D := 0$ if
$n_D = 0$.

Some challenges follow each other with no prover message between them, and
then form one verifier message: $\mu, \nu, \gamma$, followed by
$\theta_0, \psi_0$ if $n_D > 0$, and by $\theta, \psi, z$ of the first fold
round, or by $\xi$ if there is none; and the queries and $\psi'$ of each fold
round, followed by $\theta, \psi, z$ of the next one, or by $\xi$ after the
last. The error of a verifier message is the sum of the terms of its
challenges, and the round-by-round error is the largest error of a verifier
message.

The error depends on the obligations. The terms that grow with the degree
correction are $(d_y - d_j + m_j) \varepsilon_\mathsf{fw}$ for a direct
obligation and $(d_y - B/\mathsf{k} + t + \mathsf{s}) \varepsilon_\mathsf{fw}$
for a fold round. For comparison, round 4 contributes
$\varepsilon_{\mu\nu\gamma} = (\mathsf{n}_\mathsf{main} + \mathsf{n}_\mathsf{aux} + 6) \varepsilon_\mathsf{fw}$,
by the chapter on Soundness, with its 4 quotient segments.
A direct obligation about a word of degree bound $d_y + m$ needs no
correction. A fold round always needs more than $d_y - B/\mathsf{k}$ terms. For an
obligation on a domain as long as $D$, $B \leqslant \vert L \vert / 2 = 2 d_y$, so
this is at least $(3/4) d_y$, and about $(1 - 1/\mathsf{k}) d_y$ if $B \approx d_y$.
Its term is then about $d_y / (\mathsf{n}_\mathsf{main} + \mathsf{n}_\mathsf{aux} + 6)$
times $\varepsilon_{\mu\nu\gamma}$, up to a factor between 3/4 and 1.

## Verifier Checks

| Check | Error | Function | Relied on by |
| :--- | :--- | :--- | :--- |
| Each obligation is well formed. | `MalformedObligation` | `ObligationPlan::new` | [Obligations](#obligations): the lemma on quotients |
| The low-degree test is STIR, and each obligation that is not direct is supported. | `UnsupportedObligation` | `ObligationPlan::new` | [Fold Rounds](#fold-rounds); the requirement of STIR, for [Batch](#batch) and [Low-Degree Test](#low-degree-test) |
| Each fold round sends $\mathsf{s}$ out-of-domain values and $\mathsf{k}$ values per distinct queried point, and the function of each direct obligation and each word $g$ are opened at every first-round query. | `IncorrectNumberOfObligationValues` | `ObligationPlan::verify`, `ObligationCheck::read_openings` | [Fold Rounds](#fold-rounds), [Low-Degree Test](#low-degree-test) |
| The opened values are in the trees of the obligations' functions and of the words $g$. | `ObligationAuthenticationFailure` | `ObligationPlan::verify`, `ObligationCheck::read_openings` | every value of $u_j$ and $g$ the analysis uses |
| $f_0(x) = y'(x)$ at the point $x$ of each first-round query | `CombinationCodewordMismatch` | `Verifier::verify`, with `ObligationCheck::value` | [Batch](#batch), [Low-Degree Test](#low-degree-test) |

The items of the obligation rounds are decoded and dequeued like all others; the
first three rows of the table of section
[Verifier Checks](soundness.md#verifier-checks) of the chapter on Soundness
cover them.

The verifier does not check whether an out-of-domain point of a fold round is
bad. If one equals another point of $G$, the verifier panics in
`QuotientBatch::new`, during the fold round; if one lies in $D$ and the
low-degree test reads $g$ there, it panics in the division by the zerofier. A
panic does not accept. The
probability of a bad point is part of $\varepsilon_{\mathsf{out},j}$.
