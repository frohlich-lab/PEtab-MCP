---
name: statements-grammar
route: statements
description: >-
  Read before your first `statements` call: rows and bindings, verbs and tags, condition
  inputs, joint bindings and regulators, the mechanism library, a `scheme` of your own, bonds
  and sites, edits.
---

# Writing rows and bindings

A row is the claim, under a prefix; its binding, under the same prefix, is the maths: the policy
and its parameter bindings.

    statements=["r1: A phosphorylates B at S10"], bindings={"r1": "two_step kf=k_on"}

## A row's verb is its statement type

    E phosphorylates B at S10       Phosphorylation; every modification alike (acetylates...)
    B is phosphorylated at S10      the same, enzyme-less
    E autophosphorylates at Y10     Autophosphorylation
    A binds B                       Complex
    E increases B, B is produced    IncreaseAmount
    E decreases B, B is degraded    DecreaseAmount; frees its partner
    A + B -> C by E                 Conversion; `by E` optional, `nothing` for no product
    A becomes B                     PopulationTransition
    A moves from cytoplasm to nucleus    Translocation
    E activates B, E inhibits B     Activation, Inhibition
    E is a GEF for B, E is a GAP for B   Gef, Gap

## An agent's tags, in braces: `A{pS10, kinase:on}`

    pS10, -pS10      phosphorylated at S10, not phosphorylated there; acK5, ubK48 alike
    kinase:on        an activity, or :off (a GEF's or GAP's is `gtpbound`)
    @nucleus         a location
    !B, ~B           bound to B, not bound to B: `A{~B} binds B{~A}` grows no chains
    mut:V600E        a mutation

A site is one residue letter and its position (`pRY` is refused). A bound partner is `!B`, never
a bare tag: `A{B}` is refused.

An enzyme without a tag catalyses in every state, `E` and `E{p}` alike. To make the active form
the enzyme, name its state: `E{p} phosphorylates B`.

## A condition input is read in a binding, or is the agent seeded at its id

Read it as a parameter in each binding it drives:

    statements=["r1: B is phosphorylated at S10"], bindings={"r1": 'basal k="k0*dose"'}

Or seed an agent at the input's id alone, which makes that agent the input; rows name the agent:

    statements=["r1: A phosphorylates B at S10"], bindings={"r1": "two_step"},
    seeds=[{"agent": "A", "amount": "dose"}]

Every period sets `A`, and the rows change it as any other species: one that only catalyses with it
leaves it as set. A binding reads parameters only: beside this seed, `k="k0*dose"` is refused.

The binding and the seed at the id follow every period's value; a seed's amount that reads the
input (`2*dose`) takes the first period's alone, the pre-equilibration one if any. An agent `dose`
with no seed at its id (`dose phosphorylates B`) is a molecule of its own, which the condition
table never sets.

## A regulator is a row of its own, joined to the row it drives

    statements=["c: C inhibits E", "r1: E phosphorylates S{-pT20} at T20"], bindings={"c+r1": "mm_i"}

One binding over rows that link up, in any order, folds them into one reaction. An activation or
inhibition is an input, read by its role; a rate moving with it against what the rows do is refused,
as is a row, no step, that nothing read drives. Write the form a row takes or acts in: RAF turning
MEK to `MEK{pS218}` drives `MEK{pS218} phosphorylates ERK` (`enz_0` RAF), not bare `MEK`; `F
activates C` drives `C{activity:on} -> B`, not `C -> B`. `G decreases E` there needs E's source in
its state (`E{-pS1} is produced`), E unread. Its scheme is one `>>` rule, the reaction its steps add
up to (`A -> C` for `A -> B`, `B -> C`), else refused; for others to use B, bind `A -> B` apart too.
A role both fill alike is bare (`enz`), else by its row's position (`subj_0`, `mod_1`; item first in
a list role, `obj_from_0_1`), its molecule just as that row writes it: C above goes in by the row
turning it, `obj() >> obj_to()`. RAF, MEK, ERK: `sub_1(mod_1='off') >> sub_1(mod_1='on') @
k*amount(enz_0)`.

## The mechanism library

`list_mechanisms` lists each statement type's roles and entries, with their parameters.

- A binding binds only its mechanism's own parameters: `mm Km=K1` for the `mm` below, never
  `mm K=K1`.
- A definition you change takes a new name, and none takes a built-in's (`basal`).

## A mechanism you write is a `scheme`

A Michaelis-Menten step for one row, and one inhibited for the two rows above:

    {"statement_type": "Phosphorylation", "policy": "mm", "parameters": ["kcat", "Km"],
     "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kcat/(Km + amount(sub(mod='off')))"}
    {"statement_type": "Inhibition+Phosphorylation", "policy": "mm_i",
     "parameters": ["kcat", "Km", "Ki"], "scheme": "enz() + sub(mod_1='off') >> enz() +
     sub(mod_1='on') @ kcat/(Km + amount(sub))/(1 + amount(subj)/Ki)"}

BioNetGen MULTIPLIES the rate by all left of `>>`, no more: with `enz()` there, `kcat*amount(enz)`
counts it twice; without it, write it. What is bound to a molecule used up goes with it, unless
the rule ends in `delete_molecules`, which frees it. Rates take exp/log/sqrt and
`piecewise(k_0, time < t_1, k_1)`.

In a scheme a bond number joins exactly two sites, `A(b=1) % B(a=1)`; a site it adds is written in
every state it takes, its start state first; `mod=` is a modification's own site; an input is
read in every rule it acts on.

## A site is the one its statement names

`at S10` writes site `S10`, and no residue (`B{p}`) site `phospho`: `B{pS10}` never reads it.

## Edits

    {"op": "add_row", "row": "r2: A -> B", "binding": "mass_action"}
    {"op": "replace_row", "row": "r2: E decreases B"}
    {"op": "rebind", "prefix": "r2", "binding": "indra_default"}
    {"op": "remove_row", "prefix": "r2"}
    {"op": "set_seed", "agent": "A{pY10}", "amount": 0.5}
    {"op": "remove_seed", "name": "A_pY10"}

`add_row` takes a new prefix; `replace_row` (bindings kept) and `remove_row` an existing one,
each row once a batch; `rebind`/`unbind` a binding's key. A row may be in many bindings.
A `row` or `binding` is one line or its JSON.
`statement_edits` take no `seeds`, `amounts`, `readouts` or `bindings` beside them.

A seed is what is present at t = 0, and how much; beside `statements`, `seeds=[{"agent":
"A{pY10}", "amount": 0.5}]`. It is named after its agent's form (`A_pY10`) unless it gives `name`.
`set_amount` seeds nothing: `{"op": "set_amount", "name": "pA", "agent": "A{pY10}"}` names an
amount a readout formula reads as `pA`.
