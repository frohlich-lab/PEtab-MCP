---
name: statements-grammar
route: statements
description: >-
  Read before your first `statements` call: rows and bindings, verbs and tags, condition
  inputs, joint bindings and regulators, the mechanism library, `scheme` and `rate`, bonds and
  sites, edits.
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
    kinase:on        an activity, or :off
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

    statements=["c: C inhibits E", "r1: E phosphorylates S at T20"], bindings={"c+r1": "mm_i"}

One binding over rows that link up folds them into one rate law of the row joined last. An
activation or inhibition is an input, read by its role; a rate moving with it as no path of the
rows does is refused, as is a row, no step, that nothing read drives. Write the form a row
takes or acts in: RAF turning MEK to `MEK{pS218}` drives `MEK{pS218} phosphorylates ERK` (`enz_0`
RAF), not bare `MEK`; `F activates C` drives `C{activity:on} -> B`, not `C -> B`. Rows feeding
it are its steps: `A -> B` and `B -> C` fold to `A -> C`; nothing else may need a folded form.
A role both fill alike is bare (`enz`), else by position (`subj_0`). A joint binding takes a
`rate`; a `scheme` writes one row.

## The mechanism library

`list_mechanisms` lists each statement type's roles and entries, with their parameters.

- A binding binds only its mechanism's own parameters: `mm Km=K1` for the `mm` below, never
  `mm K=K1`.
- A definition you change takes a new name, and none takes a built-in's (`basal`).

## `scheme` for one row, `rate` for a joint binding

| | `scheme` | `rate` |
|---|---|---|
| writes | one row | the rows of a joint binding |
| reaction | the rules you write | the one the rows fold into |
| an amount | `amount(sub)`, `amount(subj)` | bare: `sub`, `enz`, `subj_0` |

A Michaelis-Menten step for one row, and one inhibited for the two rows above:

    {"statement_type": "Phosphorylation", "policy": "mm", "parameters": ["kcat", "Km"],
     "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kcat/(Km + amount(sub))"}
    {"statement_type": "Inhibition+Phosphorylation", "policy": "mm_i", "based_on": "indra_default",
     "parameters": ["kcat", "Km", "Ki"], "rate": "kcat*enz/(Km + sub)/(1 + subj/Ki)"}

BioNetGen MULTIPLIES each by what its reaction takes, no more. The scheme takes `enz()`, so
`kcat*amount(enz)` counts it twice. A `rate`'s reaction takes no enzyme, so write it: the second
gives `kcat·E·S/((Km + S)(1 + C/Ki))`. Its `based_on` names an entry of the last row's type
building one irreversible reaction (not `indra_two_step`). Both take exp/log/sqrt and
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
