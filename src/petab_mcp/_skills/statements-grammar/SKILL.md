---
name: statements-grammar
route: statements
description: >-
  Read before your first `statements` call: rows and bindings, verbs and tags, condition
  inputs, joint bindings and regulators, the mechanism library, `rate` and `scheme`, bonds and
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
    E decreases B, B is degraded    DecreaseAmount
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

    statements=["c: C inhibits S", "r1: E phosphorylates S at T20"], bindings={"c+r1": "mm"}

One binding over rows that link up folds them into one rate law of the row joined last. An
activation or inhibition is an input, read by its role; a rate moving with it the way no path of
the rows does is refused. On what the last row takes (S) the enzyme stays; on the enzyme, it folds
away, so read it (`enz`): RAF phosphorylating MEK before MEK phosphorylating ERK is ERK's
step, RAF read or a reactant. Rows feeding the last row's reaction are its steps: `A -> B` and
`B -> C` fold to `A -> C`, two phosphorylations of one molecule to one; nothing else may need a
form folded away. A role both fill alike is bare (`enz`), else by position (`subj_0`). A joint
binding takes a `rate`; a `scheme` writes one row.

## The mechanism library

`list_mechanisms` lists each statement type's roles and entries, with their parameters.

- `based_on` names an entry of the mechanism's own `statement_type`.
- A `rate` re-rates exactly one irreversible reaction: `indra_two_step` builds three, so a rate
  based on it is refused; write a `scheme` for a row bound alone.
- A binding binds only its mechanism's own parameters: `mm Km=K1` for the `mm` below, never
  `mm K=K1`.
- A definition you change takes a new name, and none takes a built-in's (`basal`).

## `rate` and `scheme`: two languages

| | `rate` | `scheme` |
|---|---|---|
| reaction | an existing entry's (`based_on`) | the rules you write |
| an amount | bare: `sub`, `enz`, `subj` | `amount(sub)`, `amount(subj)` |
| `amount()` | refused | required |
| `piecewise` | allowed | refused |

One inhibited Michaelis-Menten step for the two rows above, and a scheme for one row alone:

    {"statement_type": "Inhibition+Phosphorylation", "policy": "mm", "based_on": "indra_default",
     "parameters": ["kcat", "Km", "Ki"], "rate": "kcat/(Km + sub)/(1 + subj/Ki)"}
    {"statement_type": "Phosphorylation", "policy": "mm_s", "parameters": ["kcat", "Km"],
     "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kcat/(Km + amount(sub))"}

Both rates are MULTIPLIED by the reaction's reactants, the enzyme included: the first gives
`kcat·E·S/((Km + S)(1 + C/Ki))`. A rate written `kcat*enz/(Km + sub)` counts the enzyme twice; a
constant `k` alone is mass action.

In a scheme a bond number joins exactly two sites, `A(b=1) % B(a=1)`; a site it adds is written in
every state it takes, its start state first; `mod=` is a modification's own site; an input is
read in every rule it acts on.

## A site is the one its statement names

`at S10` writes site `S10`, and no residue (`B{p}`) site `phospho`: `B{pS10}` never reads it.

## Edits

    {"op": "add_row", "row": "r2: B is degraded", "binding": "release"}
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
