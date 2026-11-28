---
name: statements-grammar
route: statements
description: >-
  Read before your first `statements` call: rows and bindings, verbs and tags, condition
  inputs, regulators, the mechanism library, `rate` and `scheme`, bonds and sites, joint
  bindings, edits.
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

## Regulators: stated in the row, read by its rate

    "r1: E phosphorylates S at T20, inhibited by C and D"

A row's mechanism reads only the regulators the row states, and must read every one it states:
`inhibited by C` in the row and `inhibited_by` in the rate or scheme, or neither. No library entry
reads one. Several of one kind are one clause, in JSON a list, `"inhibited_by": [{"name": "C"},
{"name": "D"}]`, read by position, `inhibited_by_0`, `inhibited_by_1`. Never split the row.

## The mechanism library

`list_mechanisms` lists each statement type's roles and entries, with their parameters.

- `based_on` names an entry of the mechanism's own `statement_type`.
- A `rate` re-rates exactly one irreversible reaction: `indra_two_step` builds three, so a rate
  based on it is refused; write a `scheme`.
- A binding binds only its mechanism's own parameters: `mm Km=K1` for the `mm` below, never
  `mm K=K1`.
- A definition you change takes a new name, and none takes a built-in's (`basal`).

## `rate` and `scheme`: two languages

| | `rate` | `scheme` |
|---|---|---|
| reaction | an existing entry's (`based_on`) | the rules you write |
| an amount | bare: `sub`, `enz`, `inhibited_by` | `amount(sub)`, `amount(inhibited_by)` |
| `amount()` | refused | required |
| `piecewise` | allowed | refused |

One inhibited Michaelis-Menten step for `r1: E phosphorylates S at T20, inhibited by C`, both ways:

    {"statement_type": "Phosphorylation", "policy": "mm", "based_on": "indra_default",
     "parameters": ["kcat", "Km", "Ki"], "rate": "kcat/(Km + sub)/(1 + inhibited_by/Ki)"}
    {"statement_type": "Phosphorylation", "policy": "mm_s", "parameters": ["kcat", "Km", "Ki"],
     "scheme": "enz() + sub(mod='off') >> enz() + sub(mod='on') @ kcat/(Km + amount(sub))/(1 + amount(inhibited_by)/Ki)"}

Both rates are MULTIPLIED by the reaction's reactants, the enzyme included: each gives
`kcat·E·S/((Km + S)(1 + C/Ki))`. A rate written `kcat*enz/(Km + sub)` counts the enzyme twice; a
constant `k` alone is mass action.

In a scheme a bond number joins exactly two sites, `A(b=1) % B(a=1)`; a site it adds is written in
every state it takes, its start state first; `mod=` is a modification's own site; a regulator is
read in every rule it acts on.

## Joint bindings

`r1: RAF phosphorylates MEK`, `r2: MEK phosphorylates ERK`, `bindings={"r1+r2": "c"}`: one
`Phosphorylation+Phosphorylation` mechanism over rows that link up. A `rate` re-rates r2's
reaction, MEK folded away, RAF in the rate or reactants; a `scheme` makes every claim. A role both
fill alike is bare; sites `mod_0`, `mod_1`. Joined rows state no regulator.

## A site is the one its statement names

`at S10` writes site `S10`, and no residue (`B{p}`) site `phospho`: `B{pS10}` never reads it.

## Edits

    {"op": "add_row", "row": "r2: B is degraded", "binding": "release"}
    {"op": "replace_row", "row": "r2: E decreases B"}
    {"op": "rebind", "prefix": "r2", "binding": "indra_default"}
    {"op": "remove_row", "prefix": "r2"}
    {"op": "set_seed", "agent": "A{pY10}", "amount": 0.5}
    {"op": "remove_seed", "name": "A_pY10"}

`add_row` takes a new prefix; `replace_row` (its binding kept unless it gives one), `rebind` and
`remove_row` an existing one, each row once a batch. A `row` or `binding` is one line or its JSON.
`statement_edits` take no `seeds`, `amounts`, `readouts` or `bindings` beside them.

A seed is what is present at t = 0, and how much; beside `statements`, `seeds=[{"agent":
"A{pY10}", "amount": 0.5}]`. It is named after its agent's form (`A_pY10`) unless it gives `name`.
`set_amount` seeds nothing: `{"op": "set_amount", "name": "pA", "agent": "A{pY10}"}` names an
amount a readout formula reads as `pA`.
