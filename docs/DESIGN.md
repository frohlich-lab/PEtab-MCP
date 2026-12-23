# Design notes

Principles to hold onto when extending this package.

- **No free-form editing.** The model is only ever changed through `make_changes`, and every
  change must carry a justification. Don't add a second way to write to the model.
- **A change and its score never come apart.** `make_changes` always fits and snapshots a
  version — there is no edit without a fit, and no fit without a version.
- **SBML and PEtab stay consistent automatically.** Reconciliation (new symbols, orphan
  pruning, parametric initial conditions) is the server's job, not the agent's — but a few
  cases (an IC of exactly 0, a condition-table override, an assignment rule, a compound
  expression) are deliberately left untouched because minting there would be wrong, not just
  unnecessary. Read [`src/petab_mcp/reconcile.py`](../src/petab_mcp/reconcile.py) before
  "fixing" one of these.
- **Every operation is versioned and logged.** Provenance under `.petab_mcp/` is append-only
  and durable; extend what a version records rather than bypassing it.
- **Iteration is cheap; results are not cached.** Structural edits recompile, parameter
  edits don't — but a model an earlier version already fitted (its structure, its bounds, as many
  starts) is refused a wasted refit, never served from a fit-result cache (there isn't one). A
  refit is a `make_changes` without a model route, and a new version.
- **Fit inspection is SQL, not a growing menu.** A new way to look at a fit should be a
  `query_data` query over the DuckDB tables, not a new bespoke tool.
- **Comparisons must be valid before they're reported.** A commit that isn't nested in what
  it's compared against is flagged, not silently ranked by score.
- **One score, named, on one scale.** Models are ranked by a complexity-penalised score of the
  form `2·nll + penalty` — `bic` by default; `caic`, `aic`, `aicc`, `hqc` or `tic` (Takeuchi,
  charging the effective parameter count `k_eff = tr(J·H⁻¹)` the server computes) via
  `--criterion`. Every fit reports every score plus `criterion`/`criterion_value`, and every
  gate — new best, plateau stop, de-dup, merge price, the harness judge — reads that one
  value, so they cannot disagree; canonical BIC is recorded on every run regardless, and
  `result.json` carries the whole table. Named penalties and nothing between them: the fixed
  effect-size thresholds carry over when the penalty is swapped, not when it is scaled. See
  [`src/petab_mcp/criteria.py`](../src/petab_mcp/criteria.py) before adding one.
- **The estimation scale is the server's.** PEtab v2 dropped `parameterScale`, so the server keeps
  the column as an extension of the parameter table and hands it to pyPESTO's v2 importer as its
  `parameter_scales`, which puts AMICI's simulator on it too — every pyPESTO problem is built
  through `fitting.pypesto_problem`, never handed to pyPESTO linear. A problem that states a
  prior is refused at load: the objective is the likelihood the criterion scores.
- **A statement says everything its rate reads.** On the `statements` route a row is a plain INDRA
  statement, the claim, and its binding the maths behind it, the two given apart under the row's
  prefix (`statements=["r1: RAF phosphorylates MEK"], bindings={"r1": "two_step kf=k_on"}`), so a
  rate (a `scheme`'s, a joint `rate`) reads only the agents the statements name: their roles and the
  partners they are written bound or not bound to. What drives a reaction without taking part in it
  is a row of its own, joined: one binding over rows that link up (`bindings={"s+r1": ...}`) folds
  them into one rate law of the row joined last. Which rows are steps of that reaction is linear
  algebra: the last row, each row feeding a step a form it takes (in a state the row changes, or
  made new), and each making what a step makes alike; their reactions on the forms the rows write
  (from the one the model starts a molecule in, where no row makes it new) are a stoichiometric
  matrix, and every elementary flux vector through the last row gives the one net reaction they
  compose into (drawing on what the model starts with only where no row makes it from anything else:
  `S -> Dd`, `Dd -> S` beside `A -> S`, `S -> P` compose into `A -> P`; `M + M -> D`, `D -> M + X`,
  `X -> P` into `M -> P`), per turn of it, scaled to whole
  molecules, what goes round left out to drive it (E of `E + S -> ES`, `ES -> E + P`), each molecule
  in every state the rows write it in but one the forms it stands for differ in (S of `S -> P by K`
  beside `S{pS5} -> P by J`). What the last row makes is its own (a row taking it after is
  downstream); a complex is used up whole, at any depth, a partner its row names let go (`A binds
  B`, `A{!B} -> X + B` compose into `A -> X`). A step turns with the reaction, so drives it up.
  Every other row drives that reaction, an input, unless it makes it a second way (below): a row
  that changes an activity (an activation, an inhibition, a GEF, a GAP), its state left off, of the
  reaction's enzyme, or of what the reaction takes where its row writes it (`C{activity:on} -> B`;
  `F inhibits C` changes nothing for `C -> B`), activated as its activators write it: `X activates
  K{pS5}` leaves `K{pS5}`; a way back, the rows of a loop changing nothing off the
  ways through turning back those on them (a phosphatase beside its kinase, in one row or two; `C ->
  A` beside `A -> B`, `B -> C` before `C -> P`; both, cycling what the last row takes, before
  `S{-pS1} is degraded`; off the reaction's way, a row undoing another as both are written, whose
  product no third row takes or reads, PTEN beside PI3K, not NF1 binding `RAS{gtpbound:on}` beside
  its release of `RAS{gtpbound:off}`, by a bond or through a complex, though a GEF turns `gtpbound`;
  of either, never the row joining molecules, which the rest take apart, so `S + X -> SX`, `SX -> S
  + X` beside `S -> P by K` read X, nor one making what the last row makes of what is not made back
  of it, a source;
  with no subject, driven by what goes round it, as by a catalyst (F of `F + S{pS1} -> FS`, `FS -> F
  + S{-pS1}`), or with none, RAS turning itself off or a complex coming apart, left to the
  constant); a drain or a competitor of what a step takes; a loop beside the ways through making
  none of what the reaction makes (LDH's `PYR + NADH -> LAC + NAD` beside GAPDH's `G3P + NAD -> BPG
  + NADH` before MDH1's `OAA + NADH -> MAL + NAD`; one whose net is the reaction's own is another
  way through it, IDH2's `ICT + NADP -> AKG + NADPH` and NNT's `NADPH + NAD -> NADP + NADH` beside
  IDH3's `ICT + NAD -> AKG + NADH`); a source of what goes round, as of the catalyst `by K` names
  (`X increases K` beside `K + S -> KS`, `KS -> K + P`); a row turning only on a detour, a way
  through making what one with fewer of its rows makes (K's phosphorylation of S, undone before
  J's). "RAF phosphorylates MEK" and "MEK{p} phosphorylates ERK" coarse-grain into ERK's
  phosphorylation, MEK folded away, read in the rate or not at all, RAF read; "A becomes B" and "B
  becomes C" into A becoming C; two phosphorylations of one molecule, the second row's `S{pS1}`,
  into one step; ALDO's `F16BP ->
  DHAP + G3P` and TPI's `DHAP -> G3P` before GAPDH's `G3P + NAD -> BPG + NADH` into `F16BP + 2 NAD
  -> 2 BPG + 2 NADH`; `EGF binds EGFR` before `EGFR{!EGF} autophosphorylates` into `EGF + EGFR ->
  EGFR{!EGF, pY1068}`. What control rows of the binding turn off, no row turning it on nor a step
  making it off, starts on (C of `F inhibits C` before `C{activity:on} -> B`). A form a chain folds
  away is formed nowhere, so nothing else in the model may make or need it, nor a seed bind the
  members of a folded binding, from any side or in part; a control row folds no form away. No
  enzyme stays in the rule, and read nowhere its amount is no longer followed, so no other rule may
  make, take away or read it as a species (another binding's folded rows are its own), nor a seed
  start it at what the conditions set or in no form its rows take, nor anything change the states
  the last row writes on it, which must then be the ones it starts in (its activity, turned by a
  control row, may still be modelled elsewhere).
  Every row before the last is a step of the reaction, or lies on a path of influence from something
  the rate reads (by its role) to the last row, else nothing in the binding would change without it:
  RAF -> MEK -> ERK reads RAF, a phosphatase beside its kinase is read beside it, `X activates E`
  and `X increases K` read X. One input a row needs, however many it has, that a path leads on from
  (HK or ATP of `HK{-pH1} + ATP -> HK{pH1} + ADP`, and then the `HK{pH1} + RR{-pD1} -> HK{-pH1} +
  RR{pD1}` it leads into; K, not C, of `K dephosphorylates C at S1` beside `C{-pS1} -> A`); a step
  needs none, its catalyst left to the constant or read (the E of `E + S -> ES`, `ES -> E + P`; one
  both steps share is read as the last row's), and BioNetGen multiplies the rate by what the
  reaction takes, nothing else in: an enzyme is in it where it is read. What
  a row acts by is its subject; else what it takes that no other row but a way back makes (S of
  `S{-pS1} -> W` beside a phosphatase and before `K phosphorylates S at S1`; both of `S binds S`,
  signed as holding S back; E of `ES is degraded` beside `E + S -> ES`, `ES -> E + P`), but, beside
  another, one going round the reaction, or one a further row reads bound to or free of the rest,
  which it acts on (`X binds K` then `K{!X} phosphorylates M` reads X, `sorafenib binds RAF` then
  `RAF{~sorafenib}` sorafenib). A row no path leads on from, a drain, is driven where what it acts
  by is read, or, acting by nothing of its own (`ANG1 -> ANG2` after `AGT -> ANG1 by REN`), where a
  row making what it takes is; one with neither is bound apart. What acts stands for no row making
  it as it acts: `K phosphorylates M at S1`, `M{pS1} inhibits K` before `M{pS1} phosphorylates E at
  S2` read K, for the row making M{pS1}, and M, for its inhibition, on no path from K. RAF -> MEK ->
  ERK reads RAF, and `M moves` then `M{@nucleus}` reads M, the move's only cause. Each input's sign
  is the one the rate shows, and what more of it does to the reaction must support it
  (`influence.Network`; of a molecule the reaction uses up, only through a row it catalyses or that
  binds it). Each row is built alone by mass action, in whatever order the rows are written, and
  reads each molecule as it writes it, its enzyme or controller too, any state it leaves out in any
  value: `RAF phosphorylates MEK at S218` drives `MEK{pS218} -> X` and `MEK{pS218} phosphorylates
  ERK at T185`, not either with MEK bare, which is refused naming the forms to write. Activity alone
  is read unwritten: an enzyme or controller whose activity another row but the last turns acts
  active (`EGF activates EGFR` before `EGFR phosphorylates SHC at Y317`). BioNetGen expands the rows
  into one reaction network, no complex holding a molecule more often than a row writes one in it
  (twice, where any dimerises): each molecule as it starts, each other form a row takes that none
  makes, and what is made of them without undoing what the reaction makes. More or less of a form
  turns the reactions taking it faster or slower, by how many of it they take, an enzyme on every
  form its row takes at once, and that changes every form by their columns of the stoichiometric
  matrix, using up no more than came; so a change passes from row to row, each once, on to what the
  reaction makes: `AKT phosphorylates BAD at S136` leaves less BAD{-pS136} for `BCLXL binds
  BAD{-pS136}`, so less BAD{!BCLXL} for `PKA phosphorylates BAD{!BCLXL} at S155`. An input whose
  changes only ever leave more of all a turn of the last row makes (of any, where the reaction makes
  them in its other steps) is an activator, one whose only ever leave less of any an inhibitor, and
  one working both ways is unsigned. Beside something else, what it leaves inactive (K of
  `K{activity:on} + C{activity:off} -> K{activity:off} + C{activity:on}`) is not what it makes, nor
  what a row driving it makes without the rest (the ADP of two kinases, which compete for ATP); a
  last row making nothing, whatever its steps make, is asked for what is gone by any row taking away
  all it takes, in a form it or a step takes (`K decreases A{pS1}` drives no loss of A{-pS1}). So
  the sign comes from what the rows do, never from their types: a second source of what the last row
  makes raises it, a phosphatase beside its kinase, a conversion back, a drain or a competitor for
  what it takes lowers it. A molecule working both ways is unsigned (K of `K phosphorylates S at S1`
  beside `K{-pT5} dephosphorylates S at S1`; LYN, spending the ATP SYK needs), but coming back round
  a loop to itself it tells nothing more (M of `K phosphorylates M at S1`, `M{pS1} inhibits K`). A
  degraded molecule lets go what it is bound to, in the model as here, so IKK, degrading NFKB's IKB,
  is an activator; but the copy of itself a `nondepleting` ligand left on it goes with it. The rows
  a change passes on its way are those its input stands for, a row turning as fast on other forms
  handing it on (`ERK moves from cytoplasm to nucleus` takes the ERK `MEK phosphorylates
  ERK{@cytoplasm} at T185` marked to `ERK{@nucleus, pT185}`); what a row only gives back drives
  nothing, nor does what two steps of the reaction both use up, as each asks for it (IDH2 with NNT,
  another way to turn ICT and NAD into AKG and NADH, is an activator beside IDH3; PI3K, marking the
  PIP2 of AKT{!PIP2}, uses none of it up). A row whose changes never reach the last (a drug binding
  a target the next row takes bound or free alike, a control row acting only on the product) is
  refused. A chain of more forms than are followed (`influence._MOST_SPECIES`) has its inputs
  unsigned and no row refused, and the edit says so. A row feeds another only on the reaction's way,
  composing into it or making the next catalyst, and only with what it makes, as it makes it. A
  claim the maths would drop is refused: a folded row whose effect nothing in the rate carries, a
  folded row taking or acting in a form, or a partner bound, that no row that fires forms and
  nothing seeds (alone it never fires; a row carrying a bond, or folded beside it, forms none, and
  rows feeding each other's catalysts fire only once a seed starts them; a seed of a complex counts
  from either side), a row that changes nothing, a conversion leaving unwritten a state its taken
  form writes, a row driven by what a composed step makes, a driver in a form the reaction does not
  have, a rate reading a form folded away or one nothing forms, a molecule a row makes new with its
  location unwritten that the model starts elsewhere than the chain's rows place it (a row outside
  the chain naming the cytoplasm; a seed or a readout places nothing, a move with no `from` leaves
  the cytoplasm, as INDRA moves it, and one with a `from` starts it there), an input the reaction
  takes whose read does not move its net rate or moves it against its sign (S of `S inhibits K`, `K
  phosphorylates S`, read in any step as an amount apart from the S taken; an input of several rows
  by the signs of all; what only steps feed, S of `S -> I by E`, `I -> B by K`, claims none), a
  composite's rate reading what its steps make and use up, a folded row taking away a molecule the
  rate reads that a row outside the binding makes (it would only build up), steps that are not one
  reaction (two ways through the last row with two nets, or rows on none of them making some of what
  it makes from something else too, whatever reads what they make beside it, as `S -> P by J` beside
  `S -> P + Q by K` or, going round a loop, `X + NADH -> MAL + NAD` with GAPDH beside MDH1, not `J
  increases P`, nor HK1's `GLC + ATP -> G6P + ADP` beside HK2's `GLC -> G6P`, changing its molecules
  as a way does, nor a row spending a cofactor as it does on a change of its own, LYN's `ATP -> ADP`
  on FCER1G before SYK's on LAT, or one that changes nothing beside one that does; a row taking
  back, its state unwritten, what the last row makes, the rows going round making none of it: `E + S
  -> ES`, `ES -> E + S{pS1}`, write `S{-pS1}`; half a complex, one member of a homodimer turned; a
  trimer; a loop's row taking back, its state unwritten, what the loop makes, `S + ATP -> S{pS1} +
  ADP` on S{pS1}), a feedback row acting as what a row it feeds back on makes, a row driving the
  reaction through its own product, by its subject or by what it takes, but not by the catalyst of a
  step (read the product in a conversion's rate instead; no role of a modification reads it); a row
  putting back what another makes (a phosphatase beside its kinase, an inhibitor beside an
  activator) acts on the substrate, and only the states it does not put back count. A folded
  catalyst stands for the form its making rows take it in (`M{pS1}` that only `K phosphorylates
  M{mut:V600E}` makes is read as `M{mut:V600E}`). A joint binding takes a rate, never a scheme, nor
  one based on a scheme: the reaction it re-rates is one the server composes, the whole by default,
  or the one its `reaction` names among those the rows admit, a binding step read as driving it
  instead, its partner then an input (`EGFR -> EGFR{pY1068}`, EGF read), so each refusal above is
  checked once, on that; a scheme writes one row. Its base builds a reaction turning what the last
  row turns (not a binding alone, as `indra_interactions_only` builds a phosphorylation). Each input
  is signed on the net rate of the last row's reaction. An intermediate need not be read, but is
  signed too where the rate reads it, the same way (MEK, the A of `A -> B by U`, the RAF a drug
  binds). Where that rate cannot be read, nothing is claimed: each input is unsigned, and the
  warning says why. Every sign is read on the expanded reactions, mass action BioNetGen's; each such
  reading is kept and signed again on every version's bounds, a reversal refused and a sign that
  cannot be shown said. Each input is recorded as the kind the reaction's rate shows for every value
  of its names within their bounds: inhibited where it never rises with it, activated where it never
  falls, modulated where neither can be shown; a rate shown to move a way no path of the rows does
  is refused. That rate is the binding's one rule's as the model builds it, times what a turn of it
  makes of the product, expanded alone from one molecule of each pattern it takes, no form another
  row makes, its products absent. A direction counts where sympy proves it and the rate, read at
  points across its names' ranges, moves no other way; it is signed again whenever a row, a binding
  or a bound changes. An input that rate does not change with is refused: an input is a claim about
  the reaction of its chain's last row, so each claim keeps one meaning. Products stay absent in
  that rate, so an input that acts only with the product present (feedback through it,
  autoregulation, autocatalysis) does not move it either, and is refused saying so
  ([`statements`](../src/petab_mcp/statements.py), [`mechanisms`](../src/petab_mcp/mechanisms.py),
  [`regulation`](../src/petab_mcp/regulation.py)). A condition input the entity map does not map to
  an agent is no agent, so a row's binding may read it (`kf="k*dose"`) and the condition table says
  what it is, unless a seed of an agent at its id alone makes it that agent. Which inputs are agents
  is the problem author's call, made in the entity map, or the modeller's, made by such a seed; one
  mapped either way is read only as the agent it is.
- **A constraint is a claim the model must make.** A session may start with causal constraints
  (`--constraints`), statements rows without bindings, with `X does not affect Y` forbidding what it
  names; `make_changes` refuses a model that breaks one, a parameter edit included, since a bound
  can turn a regulator. Each is traced on the network the rows expand to, so a constraint rests on
  the maths, never on what the agent wrote, as the MSB 2023 paper traces a signal: every molecule
  gets a tag site, and BioNetGen expands the rows' model with the subject's molecules tagged and
  each rule handing a driver's tag to what it changes or makes, an input a chain implies as the
  kind its rate records ([`tracing`](../src/petab_mcp/tracing.py)); `activates` is about the forms
  the constraints declare active, never inferred from the agent's rows. Which way a model moves an
  object is not decidable from its structure once it has feedback, so a constraint holds wherever
  the trace moves it as claimed, whatever else the trace finds: that sign is the fit's to say
  ([`constraints`](../src/petab_mcp/constraints.py)). With `--constraint-updates any`,
  `set_constraints` replaces them for whoever drives the session, logged with whether it loosens or
  tightens them; a version a new set breaks keeps the verdicts it was committed under, but is
  flagged, cannot be restored and no longer ranks as the best.
- **A hardcoded constant is not free.** `k` is the estimated parameters plus every numeric
  literal in the model's math bar a few structural ones (each distinct value once — see
  [`src/petab_mcp/literals.py`](../src/petab_mcp/literals.py)), so freezing a fitted value costs
  what estimating it costs and there is no threshold to round past. A genuinely known constant
  ships as a fixed row: the problem author's call, not the agent's.
