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
  `scheme` reads only the agents the statements name: their roles and the partners they are written
  bound or not bound to. What drives a reaction without taking part in it is a row of its own,
  joined: one binding over rows that link up (`bindings={"s+r1": ...}`) folds them into one
  reaction, the agent's to write: a `scheme` of one `>>` rule (`enz_0() + sub_1(mod_1='off') >>
  enz_0() + sub_1(mod_1='on') @ k/(K + amount(enz_0))`), each role by its row's position, its
  molecule just as that row writes it (the A of `X activates A` before `A{activity:on} -> B` goes in
  as `obj`, not `obj_from`). The server writes and completes none of it. It checks that the reaction
  is its rows' reactions added up, each run forwards, in whatever order they are joined: BioNetGen
  expands the rows and the scheme's rule into one network, and a linear program on the rows' columns
  of its stoichiometric matrix answers for each reaction that rule runs
  (`influence.Reactions.add_up`; on a molecule in another state or bond than it adds up for, one a
  row beside the sum turns, it need not). The rows of a least such sum are the reaction's steps,
  folded into it; of several least sums, all (each of HK1 and HK2, both `GLC -> G6P`), and of the
  reactions it runs, only those no other needs fewer rows for (PRKACA and PPP2CA, turning the S259
  of RAF1 a scheme leaves out, are no steps of SRC's `RAF1{-pS259} -> RAF1{-pS259, pY341}`). A sum
  is one flux mode: no part of it balances alone what goes between its rows. So `A becomes B` and `B
  becomes C` are `A -> C`; two phosphorylations of one molecule, the second row's `S{pS1}`, one
  step; ALDO's `F16BP -> DHAP + G3P` and TPI's `DHAP -> G3P` before GAPDH's `G3P + NAD -> BPG +
  NADH` are `F16BP + 2 NAD -> 2 BPG + 2 NADH`; what goes round (E of `E + S -> ES`, `ES -> E + P`,
  whatever else ES turns into) is left out and may drive it; what a row leaves bound to a molecule
  it uses up is freed, unless the scheme uses it up too (APBB1 of `APBB1 binds APP`, `K
  phosphorylates APP{!APBB1} at S1`, `APP{pS1} -> CTF by BACE` drives `APP -> CTF`, or is taken by
  `APP + APBB1 -> CTF`). A scheme that is no such sum is refused with the nearest one there is, and
  so is one that is two sums (`X + S -> Y + P` of `X -> Y`, `S -> P`), one writing a state or bond
  of a molecule on one side only, one making a molecule new in a state left open or without the
  activity a row reads of it, one that takes what a row beside makes of what is there (a pool others
  turn round and round too), or does by other rows, none of it anything the reaction makes, that row
  no step of it (`B -> C` after `A -> B by J`, which would build with J an activator and A never
  used up, or `A -> B` after `J increases A`), and one beside a row making some of what it makes
  another way (`S -> P by J` beside `S -> P + Q by K`; `D -> C` beside `A -> C`, `C -> B`; a flux
  mode of its own that makes some of the product, however far before it it comes in, as PGM1's `G1P
  -> G6P` beside `GLC -> G6P -> F6P`, whatever other steps, drains or ways back there are; not HK1's
  `GLC + ATP -> G6P + ADP` beside HK2's `GLC -> G6P`, nor LYN's `ATP -> ADP` on FCER1G before SYK's
  on LAT). A row beside is judged on the forms that are there or the rows make, its molecules as the
  scheme writes them, a site it leaves out counting for nothing (K1's S1 beside `S -> S{pS2}`). A
  row that only binds, however written, may always drive the reaction instead of being its step, its
  partner an input (`EGFR -> EGFR{pY1068}`, EGF read, as well as `EGF + EGFR -> EGFR{!EGF,
  pY1068}`). Several rules, or a `|`, are rows bound apart. BioNetGen multiplies the rate by what
  the rule takes, an enzyme written on both its sides, in whatever spelling, among them, each
  species once, and by nothing else. A step turns with the reaction, so drives it up; its row on a
  molecule in another state than the scheme's reaction takes and leaves it in is a row beside it
  (`TAU binds SHC1` on TAU{pS9}, the scheme writing TAU{-pS9}, competes for SHC1). Every other row
  drives it, an input: a row that changes an activity (an activation, an inhibition, a GEF, a GAP),
  its state left off, of the reaction's enzyme, or of what the reaction takes where its row writes
  it (`C{activity:on} -> B`; `F inhibits C` changes nothing for `C -> B`), activated as its
  activators write it: `X activates K{pS5}` leaves `K{pS5}`; a way back, a row that with others of
  the binding leaves all it changes as it was, what it makes leading round to what it takes, that
  the reaction turns without and that no others close the loop without, whatever else it spends that
  no other row makes, or gives off that none takes (`A is degraded` only uses up the A of `J
  increases A`; a phosphatase beside its kinase, in one row or two, in states or in names; `C -> A`
  beside `A -> B`, `B -> C` before `C -> P`; PTEN beside PI3K, whose reaction, not PTEN's row, may
  spend ATP, and before PLC's `PIP2 -> DAG + IP3` as well; of rows it needs none of, never the one
  joining molecules, which the rest take apart, so `S + X -> SX`, `SX -> S + X` beside `S -> P by K`
  read X; MKP3's `ERKpp + H2O -> ERKp + PI`; not `E binds A` beside `A -> C`, which frees E again,
  as the two do just what the second does alone), with no subject driven by what goes round it, as
  by a catalyst (F of `F + S{pS1} -> FS`, `FS -> F + S{-pS1}`), or with none, RAS turning itself off
  or a complex coming apart, left to the constant (the decay of a side product, which changes
  nothing, is no way back); a drain or a competitor of what a step takes; a source of what goes
  round, as of the catalyst `by K` names (`X increases K` beside `K + S -> KS`, `KS -> K + P`). A
  loop beside a step whose net is the reaction's own is another way through it, its rows steps
  (IDH2's `ICT + NADP -> AKG + NADPH` and NNT's `NADPH + NAD -> NADP + NADH` beside IDH3's `ICT +
  NAD -> AKG + NADH`), what goes round it, as a step's enzyme, read or not (J of `J + S -> JS`, `JS
  -> J + P` beside `S -> P by K`, as of `S -> P by J`); one with another net competes (LDH's `PYR +
  NADH -> LAC + NAD` beside GAPDH's `G3P + NAD -> BPG + NADH` before MDH1's `OAA + NADH -> MAL +
  NAD`). Rows beside that turn what the reaction makes back into any of what it takes while changing
  anything else, or in other amounts (`P + P -> S` beside `S -> P`), are refused, whatever the rate:
  HK1's `GLC + ATP -> G6P + ADP` beside `G6P -> GLC by G6PC` spends ATP, which no rate of `G6P ->
  GLC` shows; so are PTEN's `PIP3 + H2O -> PIP2 + PI` and PKM's `PEP + ADP -> PYR + ATP` beside a
  kinase whose reaction spends ATP, and ADAM17's `EGFR -> ICD`, which frees GRB2, beside `GRB2 binds
  EGFR`. What control rows of the binding turn off, no row turning it on nor a step making it off,
  starts on (C of `F inhibits C` before `C{activity:on} -> B`). A form a chain folds away is not
  formed by it, so its own rate reads one, by name as by state, only where a row apart forms it or a
  seed declares it, or it is what the reaction itself makes; what else in the model makes, takes or
  reads one (a row phosphorylating the MEK that RAF -> MEK -> ERK folds away), or does with an
  enzyme the rate leaves out, is no claim of the binding's: it answers alike whatever stands beside
  it. A scheme writes each state its rows take the substrate in, but one a row beside turns
  (`S{-pS1, -pT2} -> P` for `K phosphorylates S at S1`, `S{pS1, -pT2} -> P`). Every row is a step of
  the reaction, or lies on a path of influence from something the rate reads (by its role) to it,
  else nothing in the binding would change without it: RAF -> MEK -> ERK reads RAF, a phosphatase
  beside its kinase is read beside it, `X activates E` and `X increases K` read X. One input a row
  needs, however many it has, that a path leads on from (HK or ATP of `HK{-pH1} + ATP -> HK{pH1} +
  ADP`, and then the `HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}` it leads into; K, not C, of `K
  dephosphorylates C at S1` beside `C{-pS1} -> A`); a step needs none, being no influence on the
  reaction but part of it, its catalyst left to the constant or read (the E of `E + S -> ES`, `ES ->
  E + P`; one the reaction makes too, E of `Y -> B + E`, `B -> D by E`), and BioNetGen multiplies
  the rate by what the reaction takes, nothing else in: an enzyme is in it where it is read. What a
  row acts by is its subject, and what a conversion gives back as it took it (K of `S + K -> SP +
  K`); else what it takes that no other row but a way back makes (S of `S{-pS1} -> W` beside a
  phosphatase and before `K phosphorylates S at S1`; both of `S binds S`, signed as holding S back;
  E of `ES is degraded` beside `E + S -> ES`, `ES -> E + P`), but, beside another, one going round
  the reaction, or one a further row reads bound to or free of the rest, which it acts on (`X binds
  K` then `K{!X} phosphorylates M` reads X, `sorafenib binds RAF` then `RAF{~sorafenib}` sorafenib;
  `K binds S` then `K{!S} phosphorylates S` reads K, S being acted on). A row no path leads on from,
  a drain, is driven where what it acts by is read, or, acting by nothing of its own (`ANG1 -> ANG2`
  after `AGT -> ANG1 by REN`), where a row making what it takes is; one with neither is bound apart.
  What acts stands for no row making it as it acts: `K phosphorylates M at S1`, `M{pS1} inhibits K`
  before `M{pS1} phosphorylates E at S2` read K, for the row making M{pS1}, and M, for its
  inhibition, on no path from K. RAF -> MEK -> ERK reads RAF, and `M moves` then `M{@nucleus}` reads
  M, the move's only cause. Each input's sign is the one the rate shows, and what more of it does to
  the reaction must support it (`influence.Network`; of a molecule the reaction uses up, only
  through a row it catalyses or that binds it). Each row is built alone by mass action, in whatever
  order the rows are written, and reads each molecule as it writes it, its enzyme or controller and
  what it writes them bound to too, any state it leaves out in any value: `RAF phosphorylates MEK at
  S218` drives `MEK{pS218} -> X` and `MEK{pS218} phosphorylates ERK at T185`, not either with MEK
  bare, which is refused naming the forms to write. Activity alone is read unwritten: an enzyme or
  controller whose activity another row turns acts active (`EGF activates EGFR` before `EGFR
  phosphorylates SHC at Y317`). BioNetGen expands the rows into one reaction network, no complex
  holding a molecule more often than a row writes one in it (twice, where any dimerises): what the
  reaction takes and makes, and all the rows make of these, forward and back; where that leaves a
  row nothing to take, what it takes too, followed back through the rows making it to forms none
  makes (ERK{pT185, -pY187} before `MEK phosphorylates ERK at Y187`, `ERK{pT185, pY187}
  phosphorylates ELK1 at S383`), or, round a loop, all its forms, none of them first. More or less
  of a form turns the reactions taking it faster or slower, by how many of it they take, an enzyme
  on every form its row takes at once, and that changes every form by their columns of the
  stoichiometric matrix, using up no more than came; so a change passes from row to row, each once,
  on to what the reaction makes: `AKT phosphorylates BAD at S136` leaves less BAD{-pS136} for `BCLXL
  binds BAD{-pS136}`, so less BAD{!BCLXL} for `PKA phosphorylates BAD{!BCLXL} at S155`. An input
  whose changes only ever leave more of some of what the reaction makes and less of none is an
  activator, one whose only ever leave less of some and more of none an inhibitor (using a product
  up slows nothing, but by a step, a way back or a row that turns without the product too), one that
  changes none of it signed as it turns a step faster or slower, and one working both ways is
  unsigned: a row taking a form and a later row making it anew are two ways (PLCG of `PIP2 -> DAG +
  IP3 by PLCG`, `DAG increases PIP2` before `PIP2 -> PIP3`). So is one raising one product and
  lowering another, through a product too (RHOA of `RHOA activates DGKA`, `PA inhibits ITPKA` for
  `PIP2 -> PA + IP4`). Beside something else, what it leaves inactive (K of `K{activity:on} +
  C{activity:off} -> K{activity:off} + C{activity:on}`) is not what it makes, nor what some of the
  rows make without another of these, and not that without it, using up nothing its steps and their
  ways back hand each other (the ADP of two kinases, which compete for ATP, or of PFKL's `F6P + ATP
  -> FBP + ADP`: ALDOA's `FBP -> DHAP + G3P`, a step on every way through, is an activator, FBP1's
  way back `FBP -> F6P + PI` an inhibitor; the BPG GAPDH makes with LDH, and no MAL); a reaction
  making nothing is asked for what is gone by any row taking away all it takes, in a form it or a
  step takes (`K decreases A{pS1}` drives no loss of A{-pS1}). So the sign comes from what the rows
  do, never from their types: a second source of what it makes raises it, a phosphatase beside its
  kinase, a conversion back, a drain or a competitor for what it takes lowers it. A molecule working
  both ways is unsigned (K of `K phosphorylates S at S1` beside `K{-pT5} dephosphorylates S at S1`;
  LYN, spending the ATP SYK needs), but coming back round a loop to itself it tells nothing more (M
  of `K phosphorylates M at S1`, `M{pS1} inhibits K`). What the reaction makes acts on it as
  anything else does: `S{pS1} inhibits K` before `K phosphorylates S at S1` reads S{pS1}, an
  inhibitor. A degraded or converted molecule lets go what it is bound to, unless its row writes it,
  so IKK, degrading NFKB's IKB, is an activator, and `A + B -> A{!B}` changes nothing for `A -> K +
  B` and `B binds D`; but the copy of itself a `nondepleting` ligand left on it goes with it. The
  rows a change passes on its way are those its input stands for, a row turning as fast on other
  forms handing it on (`ERK moves from cytoplasm to nucleus` takes the ERK `MEK phosphorylates
  ERK{@cytoplasm} at T185` marked to `ERK{@nucleus, pT185}`), and signed by it where the reaction
  makes one of those forms (EGF of `EGF activates EGFR` and `EGFR phosphorylates GRB2 at Y209`
  before `GRB2{pY209} binds EGFR`, unsigned where the scheme binds inactive EGFR); what a row only
  gives back drives nothing, nor does what two steps of the reaction both use up, as each asks for
  it (IDH2 with NNT, another way to turn ICT and NAD into AKG and NADH, is an activator beside IDH3;
  PI3K, marking the PIP2 of AKT{!PIP2}, uses none of it up). A row whose changes never reach it (a
  drug binding a target the next row takes bound or free alike, a control row acting only on the
  product) is refused. A chain of more forms than are followed (`influence._MOST_SPECIES`) has its
  inputs unsigned and no row refused, and the edit says so; one of more than the check can list is
  refused. A row feeds another only on the reaction's way, composing into it or making the next
  catalyst, and only with what it makes, as it makes it. A claim the maths would drop is refused: a
  folded row whose effect nothing in the rate carries, a row that changes nothing, a conversion
  leaving unwritten a state its taken form writes, a rate reading a form nothing outside the binding
  forms (one the reaction makes too, a row apart forms: SPRY{pY55} by the ERK it slows), a molecule
  a row makes new with its location unwritten that the model starts elsewhere than the chain's rows
  place it (a row outside the chain naming the cytoplasm; a seed or a readout places nothing, a move
  with no `from` leaves the cytoplasm, as INDRA moves it, and one with a `from` starts it there), an
  input the reaction takes whose read does not move its net rate or moves it against its sign (S of
  `S inhibits K`, `K phosphorylates S`, read in any step as an amount apart from the S taken; an
  input of several rows by the signs of all; what only steps feed, S of `S -> I by E`, `I -> B by
  K`, claims none), a composite's rate reading what its steps make and use up, and a scheme that is
  no sum of its rows' reactions (above); a row putting back what another makes (a phosphatase beside
  its kinase, an inhibitor beside an activator) acts on the substrate, and only the states it does
  not put back count. A form a folded row takes that nothing forms is the model's matter: only a
  rate reading it, or a scheme taking it, is refused. Each input is signed on the net rate of the
  scheme's reaction. An intermediate need not be read, but is signed too where the rate reads it,
  the same way (MEK, the A of `A -> B by U`, the RAF a drug binds). Where that rate cannot be read,
  nothing is claimed: each input is unsigned, and the warning says why. Every sign is read on the
  expanded reactions, mass action BioNetGen's; each such reading is kept and signed again on every
  version's bounds, a reversal refused and a sign that cannot be shown said. Each input is recorded
  as the kind the reaction's rate shows for every value of its names within their bounds: inhibited
  where it never rises with it, activated where it never falls, modulated where neither can be
  shown; a rate shown to move a way no path of the rows does is refused. That rate is the binding's
  one rule's, times what a turn of it makes of the product, expanded alone from one molecule of each
  pattern it takes, no form another row makes, its products absent but where the rate reads them. A
  direction counts where sympy proves it and the rate, read at points across its names' ranges,
  moves no other way; it is signed again whenever a row, a binding or a bound changes. An input that
  rate does not change with is refused: an input is a claim about its binding's reaction, so each
  claim keeps one meaning ([`statements`](../src/petab_mcp/statements.py),
  [`mechanisms`](../src/petab_mcp/mechanisms.py), [`regulation`](../src/petab_mcp/regulation.py)). A
  condition input the entity map does not map to an agent is no agent, so a row's binding may read
  it (`kf="k*dose"`) and the condition table says what it is, unless a seed of an agent at its id
  alone makes it that agent. Which inputs are agents is the problem author's call, made in the
  entity map, or the modeller's, made by such a seed; one mapped either way is read only as the
  agent it is.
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
