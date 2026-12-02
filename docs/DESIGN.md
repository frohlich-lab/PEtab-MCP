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
  rate (a written `rate`, a `scheme`) reads only the agents the statements name: their roles and the
  partners they are written bound or not bound to. What drives a reaction without taking part in it
  is a row of its own, joined: one binding over rows that link up (`bindings={"s+r1": ...}`) folds
  them into one rate law of the row joined last. A row that changes an activity (an activation, an
  inhibition, a GEF, a GAP) is read as an input of that reaction, its state left off, and signed as
  INDRA signs it along the chain ("sorafenib inhibits RAF" before "RAF phosphorylates MEK":
  inhibited by sorafenib), whether it acts on the reaction's enzyme or on what the reaction takes;
  on the state the reaction turns, up where it moves it the way the reaction turns it, down where
  against ("cetuximab inhibits EGFR" before "EGF activates EGFR": inhibited by cetuximab), an
  activity of another type (a GAP's GTP) being another site, which the reaction takes;
  any other row is a step of the reaction it feeds: "RAF phosphorylates MEK" and "MEK
  phosphorylates ERK" coarse-grain into ERK's phosphorylation, MEK folded away, read in the rate or
  not at all, RAF in the rate or a reactant; "A becomes B" and "B becomes C" into A becoming C; two
  phosphorylations of one molecule, or their removal, into one step. A form a chain folds away is
  formed nowhere, so nothing else in the model may make or need it; a control row folds no form
  away, but the enzyme it acts on leaves the rule, and read nowhere its amount is no longer
  followed, so nothing else may make, take away, seed or read it as a species, nor change the
  states the last row writes on it, which must then be the ones it starts in (its activity, turned
  by a control row, may still be modelled elsewhere). A binding's partner (the ligand) read
  in the rate is an input too, as is what a row with no subject converts on. A row feeds another
  only on the reaction's way, composing into it or making the next catalyst, and only with what it
  makes, as it makes it; two kinases of one site, or a kinase after its phosphatase, act side by
  side. A claim the maths would drop is
  refused: a folded row whose effect nothing in the rate carries, a row that changes nothing, a row
  driven by what a composed step makes, a driver in a form the reaction does not have, a rate
  reading a form folded away or one nothing forms, an input the reaction takes whose read does not
  move the rate or moves it against its sign, one molecule entering twice, a row feeding back through the
  reaction's own product, by its subject or by what it takes (read the product in the last row's
  rate instead). A scheme folds a row it writes no step for, reading its input as an amount or
  binding it as a molecule (sorafenib sequestering RAF); it composes nothing, so no rule makes what
  a folded row makes, and a rule taking it never fires. Each written step feeds the nearest rows it
  drives: their rules take what it changes in the form it makes, or, where it drives them down, the
  form it takes away; a control row's step turns its object's activity alone, its subject binding
  it or not. A step uses up nothing a later row takes unless that row makes the same change. A
  scheme's chain is read as one reaction: its net rate holds what the chain takes from outside and
  each written step's subject at its conserved total, and solves what the steps make, so each
  subject and input is signed by its total effect on the whole chain at equilibrium, a way back it
  speeds or a reaction it slows beside its own claim included. The steps are solved block by
  block, each block of forms a reaction changes together before the blocks it only catalyses
  (MEK{pS218} before ERK's step), so a cascade has that rate too. Where the total effect is shown
  nil (a step nothing undoes fixes the chain's flux: E3, and a drug on it, do not move it), each is
  signed by its direct effect: on the net rate of each written row's own reaction, on the rules
  that run no other row's claim with that row's subject in them, its reactants held as a lone
  row's are, times the sign that row drives the chain with. Where the chain has no such rate (a
  Michaelis–Menten step, a dimer, a feedback between tiers, nothing left at steady state), nothing
  is claimed: each input is unsigned, and the warning says why. Every sign is read
  on the expanded reactions, as the net rate is: mass action and the way each runs are BioNetGen's;
  each such reading is kept and signed again on every version's bounds, as the net rate is, a
  reversal refused and a sign that cannot be shown said. Each input is recorded as the kind the reaction's rate
  shows for every value of its names within their bounds: inhibited where it never rises with it,
  activated where it never falls, modulated where neither can be shown, or where the reaction has
  no one net rate; a rate shown to move against
  the chain's sign is refused, since a reactant raises the rate and an input that lowers it is read
  in it. That rate is the row's net rate as the model builds it, read off the reactions its rules
  make in the whole model's expansion: the row's own agents, the states other rows give them and its
  bindings, its intermediates steady and its products absent, since where a step sits decides which
  way its own rate moves the reaction. A direction counts where sympy proves it and the rate, read
  at points across its names' ranges, moves no other way; it is signed again whenever a row, a
  binding or a bound changes. An input neither that rate nor any row's own changes with, acting
  only on a step they cannot see (a product's degradation, a complex coming apart), is refused,
  pointing to that step's own row: an input is a claim about the reaction of its chain's last row, so each claim keeps one
  meaning. Products stay absent in that rate, so an input that acts only with the product present
  (feedback through it, autoregulation, autocatalysis) does not move it either, and is refused
  saying so
  ([`statements`](../src/petab_mcp/statements.py), [`mechanisms`](../src/petab_mcp/mechanisms.py),
  [`regulation`](../src/petab_mcp/regulation.py)).
  A condition input the entity map
  does not map to an agent is no agent, so a row's binding may read it (`kf="k*dose"`) and the
  condition table says what it is, unless a seed of an agent at its id alone makes it that agent.
  Which inputs are agents is the problem author's call, made in the entity map, or the modeller's,
  made by such a seed; one mapped either way is read only as the agent it is.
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
