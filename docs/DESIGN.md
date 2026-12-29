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
  bound or not bound to. The maths holds every state the statement writes on those agents in turn: a
  row bound to a mechanism whose rules drop one (INDRA's policies read `RAF{!SRC{pY419}}` as RAF
  bound to any SRC) is refused, naming the state and the entries that hold it.
  What drives a reaction without taking part in it is a row of its own,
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
  is one flux mode, not several turns of it (`2 A -> 2 C` of `A -> B`, `B -> C`): no part of it
  balances alone what goes between its rows; a part of a turn will do, never more than one (`A -> B`
  of `A + A -> D`, `D -> B + B`, not `3 A -> 3 B`).
  So `A becomes B` and `B becomes C` are `A -> C`; two phosphorylations of one molecule,
  the second row's `S{pS1}`, one step; a GAP's row on RAC1 before `RAC1{gtpbound:off} + ARHGDIA ->
  RACGDI` a step of `RAC1{gtpbound:on} + ARHGDIA -> RACGDI`, as a conversion's is; ALDO's `F16BP ->
  DHAP + G3P` and TPI's `DHAP -> G3P` before
  GAPDH's `G3P + NAD -> BPG + NADH` are `F16BP + 2 NAD -> 2 BPG + 2 NADH`; what goes round (what a
  loop cannot start without: E of `E + S -> ES`, `ES -> E + P`, whatever else ES turns into; NAD,
  not the PYR made with NADH) is left out and may drive it; what a row leaves bound to a molecule it
  uses up is freed, unless the scheme uses it up too, and the row something the scheme names (APBB1
  of `APBB1 binds APP`, `K phosphorylates APP{!APBB1} at S1`, `APP{pS1} -> CTF by BACE` drives `APP
  -> CTF`, or is taken by `APP + APBB1 -> CTF`). A scheme that is no such sum is refused with the
  nearest one there is, and so is one that is two sums (`X + S -> Y + P` of `X -> Y`, `S -> P`), one
  writing a state or bond of a molecule on one side only, one making a molecule new in a state left
  open or without the activity a row reads of it, one that takes what a row beside makes of what is
  there (a pool others turn round and round too; not what is made of what it takes, the HSC of
  `CXCL12 + HSC -> CH`, `CH -> CQ + MPP`, `CQ -> CXCL12 + HSC` beside `HSC -> MPP`), or does by
  other rows, none of it anything the
  reaction makes, that row no step of it (`B -> C` after `A -> B by J`, which would build with J an
  activator and A never used up, or `A -> B` after `J increases A`), and one beside a row making
  some of what it makes another way (`S -> P by J` beside `S -> P + Q by K`; `D -> C` beside `A ->
  C`, `C -> B`; XFP's `X5P + PI -> G3P + ACP` beside TKT's and TPI1's `R5P + X5P -> S7P + DHAP`,
  making the DHAP alone, by a step; a flux mode of its own that makes some of the product, however
  far before it it comes in, as PGM1's `G1P -> G6P` beside `GLC -> G6P -> F6P`, whatever other
  steps, drains or ways back there are, and whatever what it gives off beside that goes into, `Q +
  P -> W` after `X -> P + Q`; not where all it uses beside is a drain's, INH of `INH + DHAP ->
  INHD` with `IL6 increases FBP`; nor HK1's `GLC + ATP -> G6P + ADP` beside HK2's `GLC -> G6P`, nor
  LYN's `ATP -> ADP` on FCER1G before SYK's on LAT). A row beside is judged on the forms that are
  there or the rows make, its molecules as the scheme writes them, a site it leaves out counting for
  nothing (K1's S1 beside `S -> S{pS2}`). A row that only binds, however written, may always drive
  the reaction instead of being its step, its partner an input (`EGFR -> EGFR{pY1068}`, EGF read, as
  well as `EGF + EGFR -> EGFR{!EGF, pY1068}`). Several rules, or a `|`, are rows bound apart.
  BioNetGen multiplies the rate by what the rule takes, an enzyme written on both its sides, in
  whatever spelling, among them, each species once, and by nothing else. A step turns with the
  reaction, so drives it up; its row on a molecule in another state than the scheme's
  reaction takes and leaves it in is a row beside it (`TAU binds SHC1` on TAU{pS9}, the scheme
  writing TAU{-pS9}, competes for SHC1), as is one on a form of what it makes that the steps alone
  never make (P{pT2}, which only J makes, of `S() >> P(T2='u', S1='p')`). On a form of what it
  takes that the scheme does not write, a step's row is none of the reaction, and no row drives it
  by that alone (`BTRC decreases CTNNB1{pS33}`, beside `CTNNB1 -> CTNX by CREBBP` and `GSK3B
  phosphorylates CTNNB1 at S33`, where the scheme takes CTNNB1{-pS33}; it does where that takes
  CTNNB1).
  Every other row drives it, an input: a row that changes an
  activity (an activation, an inhibition, a GEF, a GAP), its state left off, of the reaction's
  enzyme, or of what the reaction takes where its row writes it (`C{activity:on} -> B`; `F inhibits
  C` changes nothing for `C -> B`), activated as its activators write it: `X activates K{pS5}`
  leaves `K{pS5}`, and else as its conversion would (`X activates A` beside `A{activity:off} + ATP
  -> A{activity:on} + ADP by K` is another way through it);
  a way back, a row the reaction turns without, of a loop: the least rows whose
  reactions, all they hand each other balanced, each lead on round it, whatever else they spend that
  no other row makes, or give off that none takes (a phosphatase beside its kinase, in one row or
  two, in states or in names; `C -> A` beside `A -> B`, `B -> C` before `C -> P`; PTEN beside PI3K,
  whose reaction, not PTEN's row, may spend ATP, and before PLC's `PIP2 -> DAG + IP3` as well; of
  rows it needs none of, never the one joining molecules, which the rest take apart, so `S + X ->
  SX`, `SX -> S + X` beside `S -> P by K` read X; MKP3's `ERKpp + H2O -> ERKp + PI`; not `A is
  degraded` beside `J increases A`, nor `E binds A` beside `A -> C`, which frees E again), with no
  subject driven by what goes round it, as by a catalyst (F of `F + S{pS1} -> FS`, `FS -> F +
  S{-pS1}`), or with none, RAS turning itself off or a complex coming apart, left to the constant; a
  drain or a competitor of what a step takes; a source of what goes round, as of the catalyst `by K`
  names (`X increases K` beside `K + S -> KS`, `KS -> K + P`). A loop beside a step whose net is the
  reaction's own is another way through it, its rows steps (IDH2's `ICT + NADP -> AKG + NADPH` and
  NNT's `NADPH + NAD -> NADP + NADH` beside IDH3's `ICT + NAD -> AKG + NADH`), what goes round it,
  as a step's enzyme, read or not (J of `J + S -> JS`, `JS -> J + P` beside `S -> P by K`, as of `S
  -> P by J`); one with another net competes (LDH's `PYR + NADH -> LAC + NAD` beside GAPDH's `G3P +
  NAD -> BPG + NADH` before MDH1's `OAA + NADH -> MAL + NAD`). Rows beside that turn what the
  reaction makes back into any of what it takes while changing anything else, or in other amounts
  (`P + P -> S` beside `S -> P`), are refused, whatever the rate, but one only joining some of what
  it makes into what it takes, a step back in part (`X + Y -> XY` beside `XY -> W + X`): HK1's `GLC
  + ATP -> G6P + ADP` beside `G6P -> GLC by G6PC` spends ATP, which no rate of `G6P -> GLC` shows;
  so are PTEN's `PIP3 + H2O -> PIP2 + PI` and PKM's `PEP + ADP -> PYR + ATP` beside a kinase whose
  reaction spends ATP, and ADAM17's `EGFR -> ICD`, which frees GRB2, beside `GRB2 binds EGFR`; and
  rows making what it takes out of nothing, or another molecule, and handing back what of the
  product they use, in one row or two (`P -> P + S`, `P + X -> S + P`, or `F + P -> FP`, `FP -> F +
  P + S`, or `J increases P` with `P -> S`, beside `S -> P`). What
  the rows of the binding turn off, none turning it on nor a step making it off, starts on (C of `F
  inhibits C` before `C{activity:on} -> B`). A form a chain folds away, or only a way back of it
  makes, its rate may read or not, signed as any input (VAMP2 of
  `VAMP2 + STX1A + VES -> CIS + FUSED`, `CIS + ATP ->
  VAMP2 + STX1A + ADP by NSF`, and CIS), but not one its steps make of nothing, to which they then
  add nothing (CKS1 of `SKP2 + CKS1 -> SC` beside `E2F1 increases CKS1`: a rate of `SKP2 -> SC`
  reads E2F1, or `SKP2 + CKS1 -> SC` takes it, E2F1's row bound apart): what the model holds of
  it, as what else makes, takes or
  reads one, or does with an enzyme the rate leaves out, is no claim of the binding's, which answers
  alike whatever stands beside it. Only a state nothing in the model forms is refused, as one row's
  rate reading it is (SPRY{pY55}, no row marking SPRY). A scheme writes each state its rows take
  the substrate
  in, but one a row beside turns (`S{-pS1, -pT2} -> P` for `K phosphorylates S at S1`, `S{pS1, -pT2}
  -> P`). Every row is a step of the reaction, or lies on a path of influence from something the
  rate reads (by its role) to it, else nothing in the binding would change without it: RAF -> MEK ->
  ERK reads RAF, a way back is read beside whichever step is (G6PC of `G6P -> GLC by G6PC` beside
  HK1 or GPI), `X activates E` and `X increases K` read X. One that uses up or makes what the
  reaction is made through is read itself, no other doing the same standing for it (each of two
  drains of the product, or a drain and a copy of it, `P -> P + P by G`; a phosphatase of an
  intermediate and a drain of it). One input a row needs,
  however many it has, that a path leads on from (HK or ATP of `HK{-pH1} + ATP -> HK{pH1} + ADP`,
  and then the `HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}` it leads into; K, not C, of `K
  dephosphorylates C at S1` beside `C{-pS1} -> A`); a step needs none, being no influence on the
  reaction but part of it, its catalyst left to the constant or read (the E of `E + S -> ES`, `ES ->
  E + P`; one the reaction makes too, E of `Y -> B + E`, `B -> D by E`). What a row acts by is its
  subject, and what a conversion gives back as it took it (K of `S + K -> SP + K`); else, of what it
  takes, what no other row but a way back makes (S of `S{-pS1} -> W` beside a phosphatase and before
  `K phosphorylates S at S1`; both of `S binds S`, signed as holding S back; E of `ES is degraded`
  beside `E + S -> ES`, `ES -> E + P`), where any is left, neither what the reaction takes nor what
  acts in another row (`sorafenib binds RAF` then `RAF{~sorafenib} phosphorylates MEK at S218` reads
  sorafenib; `X binds K` then `K{!X} phosphorylates M` X or K; `K binds S` then `K{!S}
  phosphorylates S` reads K). A row no path leads on from, a drain, is driven where what it acts by
  is read, or, acting by nothing of its own (`ANG1 -> ANG2` after `AGT -> ANG1 by REN`), where a row
  making what it takes is, or that itself; one with neither is bound apart. What acts stands for no
  row making it as
  it acts: `K phosphorylates M at S1`, `M{pS1} inhibits K` before `M{pS1} phosphorylates E at S2`
  read K, for the row making M{pS1}, and M, for its inhibition, on no path from K. `M moves` then
  `M{@nucleus}` reads M, the move's only cause. Each input's sign is the one the rate shows, and
  what more of it does to the reaction must support it (`influence.Network`; of a molecule the
  reaction uses up, only through a row it catalyses or that binds it). Each row is built alone by
  mass action, and reads each molecule as it writes it, its enzyme or controller and what it writes
  them bound to too, and that to, any state it leaves out in any value: `RAF phosphorylates MEK at
  S218` drives
  `MEK{pS218} -> X` and `MEK{pS218} phosphorylates ERK at T185`, not either with MEK bare, which is
  refused naming the forms to write. Activity alone is read unwritten: an enzyme or controller whose
  activity another row turns acts active (`EGF activates EGFR` before `EGFR phosphorylates SHC at
  Y317`). A product counts in any state or bond the scheme does not write: beside `S -> P`, neither
  `P binds N` nor `K phosphorylates P at S1` takes any P from `S() >> P()`, so they drive nothing
  there, but do from `S() >> P(n=None, S1='u')`; and N keeps P from `P{~N} + M -> W`.
  BioNetGen expands the rows into one reaction network, no complex holding a molecule more
  often than a row writes one in it (twice, where any dimerises): what the reaction takes and makes,
  and all the rows make of these, forward and back; where that leaves a row nothing to take, what it
  takes too, followed back through the rows making it to forms none makes (ERK{pT185, -pY187} before
  `MEK phosphorylates ERK at Y187`, `ERK{pT185, pY187} phosphorylates ELK1 at S383`), or to a loop
  nothing else leads to, all its forms, none of them first; on a form none of this makes, no row
  turns. More or less of a form turns the reactions taking it faster or slower, by how many of it
  they take, an enzyme on every form its row takes at once, and that changes every form by their
  columns of the stoichiometric matrix, using up no more than came; so a change passes from row to
  row, each once, on to what the reaction makes: `AKT phosphorylates BAD at S136` leaves less
  BAD{-pS136} for `BCLXL binds BAD{-pS136}`, so less BAD{!BCLXL} for `PKA phosphorylates BAD{!BCLXL}
  at S155`. What a row does itself comes first. But an input is unsigned that drives the reaction
  the other way as well: by where another row it acts in leads, itself coming back from that (E of
  `X -> M by E`, `M + P -> W` beside `S -> P by E`; PLA2G4A of `PA -> LPA by PLA2G4A`, `PLA2G4A
  activates PLCG1` beside `PIP2 -> DAG + IP3 by PLCG1`, `DAG -> PA`; not GPI, which `G1P + GPI ->
  GPIX` only uses up), or by a row beside making or using up what a step acts by, in all its forms,
  whatever the rate reads (F of `P -> E by F` beside `S -> P by E`; not TT of `NADH -> NAD by TT`
  beside `S + NAD -> P + NADH`, `Q + NADH -> R + NAD`). A step works for the reaction, whatever it
  uses up (LPIN1 of `PA -> DAG by LPIN1` beside `PA activates PLCG1`, `PC -> DAG by PLCG1`; CS of `2
  ACCOA -> OAA`, which runs through `OAA + ACCOA -> CIT by CS`), and so does what turns it faster (K
  of `K activates CS`), whatever then uses up more of what it makes (K of `K activates ALDOA` before
  `DHAP -> GOLP`, `G3P -> BPG` and beside `GOLP + BPG -> LIPID`); but both ways where its row, on
  another form, takes what the reaction makes (P of `A -> X by P`, `X -> A{mut:V600E}`, which takes
  the A{mut:V600E} too, and not where it writes the form it takes; SRC of `EGFR binds EGFR`, `SRC
  phosphorylates EGFR{!EGFR} at Y845` for the dimer marked once), and nothing where it only clears a
  by-product (`Y is degraded`, for Y or what degrades it). Both ways too does any row, a step or
  beside, that takes what another way to all the reaction makes goes by, for any product, where
  further rows bring what it makes to what that way makes of it by another way still, without some
  row that one needs, and where it makes nothing else that way goes by, but what that only makes it
  of (G6PD of `G6P -> PGL by G6PD`, `PGL -> F6P by TALDO1` beside `G6P -> F6P by GPI`, for more or
  less F6P; L of `A -> B by L`, `B -> C by K` beside `A -> C by J`, and PP of `B -> A by PP` beside
  them, each for the other way, the slower or the faster, but PP against it without J's, as a
  phosphatase before the same kinases again; not GPI nor TALDO1, making the F6P both ways come to,
  nor HK1's `GLC + ATP -> G6P + ADP` beside HK2's `GLC -> G6P`, nor TT's `NADH -> NAD` beside `S +
  NAD -> P + NADH`, `Q + NADH -> R + NAD`, which turn that over; nor an enzyme that comes back, one
  row with those giving it back, K of `K + S -> KS`, `KS -> K + P` beside `S -> P`; nor one taking
  the product itself, IL2's `TEFF -> TMIT` before `TMIT -> TEFF + TEFF`; nor any of a reaction that
  makes nothing, K of `S -> I by K`, `I is degraded` beside `S is degraded`), and so does what
  drives it by that. A row beside using up what the reaction
  makes works against it (PP2A, and FBXW7 of `FBXW7 decreases CCNE1{pT380}`, beside `CDK2
  phosphorylates CCNE1 at T380`; G of `P + G -> PG` beside `S -> P by E`), one making it, all that
  one step makes of it but by-products, for it (J of `J increases P` beside `S -> P by E`, not `S ->
  P + Q by E`, which a drain of
  P alone still works against: more of one product is no more of the step making both; but IL6 of
  `IL6 increases G3P`, or of `IL6 increases BPG`, beside `FBP -> DHAP + G3P`, `DHAP -> GOLP`,
  `G3P -> BPG`, whose last step makes BPG alone); a row beside is told with those beside that take
  on what it makes, itself and on the way, each way they do, as one row would be (PTA of `ACETATE +
  ATP -> ACP + ADP by ACKA`, `ACP -> ACCOA by PTA` beside `PYR -> ACETATE`, `ACETATE -> ACCOA`, an
  activator, ACKA, taking the acetate, unsigned, `ACP + ADP -> ACETATE + ATP` beside them or not;
  TPI1 of `DHAP -> Y`, `Y -> G3P`, unsigned as in one row), but for those between them changing
  nothing the reaction does;
  its own way back alone changes nothing it is told by (CKB's `CRE + ATP -> PCR + ADP` beside
  `F6P + ATP -> FBP + ADP`, an inhibitor for the ATP, with `PCR + ADP -> CRE + ATP`, in one row or
  its enzyme's several, or without);
  what only gives back what a row beside took, of the product or of what the reaction takes, tells
  nothing of a molecule that does more elsewhere
  (ALA of `PYR -> ALA`, `ALA -> PYR` and `ALA inhibits PKM` beside `PEP + ADP -> PYR + ATP by PKM`,
  an inhibitor); rows
  beside that turn an enzyme between its forms, itself and the complexes they make of it, and give
  it back as it was are each read as the whole turnover, its net change by that enzyme, for what a
  row does itself, where it leads and what covers it, as one row would be (E of `K increases X`,
  `E + X -> EX`, `EX -> E + P`, as of `X -> P by E`; NS5B of `NS5B + RNA -> RC`, `RC -> NS5B + RNA +
  RNA` beside `DNA -> RNA by POLR2A`, an activator), a row only undoing another (`RC -> NS5B + RNA`)
  as changing nothing. Where anything else acts by one of these forms, or turns it, it sees that one
  used up by the row taking it, given back by the others (X of `E + X -> EX`, `EX -> E + Y` keeps E
  from `E + P -> W`, an activator beside `S -> P`); where it does by two, or the reaction holds or
  acts by one, or fewer of these rows do the same alone (DEC's, holding the XIAP that HTRA2 turns to
  XC, held or not), they are read as written; of
  those doing neither, one that, of what the product is made of on the way, runs steps back and uses
  things up works against it (LDH, the NADH of GAPDH and MDH1; PPP2CA, one mark of a FOXO3 three
  kinases mark), one that runs steps on and makes things for it (K of `S -> I + Q by K` beside `S
  -> I by J`, `I -> P by L`; not GSK3B, only turning
  CTNNB1{-pS33} into the CTNNB1{pS33} that `CTNNB1 -> CTNX by CREBBP` takes alike and `BTRC
  decreases CTNNB1{pS33}` removes, an inhibitor of `CTNNB1 -> CTNX`, nor PPP2CA, which turns it
  back, an activator), and
  one that does both tells nothing (TPI1 beside
  ALDOA's `DHAP + G3P -> FBP`, each made by a step; these are signs, with no amounts to add up: one
  against is not made up for by two for it), nor does making or using up what the reaction
  takes, but where the rest is both. An input acting by no such row, but by enzymes that it alone
  changes, has the sign of these (RHOA of `RHOA activates DGKA`, an activator as DGKA, a step, is,
  though `PA inhibits ITPKA` for `PIP2 -> PA + IP4`; H89 of `H89 inhibits CKB`, an activator beside
  PFKL's `F6P + ATP -> FBP + ADP`); one whose rows, with those taking what only they make, can
  between them only use up what the reaction is made of, however often each turns, works against it
  (RB1 of `GSH -> PA by RB1`, `PA -> GSH`, `PA + GSH -> MAL` beside `GSH -> IP3`). Any other is
  signed, along each path its
  changes take, by what the rows on it, turned faster or slower, change between them of what the
  reaction makes (SOCS3, slowing the JAK2 that marks the STAT3 a move takes, whatever the move then
  makes less of); one the reaction holds, in whatever complex (STAT3{!RAF1} of `STAT3{!RAF1}
  inhibits AKT1` beside `STAT3 -> SY by AKT1`), by the rows it acts in; one working both ways is
  unsigned
  (K of `K phosphorylates S at S1` beside `K{-pT5} dephosphorylates S at S1`; AKT of `AKT
  phosphorylates GSK3B at S9`, `GSK3B{pS9} activates GSK3B` before `GSK3B{-pS9} phosphorylates GYS1
  at S641`, as of `GSK3B{pS9} increases Y`, `Y -> GSK3B{-pS9}` for its second: how often a catalyst
  turns no row says, so what it makes and what was changed before it are told apart, and together
  only where they make all of several products).
  Beside something else, what it takes and leaves inactive (K of `K{activity:on} +
  C{activity:off} -> K{activity:off} + C{activity:on}`) is not what the reaction makes, nor what
  some of the rows make without another of these, and not that without it, leaving all its steps and
  their ways back hand each other as it was, by no source of it nor drain of that one or of what it
  is made of, a round again one row (not the GOLP
  of `FBP -> DHAP + G3P`, `DHAP -> GOLP`, for all that GAPDH uses up the G3P)
  (the ADP of two kinases, which compete for ATP, or of
  PFKL's `F6P + ATP -> FBP + ADP`: ALDOA's `FBP -> DHAP + G3P`, a step on every way through, is an
  activator, FBP1's way back `FBP -> F6P + PI` an inhibitor; the BPG GAPDH makes with LDH, and no
  MAL), but for the rows that use
  it up (BTRC, the IKBAP of `NI -> NFKB + IKBAP` made again by `NFKB + IKBA -> NI`, an inhibitor,
  as what activates it is, and what inhibits it an activator, though CUL3's
  `NFKB + IKBAP -> NX` then takes less NFKB; CKM's `ADP ->
  ATP` beside `F6P + ATP -> FBP + ADP`, as PTEN beside `PIP2 + ATP -> PIP3 + ADP`, but a step, so
  an activator, of `F6P -> FBP`) or lead to nothing else,
  and the inputs of these rows alone (not X of `X inhibits IKBKB` and
  `IKBUB -> IKBAP by X`, an inhibitor); a reaction making nothing is asked
  for its last steps, those leading on
  to no other (`CS ->
  SKP2` after `CDKN1B + SKP2 -> CS`; `K decreases A{pS1}` drives no loss of A{-pS1}). A change
  coming back round a loop to itself tells nothing more (M of `K phosphorylates M at S1`, `M{pS1}
  inhibits K`), nor does what a molecule uses up of itself (S of `F decreases S`, beside `K
  phosphorylates S at S1`). What the reaction makes acts on it as anything else does, but for itself
  alone: `S{pS1} inhibits K` before `K phosphorylates S at S1` reads S{pS1}, an inhibitor, K staying
  an activator; and an input that changed how much of it there is by then has its sign (E4P of `E4P
  inhibits GPI`, `G6P -> F6P by GPI` beside `GLC -> G6P by HK1`, `G6P inhibits HK1`, an activator).
  A molecule degraded, converted or become another lets go what it is bound to, but
  what a conversion writes there it takes along (`BAD{!BTRC} -> nothing`, not `TNF decreases
  BAD{!BTRC}`), so IKK, degrading NFKB's IKB, is an activator; but the copy of itself a
  `nondepleting` ligand left on it goes with it. The rows a change passes on its way are those its
  input stands for, a row turning as fast on other forms handing it on (`ERK moves from cytoplasm to
  nucleus` takes the ERK `MEK phosphorylates ERK{@cytoplasm} at T185` marked to `ERK{@nucleus,
  pT185}`; PTPN11, unmarking STAT3 in the cytoplasm, leaves the move as fast and the STAT3{@nucleus,
  pY705} it makes less); what a row only gives back drives nothing, nor does what two steps of the
  reaction both use up, as each asks for it (IDH2 with NNT, another way to turn ICT and NAD into AKG
  and NADH, is an activator beside IDH3; PI3K, marking the PIP2 of AKT{!PIP2}, uses none of it up).
  A row whose changes never reach it (a drug binding a target the next row takes bound or free
  alike) is refused, and so is a loss with no enzyme, where all it changes is the one thing it uses
  up, the product, whatever else uses that up, or what no other row makes, and what it turns that
  into is only used up: `E -> X`, `S -> Q`, `P -> X`, or `P is methylated at R2` before `L decreases
  P`, beside `S -> P by E`, but not `M + E -> X`, which M drives, nor `R is degraded` between `TF
  increases R` and `R increases PROT`. A chain of more forms than are followed
  (`influence._MOST_SPECIES`) has its inputs unsigned and no row refused, and the edit says so; one
  of more than the check can list is refused. A claim the maths would drop is refused: a conversion
  leaving unwritten a state its taken form writes, a molecule a row makes new with its location
  unwritten that the model starts elsewhere than the chain's rows place it (a row outside the chain
  naming the cytoplasm; a seed or a readout places nothing, a move with no `from` leaves the
  cytoplasm, as INDRA moves it, and one with a `from` starts it there), an input the reaction takes
  whose read does not move its net rate or moves it against its sign (S of `S inhibits K`, `K
  phosphorylates S`, read in any step as an amount apart from the S taken; so is one the reaction
  takes in no such form but a rate counts, S{pS5} of `S{pS5} inhibits K` in `amount(S)`; an input
  of several rows by the signs of all; what only steps feed, S of `S -> I by E`, `I -> B by K`,
  claims none); a row
  putting back what another makes (a phosphatase beside its kinase, an inhibitor beside an
  activator) acts on the substrate, and only the states it does not put back count. Where that
  rate cannot be read, nothing is claimed: each input is
  unsigned, and the warning says why. Every sign is read on the expanded reactions, mass action
  BioNetGen's; each such reading is kept and signed again on every version's bounds, a reversal
  refused and a sign that cannot be shown said. Each input is recorded as the kind the reaction's
  rate shows for every value of its names within their bounds: inhibited where it never rises with
  it, activated where it never falls, modulated where neither can be shown; a rate shown to move
  against what the rows do is refused. What the rows do and what the rate shows are found apart, and
  one function makes the kind and the refusal of the two (`regulation.decided`): where a binding's
  rows make too many forms to follow, the rate alone is told, and the answer says so. That rate
  is the binding's one rule's, times what a turn of
  it makes of the product, expanded alone from one molecule of each pattern it takes, no form
  another row makes, its products absent but where the rate reads them. A direction counts where
  sympy proves it and the rate, read at points across its names' ranges, moves no other way; it is
  signed again whenever a row, a binding or a bound changes. An input that rate does not change with
  is refused, and so is a molecule it reads that drives the reaction by no row (CUL1 of `CUL1 binds
  SKP1 binds SKP2` before an enzyme SKP2{!SKP1}): an input is a claim about its binding's reaction,
  so each claim keeps one meaning ([`statements`](../src/petab_mcp/statements.py),
  [`mechanisms`](../src/petab_mcp/mechanisms.py), [`regulation`](../src/petab_mcp/regulation.py)). A
  condition input the entity map does not map to an agent is no agent, so a row's binding may read
  it (`kf="k*dose"`) and the condition table says what it is, unless a seed of an agent at its id
  alone makes it that agent. Which inputs are agents is the problem author's call, made in the
  entity map, or the modeller's, made by such a seed; one mapped either way is read only as the
  agent it is.
- **A binding is the unit, of one row or several.** It is built once, as one emission holding its
  rows in its order, its reaction, rules, parameters, inputs and rate; a version records its rows
  and its bindings apart, each binding with what it built, and a constraint is credited to bindings,
  so neither which row is listed last nor a row's other bindings say anything of it. That record has
  a format of its own (`provenance.STATEMENTS_FORMAT`): one of another format is refused by name,
  its Antimony still read.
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
