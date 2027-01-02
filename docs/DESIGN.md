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
  LYN's `ATP -> ADP` on FCER1G before SYK's on LAT), or beside rows with nothing in common with its
  steps but what it makes, which they make as well: another reaction (`J increases P`, or `P -> X by
  F`, `X -> P by G`, beside `S -> P by E`; not with `X inhibits E` too, nor where they only copy it,
  `P -> P + P by J`, or use it up). A row beside is judged on the forms that are there or the rows
  make, its molecules as the scheme writes them, a site it leaves out counting for nothing (K1's S1
  beside `S -> S{pS2}`). A row that only binds, however written, may always drive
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
  it makes into what it takes, a step back in part (`X + Y -> XY` beside `XY -> W + X`): HK1's
  `GLC + ATP -> G6P + ADP` beside `G6P -> GLC by G6PC` spends ATP, which no rate of `G6P -> GLC`
  shows; so are PTEN's `PIP3 + H2O -> PIP2 + PI` and PKM's `PEP + ADP -> PYR + ATP` beside a kinase
  whose reaction spends ATP, and ADAM17's `EGFR -> ICD`, which frees GRB2, beside `GRB2 binds EGFR`;
  and rows making what it takes out of nothing, or another molecule, and handing back what of the
  product they use, in one row or two (`P -> P + S`, `P + X -> S + P`, or `F + P -> FP`, `FP -> F +
  P + S`, or `J increases P` with `P -> S`, beside `S -> P`). What
  the rows of the binding turn off, none turning it on nor a step making it off, starts on (C of `F
  inhibits C` before `C{activity:on} -> B`). A form a chain folds away, or only a way back of it
  makes, its rate may read or not, signed as any input (VAMP2 of `VAMP2 + STX1A + VES -> CIS +
  FUSED`, `CIS + ATP -> VAMP2 + STX1A + ADP by NSF`, and CIS), but not one its steps make and use up
  on the way to what it makes: given that, the rows up to it change nothing (G6P of `GLC -> G6P by
  HK1`, `G6P -> F6P by GPI` beside `G6P inhibits HK1`: bind HK1's row and the inhibition apart from
  GPI's; CKS1 of `SKP2 + CKS1 -> SC` beside `E2F1 increases CKS1`, whose rate reads E2F1): what the
  model holds of it, as what else makes, takes or
  reads one, or does with an enzyme the rate leaves out, is no claim of the binding's, which answers
  alike whatever stands beside it. Only a state nothing in the model forms is refused, as one row's
  rate reading it is (SPRY{pY55}, no row marking SPRY). A scheme writes each state its rows take the
  substrate in, but one a row beside turns (`S{-pS1, -pT2} -> P` for `K phosphorylates S at S1`,
  `S{pS1, -pT2} -> P`). Every row is a step of the reaction, or drives it by something the rate
  reads (by its role), else nothing in the binding would change without it: RAF -> MEK -> ERK reads
  RAF, a way back is read beside whichever step is (G6PC of `G6P -> GLC by G6PC` beside HK1 or GPI),
  `X activates E` and `X increases K` read X. One that uses up or makes what the reaction is made
  through is read itself, no other doing the same standing for it (each of two drains of the
  product, or a drain and a copy of it, `P -> P + P by G`; a phosphatase of an intermediate and a
  drain of it). One input a row needs, however many it has (HK or ATP of `HK{-pH1} + ATP ->
  HK{pH1} + ADP`, and then the `HK{pH1} + RR{-pD1} -> HK{-pH1} + RR{pD1}` it leads into; K, not C,
  of `K dephosphorylates C at S1` beside `C{-pS1} -> A`); a step needs none, being no influence on
  the reaction but part of it, its catalyst left to the constant or read (the E of `E + S -> ES`,
  `ES -> E + P`; one the reaction makes too, E of `Y -> B + E`, `B -> D by E`). What a row acts by
  is its subject, and what a conversion gives back as it took it (K of `S + K -> SP + K`); else, of
  what it takes, what no other row but a way back makes (S of `S{-pS1} -> W` beside a phosphatase
  and before `K phosphorylates S at S1`; both of `S binds S`, signed as holding S back), where any
  is left, neither what the reaction takes nor what acts in another row (`sorafenib binds RAF` then
  `RAF{~sorafenib} phosphorylates MEK at S218` reads sorafenib; `X binds K` then `K{!X}
  phosphorylates M` X or K; `K binds S` then `K{!S} phosphorylates S` reads K). What is read stands
  for the rows it acts in (a complex that only goes round, for those of what it holds too: ES for
  E's), but not one using it up beside something else that acts (`E + S2 -> ES2` beside `E + S ->
  ES`, `ES -> E + P` reads S2), and from there, or from a row acting by nothing that takes it, a
  step any, for those on each way to a row changing the product, each row changing what the next
  goes by, what that acts by or, acting by nothing, takes: `ANG1 -> ANG2` after `AGT -> ANG1 by
  REN`; SYNJ1's of `PIP2 -> PI5P by PIP4P1`, `PI5P -> PI by SYNJ1`; `P + N -> PN by E` after `K
  increases N`, beside `S -> P`; `ERK moves from cytoplasm to nucleus` after `MEK phosphorylates
  ERK{@cytoplasm} at T185` (ERK is read where MEK marks it before and after alike). The change is
  followed form by form, so one form for another that the next row treats alike leads nowhere
  (`MAP2K1 phosphorylates MAPK1 at Y187` before `DUSP6 dephosphorylates MAPK1 at T185`, which reads
  DUSP6), and what a row goes by is not all read, holds none of the product, and is neither changed
  by a row further back on the way (by itself, once: `TAU{pS9} binds HSP90` beside `TAU{~HSP90}
  binds SHC1`) or by another that what is read acts in, nor given back by the row before out of what
  the next makes of it: two drains of an enzyme are each read, as are a kinase and its phosphatase,
  however many forms apart and however far from the reaction, and GRB2 of `GRB2 binds EGFR{pY1068}`
  beside PTPN1 freeing it; but a source or a drain of what both turn, which acts through the kinase
  alone, stands for the kinase (GA of `GDP + GA -> GAGDP` for `GAGDP + GTP -> GAGTP + GDP by ADRB2`,
  beside RGS4; MDM2 of `MDM2 decreases TP53{-pS15}`, `TP53{-pS15} is produced` for `ATM
  phosphorylates TP53 at S15`, beside PPM1D), and `AKT phosphorylates GSK3B at S9`, `X -> Y by
  GSK3B{pS9}`, `Y -> GSK3B{-pS9}` is one way, making GSK3B anew. A step leads on only to what goes
  by something the steps make on the way (H of `G -> H by E`, `H -> L by F`, `H inhibits E`, which
  no rate may read), not by the product (MEV of `HMGCOA -> MEV by HMGCR`, `MEV inhibits HMGCR`),
  nor, acting, by what flows in, nor to what something else turns beside the steps (U of `I + G ->
  IG by U` beside `S -> I by E`, `I -> P by G` is read). A row is stood for too where all it goes by
  (acting by nothing, what it takes that others make) is read or changed by rows so stood for (`RNA
  is degraded` after `MYC increases RNA`, before `RNA increases PROT`), but one changing what is
  read, using up none of what it acts by, only where all that is made of is read, though reading
  more never asks for more: `K phosphorylates M at S1`, `M{pS1} inhibits K` before `M{pS1}
  phosphorylates E at S2` read K, for the row making M{pS1}, and M, for its inhibition. `M moves`
  then `M{@nucleus}` reads M, the move's only cause. Each input's sign is the one the rate shows,
  and what more of it does to the reaction must support it (`influence.Network`; of a molecule the
  reaction uses up, only through a row it catalyses or that binds it). Each row is built alone by
  mass action, and reads each molecule as it writes it, its enzyme or controller and what it writes
  them bound to too, and that to, any state it leaves out in any value: `RAF phosphorylates MEK at
  S218` drives `MEK{pS218} -> X` and `MEK{pS218} phosphorylates ERK at T185`, not either with MEK
  bare, which is refused naming the forms to write. Activity alone is read unwritten: an enzyme or
  controller whose activity another row turns acts active (`EGF activates EGFR` before `EGFR
  phosphorylates SHC at Y317`). A product counts in any state or bond the scheme
  does not write: beside `S -> P`, neither `P binds N` nor `K phosphorylates P at S1` takes any P
  from `S() >> P()`, so they drive nothing there, but do from `S() >> P(n=None, S1='u')`; and N
  keeps P from `P{~N} + M
  -> W`. BioNetGen expands the rows into one reaction network, no complex holding a molecule more
  often than a row writes one in it (twice, where any dimerises): what the reaction takes and makes,
  and all the rows make of these, forward and back; where that leaves a row nothing to take, what it
  takes too, followed back through the rows making it to forms none makes (ERK{pT185, -pY187} before
  `MEK phosphorylates ERK at Y187`, `ERK{pT185, pY187} phosphorylates ELK1 at S383`), or to a loop
  nothing else leads to, all its forms, none of them first; on a form none of this makes, no row
  turns. Each input's sign is that of the change of the reaction's flux on this network at steady
  state (`influence.Network.sign`), more of the input flowing in, or, of what the reaction takes or
  makes, more of it seen by the rows it acts in. The rows run by mass action, each as it is written
  and never backward; what the reaction takes and what the rows start from flows in, an enzyme free,
  but none of what they make of these or of its products; everything flows out at one rate. A
  molecule the reaction neither takes nor makes that a row makes of nothing, or removes, needs a row
  the other way too, as does one of several forms that a conversion uses up, or the binding is
  refused; one a conversion only turns from state to state, with O2 or to PI, is neither made nor
  lost. It comes in only as its row makes it, of nothing or of another (NICD of `NOTCH1 ->
  NICD{-pS2514} by PSEN1`), and that row writes each mark, activity and location another row writes,
  what the rest do hanging on it: beside `RAF1 phosphorylates MAP2K1 at
  S218`, `AKT1 inhibits RAF1` and `STUB1 decreases RAF1`, `RAF1{activity:on} is produced` makes AKT1
  and STUB1 inhibitors, `RAF1{activity:off} is produced` leaves AKT1's row nothing to do, and `RAF1
  is produced` is refused. How much there is of it, in any form, follows from those rows, so the
  rate reads none (the amount of RAF1 here); one made by no enzyme is the constant's, as is what it
  leads to. What the rate reads is given: each amount stays as it is, whatever the rows do to it,
  what comes in to keep it so in the same shares of its forms as ever, and an input is signed with
  the others as they are (RHOA of `RHOA activates DGKA`, `DAG -> PA by DGKA`, `PA inhibits ITPKA`,
  the rate reading PA, is an activator); what the reaction takes may be used up, read or not. A
  molecule read in a state is given in that state, and read in any, as all there is of it, which the
  rows still turn from one state to another: SORAFENIB of `SORAFENIB binds RAF`, `RAF{~SORAFENIB}
  phosphorylates MEK at S218` is an inhibitor beside RAF, and refused beside RAF{~SORAFENIB}. Each
  amount read is given: ERK and ERKP both, where the rows turn one into the other, and T3, THRA and
  THRA{~T3}, which `T3 binds THRA` ties to each other, so that it changes nothing more; beside such,
  an input is signed where it goes one way whichever of them is let go. Of a molecule no row makes
  or removes, the shares a given amount has of its forms are given too, however fast a row turns,
  where what turns these forms into each other does so alike whatever that row does, and on nothing
  it leads to: beside `AKT1 inhibits RAF1`, as much of the RAF1 bound to PEBP1 is active as of the
  free, so that `PEBP1 binds RAF1`, and what acts on PEBP1, changes nothing given RAF1{~PEBP1}, and
  is refused; where only RAF1{~YWHAZ} acts, beside `YWHAZ binds RAF1`, it does, taking up YWHAZ.
  What
  counts only a part of an input, read too, is not held as that is signed, more of it all being more
  of each part: EGFR, read beside EGFR{~EGF}, of `EGF binds EGFR`, `EGFR{!EGF} phosphorylates SHC1
  at Y317`, `PRKCA inhibits EGFR{~EGF}`, is unsigned, as it also leaves less EGF for each. So is
  what the reaction takes: beside `X binds S`, `S{~X} -> P`, the scheme `S() >> P()` goes by all
  there is of S, bound or not, and X is an inhibitor, and `S(x=None) >> P()` by the S{~X} there is,
  which leaves X's row nothing to do, so that it is refused. An amount read counts what is bound
  too, and what holds it until the rows give it back (ES for E, but not the KG of `K + G -> KG`, `KG
  -> K` for G). Forms differing only in a state no row turns, which the rate and the rows treat
  alike, keep their shares (DUSP6 of `MAP2K1 phosphorylates MAPK1 at Y187`, `DUSP6 dephosphorylates
  MAPK1 at Y187`, `MAPK1{pT185, pY187} inhibits MAP2K1`, the reaction MAP2K1's, is an inhibitor). An
  amount the rows only turn round (an enzyme with its complexes, whatever else it turns, CRE with
  PCR) flows neither in nor out, more of one form being more of them all, unless two such keep each
  other from turning (ATP with ADP and CRE with PCR, of CKM's and CKB's rows beside `ATP -> ADP by
  ATP1A1`, each flow); one that another row makes or uses up flows out in every form, a complex of
  two such with both. What a complex of either holds is lost as when it is free, unless the enzyme
  works by it, its turn making something that leads to a product: L of `L binds R`, `R{!L} is
  degraded`, `R is produced` before `R phosphorylates S at S1`, and X of `S + X -> SX`, `SX -> S +
  X` beside `S -> P`, are inhibitors, as TP53 is lost with the MDM2 that UBE2D1 degrades it by; but
  not the S of `E + S -> ES`, `ES -> E + P`, nor, the RC flowing out beside `X increases NS5B`,
  `NS5B is degraded`, the RNA of `NS5B + RNA -> RC`, `RC -> NS5B + RNA + RNA`. A complex is what
  takes something on and gives nothing off: PYR of `GAP + NAD -> PYR + NADH` is no form of NAD. The
  flux is the least any product flows out with, for each time the reaction makes it, and all on the
  right of its arrow is a product: CKM's `PCR + ADP -> CRE + ATP` beside `F6P + ATP -> FBP + ADP`
  inhibits it, as SOS, a GEF for RAS, does `RAS{gtpbound:on} + D{activity:off} -> RAS{gtpbound:off}
  + D{activity:on}`; they activate `F6P -> FBP` and `D{activity:off} -> D{activity:on}`. A product
  the rate reads is one more input, more of it seen by the rows it acts in (P of `P inhibits F`, `F
  decreases P`, an activator). More of a complex is more for the rows naming its molecule alone
  (CSK{!SRC}, no more SRC), none of it lost to one using it up. An input has a sign where that
  change is one way whatever the constants, wherever the steady state is stable, by the signs of the
  terms of its derivative (Cramer's rule, terms of the same rates added up), nothing sampled and no
  value read. Where these differ as something may run away, how fast the reactions that do one thing
  run is held: if nothing else may run away, and what the input does then and what it does through
  them go one way, that is its sign (`influence._stable`). So SOS1 of `SOS1 dephosphorylates STAT3
  at Y7` beside `EGFR phosphorylates STAT3 at Y7`, `STAT3{pY7} binds SHC1`, `SHC1{!STAT3} activates
  EGFR` is an inhibitor: it takes the mark off, and lets less EGFR be turned on. Where the change
  may go either way, or is not shown to go one, the input is unsigned: G6PD of `G6P -> PGL by G6PD`,
  `PGL
  -> F6P by TALDO1` beside `G6P -> F6P by GPI`, a slower or a faster way; K of `K phosphorylates S
  at S1` beside `K{-pT5} dephosphorylates S at S1` before `S{pS1} phosphorylates T at T1`; A of `A
  binds B`, `A binds C` before what takes all three, too much of it keeping B from C. A row is
  judged as it is written, so one split over the complex it makes may be told otherwise: HK1's `GLC
  + ATP -> G6P + ADP` beside HK2's, PK's `PEP + ADP -> PYR + ATP` making the ATP again (`GLC + PEP
  -> G6P + PYR`), activates, and as `HK1 + GLC + ATP -> QX`, `QX -> HK1 + G6P + ADP` is unsigned, QX
  keeping that ATP from HK2. A change of more terms than are added up (`influence._MOST_TERMS`) is
  unsigned too, and the edit says so. A row beside the steps is refused where, running steadily,
  turning faster it changes neither that flux nor how much there is of anything the rate reads
  (CKB's `CRE + ATP -> PCR + ADP` with CKM's way back, beside PFKL, unless the rate reads CRE or
  PCR), and any row, but one of such a round, that, given what the rate reads, leads to nothing the
  reaction makes: one beside the steps that acts only through that (`K + G -> KG`, `KG -> K` beside
  `G increases E`, the rate reading G; `E + M -> X` beside `S -> P by E`, the rate reading E), or
  that only turns that or what the reaction takes into another such amount (`PYR -> ALA by GPT`,
  `ALA -> PYR by GPT2` beside `PYR + NADH -> LAC + NAD by LDHA`, `ALA inhibits LDHA`, the rate
  reading ALA), and a step whose product the next take only through that (HK1's, the rate reading
  G6P). So is reading an input, none of such a round, that changes nothing given the others read (J
  of `J + DHAP -> JP`, `JP -> J + DHAP + DHAP` beside `FBP -> DHAP + G3P by ALDOA`, `DHAP inhibits
  ALDOA`, the rate reading DHAP). So is a rate reading an amount that counts both what the reaction
  takes and what it makes (S, beside `S{-pS1} -> S{pS1}`, or `S + X -> SX` written as a bond), but
  for an enzyme turning its own kind in any state. A partner a row asks for need be bound by none of
  its binding's rows. A row beside
  may be undone by another, and drives the reaction by an amount the rate reads only where it would
  change that flux were there no more nor less of any amount the rows only turn round (CKB and CKM,
  of CRE with PCR). Rows beside that turn an enzyme between its forms and give it back as it was are
  each read as the whole turnover there, as one row would be (E of `K increases X`, `E + X -> EX`,
  `EX -> E + P`, as of `X -> P by E`), a row only undoing another as changing nothing; where
  anything else acts by two of these forms, or the reaction holds or acts by one, or fewer of these
  rows do the same alone (DEC's, holding the XIAP that HTRA2 turns to XC, held or not), they are
  read as written. A molecule degraded, converted or become another lets go what it is bound to, but
  what a conversion writes there it takes along (`BAD{!BTRC} -> nothing`, not `TNF decreases
  BAD{!BTRC}`), so IKK, degrading NFKB's IKB, is an activator; but the copy of itself a
  `nondepleting` ligand left on it goes with it. A row that never turns on what the others leave, or
  changes nothing (a drug binding a target the next row takes bound or free alike), is refused, and
  so is a loss with no enzyme, where all it changes is the one thing it uses up, the product,
  whatever else uses that up, or what no other row makes, and what it turns that into is only used
  up: `E -> X`, `S -> Q`, `P -> X`, or `P is methylated at R2` before `L decreases P`, beside `S ->
  P by E`, but not `M + E -> X`, which M drives, nor `R is degraded` between `TF increases R` and `R
  increases PROT`. A chain of more forms than are followed (`influence._MOST_SPECIES`) has its
  inputs unsigned and no row refused, and the edit says so; one of more than the check can list is
  refused. A claim the maths would drop is refused: a conversion leaving unwritten a state its taken
  form writes, a molecule a row makes new with its location unwritten that the model starts
  elsewhere than the chain's rows place it (a row outside the chain naming the cytoplasm; a seed or
  a readout places nothing, a move with no `from` leaves the cytoplasm, as INDRA moves it, and one
  with a `from` starts it there), an input the reaction takes whose read does not move its net rate
  or moves it against its sign (S of `S inhibits K`, `K phosphorylates S`, read in any step as an
  amount apart from the S taken; so is one the reaction takes in no such form but a rate counts,
  S{pS5} of `S{pS5} inhibits K` in `amount(S)`; an input of several rows by the signs of all; what
  only steps feed, S of `S -> I by E`, `I -> B by K`, claims none); a row putting back what another
  makes (a phosphatase beside its kinase, an inhibitor beside an activator) acts on the substrate,
  and only the states it does not put back count. Where that rate cannot be read, nothing is
  claimed: each input is unsigned, and the warning says why. Every sign is read on the expanded
  reactions, mass action BioNetGen's; each such reading is kept and signed again on every version's
  bounds, a reversal refused and a sign that cannot be shown said. Each input is recorded as the
  kind the reaction's rate shows for every value of its names within their bounds: inhibited where
  it never rises with it, activated where it never falls, modulated where neither can be shown; a
  rate shown to move against what the rows do is refused. What the rows do and what the rate shows
  are found apart, and one function makes the kind and the refusal of the two
  (`regulation.decided`): where a binding's rows make too many forms to follow, the rate alone is
  told, and the answer says so. That rate is the binding's one rule's, times what a turn of it makes
  of the product, expanded alone from one molecule of each pattern it takes, no form another row
  makes, its products absent but where the rate reads them. A direction counts where sympy proves it
  and the rate, read at points across its names' ranges, moves no other way; it is signed again
  whenever a row, a binding or a bound changes. An input that rate does not change with is refused,
  and so is a molecule it reads that drives the reaction by no row (CUL1 of `CUL1 binds SKP1 binds
  SKP2` before an enzyme SKP2{!SKP1}): an input is a claim about its binding's reaction, so each
  claim keeps one meaning ([`statements`](../src/petab_mcp/statements.py),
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
