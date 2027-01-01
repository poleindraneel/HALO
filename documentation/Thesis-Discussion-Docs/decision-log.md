# Thesis Decision Log

Working record of the decisions taken during the thesis, why they were taken, and what is still open. It runs in parallel with the code and feeds the later chapters (Methodology, Implementation, Results, Discussion). Each decision names the chapter it feeds, so that writing the Methodology chapter starts from this file rather than from memory.

**How to use it**

- Add a decision when something is settled, not when it is first discussed. Open items go in the Open Questions table until they are settled.
- Never delete a decision. If one is reversed, add a new entry that supersedes it and mark the old one "Superseded by D-xx".
- "Approved by" records who settled it: Subham, Pole, or both.
- Last updated: 1 January 2027.

---

## 1. Current Status

| Area | State |
|---|---|
| Literature review (#50 to #53) | Done. Sent to Pole on #53, 18 Oct 2026. #51 still open on GitHub but his last comment is addressed. |
| Task suite (#32, #33, #34) | PR #56 open against `main`, reviewer Pole, milestone Phase 3. Waiting for review. |
| H1 / Simulation 1 encoding half (#43, #54, #47) | H1a built on `subham/thesis-code` and the k-WTA gate passed (D-19). Results posted on #54, PR #57 open against `main`, reviewer Pole. Waiting for his review and his answers (Q-10). Next: H2 design session. |
| H1b timing (#55) | Deferred until H1a is done. |
| H2, H3, H4 and Simulations 2 and 3 | Not started. Sim 1 design questions for H2 still open (see Section 4). |

---

## 2. Decisions

### Framing and scope

**D-01. Mode is set externally, not decided by the circuit.**
Date: Oct 2026. Approved by: Subham.
Decision: Encoding versus retrieval is set by the experimental condition, in the same way theta phase sets it in Hasselmo and in Cutsuridis et al. (2010). The thesis tests the division of labour between PV and SST inhibition, not a circuit that decides its own mode.
Why: A self-arbitrating circuit was never in the proposal and would add a mechanism the literature does not support well.
Feeds: Methodology (simulation conditions), Discussion (limitations).

**D-02. H3 is about which representation is expressed, not about mode.**
Date: Oct 2026. Approved by: Subham.
Decision: H3 is framed as apical and basal arbitration of which representation is expressed in L2/3.
Feeds: Methodology (H3 test), Results.

**D-03. Novelty claim is the combination.**
Date: Oct 2026. Approved by: Subham.
Decision: The thesis does not claim nobody has studied PV and SST roles. It claims nobody has combined the two interneuron operators and an encoding and retrieval test on an HTM and SDR substrate. Cutsuridis et al. (2010) is the closest precedent and is named as such.
Feeds: Introduction, Discussion.

**D-04. No separate bridge chapter.**
Date: Oct 2026. Approved by: Subham.
Decision: The mapping from biology to model is written in the Methodology chapter when implementation starts.
Feeds: Methodology (model description).

**D-05. Keep H1b with its fallback.**
Date: Oct 2026. Approved by: Subham.
Decision: H1b (timing) stays in scope. If the timing extension proves infeasible, H1 falls back to assembly size only.
Feeds: Methodology (H1 tests), Results.

**D-06. The k-WTA falsification check is the go/no-go gate (RQ3).**
Date: Oct 2026. Approved by: Subham.
Decision: Before any later simulation is committed, the model must show that PV divisive normalisation behaves differently from k-WTA: variable assembly size and a reachable empty assembly. If it does not, stop and rethink before H2.
Feeds: Methodology (validation), Results (first result).

### Repository and workflow

**D-07. Thesis writing and code stay on separate branches.**
Date: Oct 2026. Approved by: Subham.
Decision: Thesis documents live on `subham/phase2/contextual-task-suite` and never merge to `main`. Code reaches `main` through focused PRs from branches made off `main`. After a PR merges, `main` is merged back into the thesis branch.
Feeds: Implementation (software process).

**D-08. Task suite goes to `main` as one PR.**
Date: 6 Dec 2026. Approved by: Subham.
Decision: #32, #33 and #34 are submitted together as PR #56 rather than three stacked PRs, because #33 and #34 cannot be reviewed without #32.
Feeds: Implementation.

**D-09. Task code lives in `halo/tasks/`, its config in `schema.py`.**
Date: 6 Dec 2026. Approved by: Subham (pending Pole's review).
Decision: Code moved from `features/tasks` to `halo/tasks`, tests to `tests/tasks`. `TaskConfig` is one generic config (`type` plus `params`) in `halo/config/schema.py`, with an optional `HALOConfig.task` built by the YAML loader. Tasks emit raw values plus an `encoder_hint`; the pipeline keeps owning encoding.
Feeds: Implementation (task suite).

**D-10. Input sparsity is set explicitly.**
Date: 6 Dec 2026. Approved by: Subham.
Decision: `SequenceTask` and `ContextSwitchTask` take an explicit `params['w']` (active bits per symbol). The old rule `w = n_input_dim // K` gave 25% input density for K = 4, which is not sparse.
Feeds: Methodology (input encoding).

**D-11. H1a is built without the task suite.**
Date: 6 Dec 2026. Approved by: Subham.
Decision: H1a runs on synthetic drive sweeps, so it starts on its own branch off `main` and does not wait for PR #56.
Feeds: Implementation.

**D-17. One code branch for all thesis code, with a PR at each milestone.**
Date: 27 Dec 2026. Approved by: Subham (merge method to be observed, Q-09).
Decision: All thesis code is built on one branch, `subham/thesis-code`, made off `main`. A PR to `main` is opened at each milestone, starting with H1a, rather than one PR at the end. After each merge the branch is resynced with `main`: by merging `main` in if PRs are merged with merge commits, or by recreating the branch from `main` if they are squash-merged. Refines D-07 and D-11.
Why: Later work (H2, Simulation 2) builds on H1a, so one branch avoids waiting for each merge, while milestone PRs keep every review small. H1a does not need PR #56 (D-11); the only overlap is `schema.py` and `loader.py`, a small conflict to resolve once #56 merges.
Feeds: Implementation (software process).

### H1a and the k-WTA gate

**D-12. Calibration: match k-WTA at one reference drive.**
Date: 6 Dec 2026. Approved by: Subham.
Revised: 27 Dec 2026 (reference assembly size corrected from about 41 to 40).
Revised: 1 Jan 2027 (calibration on an average). Overlaps are integers, so many columns tie and a single input rarely gives exactly k active columns. θ is therefore set once per seed so that the average over 50 reference inputs is closest to k, and is then frozen and tested on 50 inputs that share no active bits with them. Pole asked for k = 41 on #54, the value from the feasibility script; 40 was proposed back to him (Q-10).
Decision: λ is fixed at 1, since it rescales every `r_i` equally and only trades off against θ. θ is calibrated so that at a reference input strength (median drive) the PV operator gives the same assembly size as k-WTA: 2% of 2048 columns, which HALO computes as int(0.02 × 2048) = 40 active. The feasibility study (D-15, D-16) used 41; see the work log entry of 27 Dec 2026. ε is treated as the weak-input parameter that sets where the assembly goes empty, and is reported rather than tuned away. A small sweep of θ around the calibrated value is reported to show the result does not depend on one setting.
Why: Both arms start from the same operating point, so any difference as drive changes comes from the selection rule.
Caveat: The match is exact only at the reference drive. State this in the Methodology chapter.
Feeds: Methodology (parameter calibration), Results (sensitivity).

**D-13. Learning frozen for the gate, switched on afterwards.**
Date: 6 Dec 2026. Approved by: Subham.
Decision: In the gate, both arms receive the identical drive vector from the same frozen random proximal connections, with learning and boosting both off. The only difference is the selection rule (top-k versus `r_i > θ`). Simulation 2 (#48) then reruns with learning on.
Why: Boosting is designed to even out how often each column wins, which directly counteracts the variable assembly size being tested.
Caveat: The gate result is about the operator, not about a trained column. Simulation 2 covers the trained case.
Feeds: Methodology (experimental control), Results.

**D-14. L2/3 returns the graded response as an output.**
Date: 6 Dec 2026. Approved by: Subham.
Decision: L2/3 returns both the binary mask (HTM compatible) and the graded `r_i` as an output field that downstream code and metrics can read. Temporal Memory stays out of L2/3 until the retrieval half of Simulation 1.
Why: This meets #54's requirement that the graded output is retained downstream, and gives H1b a first timing proxy: if latency falls as `r_i` rises, ranking by `r_i` gives a within-step firing order.
Caveat: Deriving firing order from `r_i` is an assumption H1b still has to justify, or fall back per D-05.
Implementation: `CorticalUnit` exposes `r_i` through the property `last_response`; `SDR` is unchanged. Pole was asked on #54 whether he prefers a field on `SDR` (Q-10).
Feeds: Methodology (L2/3 model), Results (H1b).

**D-15. Feasibility study before integration.**
Date: 6 Dec 2026. Approved by: Subham.
Decision: Before building `LaminarConfig` or `LaminarCorticalUnit`, run a standalone feasibility script outside HALO: frozen random proximal connections, input drive swept from weak to strong, k-WTA against the PV operator across several values of ε, several input shapes and seeds, with plots. Its outcome settles Q-08 and the exact wording of H1a.
Why: A quick prototype (2048 columns, input density 1% to 40%, θ calibrated to 41 active at 8% density) showed the gate is likely to pass, since PV differs from k-WTA in every setting, but that the direction of the drive and assembly-size relationship depends on ε. With ε near 0 the assembly shrinks as drive rises; with larger ε it grows.
Feeds: Methodology (parameter regime), Results (first result).

**D-16. ε regime for the PV operator (settles Q-08).**
Date: 12 Dec 2026. Approved by: Subham and Pole (on #54, Dec 2026), on three conditions: ε = 0.1 is an initial model parameter and not a biological constant; gain and background are tested separately; the noise-only check measures false activations and the empty-assembly rate instead of expecting zero.
Decision: ε is set to 0.1 times the mean drive at the reference input and is stored in `LaminarConfig` as this ratio, not as an absolute value. θ is calibrated on the encoder output that the simulation actually uses. H1a predicts that, for a fixed input pattern, assembly size grows with input strength and shrinks when non-specific input is added to the normalisation pool; under k-WTA it stays at k.
Why: The feasibility study (D-15; 2048 columns, frozen random connections, 5 seeds) showed that the prototype's density sweep mixed input strength with the spread of drive across columns. With ε = 0 the operator ignores input strength: the assembly stays at about 41 columns from 0.03 to 5 times the reference drive, so it fails the gate on that axis. Above about 0.2 to 0.8 times the reference drive (depending on connection density), added background enlarges the assembly instead of suppressing it, so the operator no longer behaves as normalisation. Only ε up to about 0.15 keeps both signatures of the normalisation model (growth with input strength, suppression by pooled drive; Carandini and Heeger 2011) at connection probabilities 0.1, 0.25 and 0.5. At ε = 0.1 the gate passes: 0.3, 43 and 109 active columns at 0.25, 1 and 4 times the reference drive, and an empty assembly for most inputs below about 0.2 times.
Caveat: θ is steep with frozen random connections (θ × 0.9 and θ × 1.1 give 174 and 7 columns at the reference), so the θ sweep in D-12 is ±10 %. θ calibrated on binary input does not transfer to graded input. Recalibrate θ and recheck the ε window in Simulation 2, once learning is on. The model uses exponent 1, where V1 fits average about 2.
Feeds: Methodology (parameter regime), Results (first result).

**D-18. The PV pool is the mean drive, not the sum.**
Date: 1 Jan 2027. Approved by: Subham (Pole to confirm, Q-10).
Decision: The PV operator divides by ε + λ × mean(d). Issue #47 writes the pool as a sum. Both forms are identical if λ_sum = λ_mean / N, with the same ε and θ. Simulation 1 uses the same function.
Why: With the mean, λ = 1 does not depend on the number of columns. The default ε = 1e-6 in #47 would make the operator ignore input strength, so ε = 0.1 of the reference drive is used there too.
Caveat: The Computational Foundation chapter gives the normalisation equation with a sum. The Methodology chapter must state how the two forms relate.
Feeds: Methodology (model description).

**D-19. The k-WTA gate (D-06) is passed.**
Date: 1 Jan 2027. Approved by: Subham (Pole to review).
Decision: PV divisive inhibition behaves differently from k-WTA, so work continues to H2. Over 10 seeds, PV activates on average 0, 2.1, 41.5 and 88.6 columns at 0.1, 0.25, 1 and 4 times the reference input strength, and 41.5, 9.5 and 0 columns with added background of 0, 2 and 10 overlap units. k-WTA stays at 40 in every test.
Why: Both criteria of D-06 are met: assembly size varies with the input, and an empty assembly is reachable.
Control: Added after PR #57 was opened, because any fixed threshold also responds to input strength, so the results above do not show that the normalisation is responsible. (1) A fixed threshold without PV, matched to k on the same reference inputs, gives 0, 40, 1301 and 1903 columns at 0.5, 1, 2 and 4 times the reference, where PV gives 25, 42, 82 and 89. Added background raises it to all 2048 columns, while PV falls to 0. (2) With ε and θ fixed, PV strength λ = 0, 0.5, 1, 1.5 and 2 gives 2043, 1080, 42, 0.1 and 0 columns. PV therefore sets the assembly size, and λ = 1 lies between flooding and full suppression, which answers the operating-regime check in #47.
Caveat: (1) Above the reference, growth is limited, because ε becomes negligible and `r_i` can rise by at most 10 %. With 21 active input bits, 3 of 10 seeds barely grow (38 to 43 columns at 4 times). A check with 512 and 1024 input bits, added after seeing this, shows growth of at least 2 times in all seeds. (2) θ × 0.9 and θ × 1.1 give 108 and 18 columns at the reference. (3) PV does not reject noise with untrained connections: random input of equal density activates 41 columns, and sparser noise activates more (167 at 5 bits). Repeat with learning on in Simulation 2.
Feeds: Results (first result), Discussion (limitations).

---

## 3. Parked Ideas

| Idea | Decide when |
|---|---|
| Kanerva-style retrieval test: cue the trained column with a stored pattern degraded by increasing noise and measure how much of the original assembly is recovered. | When Simulation 2 is designed. |
| Make `ContextSwitchTask` generate fresh blocks instead of cycling `n_blocks` (flagged in PR #56). | When the evaluation harness (#36) is built, or if Pole asks in review. |

---

## 4. Open Questions

These mostly concern H2 and the retrieval half of Simulation 1, and are to be settled with Pole in a Simulation 1 design session before that half is built.

| # | Question | Why it matters |
|---|---|---|
| Q-01 | In the retrieval condition the apical cue alone drives L2/3. Should it only modulate, as HTM and Larkum suggest? | As written, it breaks the "modulate, not drive" principle. |
| Q-02 | The SST gate applies a uniform attenuation that cancels inside the PV division. What should SST act on? | In a quick simulation it had no effect on a binary cue, and with a weaker competing input it let competitors win, the opposite of H2. |
| Q-03 | Should SST be recruited by the column's own firing and inhibit broadly, as Karnani et al. (2014) and Silberberg and Markram (2007) suggest? | Changes the SST model in #44 and #47. |
| Q-04 | The L5 retrieval cue is a full copy of the stored pattern. Should it be partial or degraded? | A full copy makes recall circular. |
| Q-05 | There is no L2/3 to L2/3 recurrence, so activity cannot spread. Is recurrence in scope? | Needed for any pattern completion claim. |
| Q-06 | No store-then-partial-cue task exists yet. Build it as a task in the suite, or as part of the Simulation 1 runner? | Retrieval cannot be tested without it. |
| Q-08 | Which ε regime is biologically justified, and therefore does H1a predict that assembly size grows or shrinks with input drive? | The prototype shows the sign flips with ε, so the parameter would otherwise decide the result. Settle with the feasibility study (D-15). Settled by D-16 (12 Dec 2026). |
| Q-09 | Does Pole merge PRs with merge commits or squash them? | Decides how `subham/thesis-code` is resynced after each merge (D-17). Observe when #56 is merged. |
| Q-10 | Pole's answers on #54: k = 40 or 41, mean or sum (D-18), ε in #47, `r_i` as a property or a field on `SDR` (D-14), and whether PR #57 closes #54. | Small code changes at most. Work continues with the suggested options until he replies. |
| Q-07 | #47 cites `h1_encoding_gap_analysis.md` and `Layered_Encoding_Retrieval_Hypothesis_and_Simulation_Plan.md`, which are not in the repo. Ask Pole for them or drop the references. | Missing references in the issue. |

---

## 5. Work Log

| Date | What happened |
|---|---|
| 18 Oct 2026 | Literature review sent to Pole (comment on #53). |
| 6 Dec 2026 | Code on the thesis branch reviewed; task suite moved into `halo/tasks`, TaskConfig and loader wiring added, explicit `w` added. 316 tests pass. PR #56 opened. |
| 6 Dec 2026 | H1a decisions D-12 to D-14 taken. This log started. |
| 6 Dec 2026 | Quick PV versus k-WTA prototype run; found the ε dependence (Q-08). Decided on a feasibility study first (D-15). |
| 6 Dec 2026 | Feasibility study (D-15) run outside HALO: k-WTA against PV over six ε values, four input manipulations, five seeds and three connection probabilities. Gate passes at small ε. |
| 12 Dec 2026 | D-16 recorded and Q-08 settled. Feasibility script, figures and report committed under `h1a-feasibility/`. |
| 19–27 Dec 2026 | Walkthrough of the code path H1a touches: config and loader, encoder, `CorticalUnit.encode()`, pipeline wiring. Findings: HALO's k-WTA activates int(0.02 × 2048) = 40 columns, while the feasibility script hard-codes K = 41; `encode()` binarises its input (line 140) and every encoding has exactly w active bits, so input strength has to enter as a graded gain in L4Pool; k-WTA is hard-coded at step 6 of `encode()` (line 172), which is where the PV operator plugs in. D-12 corrected to 40. |
| 27 Dec 2026 | D-17 recorded: one code branch with a PR per milestone. Q-09 opened. |
| 27 Dec 2026 to 1 Jan 2027 | H1a built on `subham/thesis-code`: `encode()` split, `LaminarConfig`, PV operator, L4 relay, θ calibration, config switch. 255 tests pass, k-WTA behaviour unchanged. Gate run over 10 seeds and passed (D-19). Results posted on #54, PR #57 opened. Threshold-only control and PV strength sweep added to the gate afterwards (D-19). |

---

## 6. Chapter Map

Where each decision ends up in the thesis, so nothing is lost when the chapters are written.

| Chapter | Decisions |
|---|---|
| Introduction | D-03 |
| Methodology: model description | D-04, D-14, D-18 |
| Methodology: simulation conditions and controls | D-01, D-06, D-12, D-13, D-15, D-16 |
| Methodology: hypotheses and tests | D-02, D-05 |
| Methodology: input encoding | D-10 |
| Implementation | D-07, D-08, D-09, D-11, D-17 |
| Results | D-06, D-12, D-13, D-14, D-16, D-19 |
| Discussion | D-01, D-03, D-19 |
