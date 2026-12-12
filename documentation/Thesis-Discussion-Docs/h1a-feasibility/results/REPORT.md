# H1a feasibility study: k-WTA versus the PV operator (D-15, Q-08)

## Question
D-15 asked for a standalone check, outside HALO, of how the PV divisive operator behaves against k-WTA as drive changes, and Q-08 asked which ε regime is biologically justified, since the quick prototype showed that the direction of the drive and assembly-size relation flips with ε.

## Set-up
- 2048 columns, 1024 inputs, frozen random binary proximal connections (p = 0.25; also 0.1 and 0.5 for robustness). Learning and boosting off (D-13).
- k-WTA: top 41 columns by drive. PV: r_i = d_i / (ε + λ·mean d), active if r_i > θ, λ = 1 (D-12).
- ε is expressed relative to the mean drive at the reference input (binary, 8 % density): ε_rel = ε / d̄_ref. θ is calibrated by bisection, per ε and seed, so the mean PV assembly at the reference input is 41. Achieved: 40.96 on average (40.8 to 41.24 across seeds).
- Four input manipulations, each swept weak to strong: (a) denser binary input (the prototype's sweep), (b) the same pattern made stronger (gain), (c) graded lognormal input times a gain, (d) the same pattern plus a uniform background on every other input.
- 5 seeds, 20 patterns per drive level, 14 levels; ε_rel in {0, 0.1, 0.3, 1, 3, 10}, then 15 values from 0.03 to 3 for the window analysis; θ × {0.8, 0.9, 1.0, 1.1, 1.2}.
- Check: in every PV assembly the active columns are exactly the top-m columns by drive (0 violations), so PV ranks columns like k-WTA and differs only in how many it keeps.

## Findings
1. **The prototype's sweep mixed two things.** Making the binary input denser raises the mean drive and also lowers the relative spread of drive across columns. Separating them resolves Q-08: input *strength* (b) enlarges the assembly for every ε > 0, while *non-specific* drive (d) shrinks it only when ε is small.
2. **ε = 0 fails the gate on input strength.** With no semi-saturation term the operator is scale-invariant: scaling the same pattern from 0.03× to 5× leaves the assembly at 40.67 columns at every level, and no weak input empties it. It only reacts to the shape of the drive.
3. **Large ε is no longer normalisation.** At ε_rel = 1 the assembly goes from empty at 0.25× to 1486 of 2048 columns at 4× reference drive, and adding background drives it to 1921. The pooled term barely matters, so the operator becomes a fixed threshold on raw drive.
4. **A window keeps both signatures.** Fig. 2 shows the log-log slope of size against drive around the reference. Stronger input gives a positive slope for every ε > 0. Added background gives a negative slope only below a crossover that depends on connection density: between 0.30 and 0.42 for p = 0.25, between 0.58 and 0.80 for p = 0.1, and between 0.155 and 0.216 for p = 0.5. ε_rel ≤ 0.155 keeps both signatures at all three densities.
5. **At ε_rel = 0.1 (p = 0.25)** the gate passes on both criteria (D-06): stronger input takes the assembly from 0.3 columns at 0.25× to 43 at 1× and 109 at 4× drive (sparse ceiling, about 5 %), and at least half of the inputs give an empty assembly at drives up to 0.215× reference. Adding background takes it from 41 to 0.02 columns at 4× drive, and it is mostly empty from 2.4× drive on.
6. **θ is a steep knob.** At ε_rel = 0.1, θ × 0.9 gives 174 columns at the reference input and θ × 1.1 gives 6.9 (strength manipulation). The direction holds for θ × 0.9 to 1.2 (strength slope 1.0 to 3.0, background slope −1.8 to −11.4); at θ × 0.8 the assembly is already about 450 columns and background suppression disappears (slope −0.02). The steepness comes from the narrow drive distribution that frozen random connections produce.
7. **Calibration does not transfer across input statistics.** With θ calibrated on binary 8 % input, graded lognormal input of the same mean gives an almost empty assembly at the reference drive for every ε (0.03 columns at ε = 0). θ has to be calibrated on the input family the simulation actually uses.

## Recommendation for Q-08
We can use **ε_rel = 0.1** (window 0.05 to 0.15), stored in LaminarConfig as a fraction of the measured reference drive rather than as an absolute number.

Why this is the biologically defensible choice: the normalisation model has a semi-saturation constant σ that sets how responses saturate with driving input, and it predicts suppression by a stimulus that does not drive the neuron (cross-orientation suppression), whose suppressive term grows with mask contrast while the drive does not ([Carandini & Heeger 2011](https://doi.org/10.1038/nrn3136)). In this operator ε plays the role of σ. ε = 0 removes the dependence on input strength, and large ε removes the suppression by pooled drive; only the small-ε window reproduces both. The value inside the window is set by the model's own behaviour, not taken from a measured σ, because the drive here has arbitrary units and the model uses exponent 1 where V1 fits average about 2.

## Proposed H1a wording
> H1a. With PV inhibition modelled as divisive normalisation in the small semi-saturation regime (ε ≈ 0.1 of the reference drive), L2/3 assembly size is not fixed. For a given input pattern it grows with feedforward input strength, from an empty assembly below a weak-drive floor towards a sparse ceiling, and it shrinks when non-specific input is added to the normalisation pool. Under k-WTA, given the identical drive, assembly size stays at k in every condition.

## Limits
- Frozen random connections (D-13) give a narrow drive distribution; learned connections in Simulation 2 will widen it, so θ (and the window) must be recalibrated there.
- The uniform background is a stand-in for a non-driving mask; it drives every column a little, which is closer to a weak mask than to an orthogonal one.
- Exponent 1 only. Carandini & Heeger report V1 exponents mostly between 1 and 3.5.
- The same review notes that in V1, GABA-A blockade leaves contrast saturation and cross-orientation suppression intact, so treating PV as the source of normalisation remains a modelling choice (as already held out of the biology chapter).

## Figures
![Assembly size and empty-assembly fraction against drive](fig1_size_and_empty_vs_drive.png)

Figure 1. Assembly size (top, symmetric-log axis) and fraction of inputs with an empty assembly (bottom) against mean drive relative to the reference input, for four input manipulations and six ε values; k-WTA stays at 41 (dashed). Means over 5 seeds of 20 patterns each, p = 0.25.

![Size-drive slope against epsilon](fig2_eps_window.png)

Figure 2. Log-log slope of assembly size against drive between 0.5× and 2× reference, for stronger input (blue) and added background (orange), at three connection probabilities. Shaded: recommended window.

![Theta sensitivity](fig3_theta_sensitivity.png)

Figure 3. Assembly size against drive at ε = 0.1 × reference drive with θ scaled 0.8 to 1.2 from its calibrated value.

## Files
`h1a_feasibility.py` and `h1a_figures.py` (run `python h1a_feasibility.py --out results`; numpy, pandas, matplotlib; about 10 s), `h1a_sweep.csv` (every condition), `h1a_summary.csv` (gate metrics per shape and ε), `h1a_fine_eps_pconn.csv` (window analysis), `h1a_calibration.csv`.
