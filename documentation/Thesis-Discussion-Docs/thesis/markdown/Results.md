# 7 Results

## 7.1 The kWTA Gate

This section reports the gate described in Section 5.7. Assembly sizes are means over 10 seeds, and the range from the lowest to the highest seed is given in brackets. Under kWTA, the assembly contained exactly 40 minicolumns in every condition and was never empty. The following sections therefore concentrate on the PV operator.

### 7.1.1 Input Strength and Background

Figure 7.1a shows how the assembly size depends on input strength. At a gain of 0.1 or below, every test input left the assembly empty. At 0.25, one quarter of the inputs did so, and the mean size was 2.1 minicolumns (0.3 to 3.5). The size then rose to 24.8 (10.6 to 40.7) at a gain of 0.5 and to 41.5 (34.4 to 47.1) at the reference. This is close to the 40 minicolumns of kWTA, although the test inputs were not used for the calibration.

Above the reference, the seeds separated into two groups. At a gain of 4, the assembly had grown to between 106 and 115 minicolumns in seven seeds but stayed between 38 and 43 in the other three. The mean of 88.6 therefore describes neither group well. The reason is that the response can rise by only about 10 % above the reference (Section 5.4.3), while overlaps change in whole steps. Around the cut-off, one step is from 9 to 10 active synapses, which is about 11 %. In the seven growing seeds, minicolumns with an overlap of 9 cross the threshold as the gain rises. The three flat seeds have the highest calibrated values of $\theta$, and there these minicolumns stay just below it for almost every input.

If this explanation is right, all seeds should grow when the overlaps are larger and the steps between them relatively smaller. This was tested with 1024 input bits, a condition added after the flat seeds had been seen. Figure 7.1b confirms it. At a gain of 4, the size was 111.9 (103.3 to 131.0), and no seed stayed flat.

Background had the opposite effect (Figure 7.1c). The assembly shrank from 41.5 minicolumns without background to 28.5 (10.6 to 42.7) at one unit of overlap and to 9.5 (2.5 to 13.1) at two units. At five units, 47 % of the inputs left the assembly empty, and at ten units all of them did. Gain and background thus changed the assembly size in opposite directions, as expected from Table 5.1.

![Assembly size under PV inhibition and kWTA](h1a_gate.png)

**Figure 7.1.** Assembly size under PV inhibition depends on the input, while kWTA keeps it fixed. (a) Input strength with 256 input bits. (b) The same test with 1024 input bits and the same share of active bits, added after the flat seeds in (a) had been seen. (c) Added background. Thin lines show single seeds, each averaged over 50 test inputs, and the thick line shows the mean of 10 seeds. Levels are evenly spaced on the horizontal axes. The columns on the vertical axis are the minicolumns of the text.

### 7.1.2 PV Inhibition Compared with a Fixed Threshold

A fixed threshold also responds to input strength, so the results so far do not show that normalisation is responsible. Figure 7.2 compares the PV operator with a fixed threshold that was matched to kWTA on the same reference inputs. Both tests in this section were added after the first results were known.

At the reference, the two rules gave almost the same size, 41.5 minicolumns with PV inhibition and 39.6 with the fixed threshold. Away from the reference they differed strongly (Figure 7.2a). At half the input strength, the fixed threshold left every assembly empty. At twice the strength it activated 1301 minicolumns, and at four times the strength 1903, which is 93 % of the population. With PV inhibition, the mean assembly size of every seed stayed below 116 minicolumns.

Background separated the rules even more clearly (Figure 7.2b). Under the fixed threshold, the assembly grew with the background until all 2048 minicolumns were active at ten units. Under PV inhibition it shrank until it was empty.

Figure 7.2c shows the effect of PV strength, with $\varepsilon$ and $\theta$ fixed. Without PV inhibition ($\lambda = 0$), almost the whole population was active, with 2043 minicolumns. The size fell to 1080 at $\lambda = 0.5$, to 41.5 at $\lambda = 1$ and to 2.5 at $\lambda = 1.25$. At $\lambda = 2$ every assembly was empty. PV strength alone therefore moved the assembly through the whole range from nearly full activation to silence, which is consistent with H1a.

![PV inhibition compared with a fixed threshold](h1a_control.png)

**Figure 7.2.** PV normalisation, and not a threshold alone, keeps the assembly sparse. (a) Input strength. (b) Added background. (c) PV strength $\lambda$, with $\varepsilon$ and $\theta$ fixed. The fixed threshold was matched to 40 minicolumns on the same reference inputs as PV. Lines show the mean and bands the range over 10 seeds. The vertical axis is linear up to 10 and logarithmic above.

### 7.1.3 Robustness

Table 7.1 shows how the response to input strength changes with the threshold and the input size. The assembly size depends strongly on $\theta$. At the reference, it was 108.4 (97.6 to 115.3) with $\theta$ lowered by 10 % and 17.6 (9.3 to 31.9) with $\theta$ raised by 10 %. The direction of the effect stayed the same. In both cases, the assembly was empty at a gain of 0.1, and its size never fell in any seed when the gain increased. The value of $\theta$ therefore sets the level of activity, but the response to input strength does not rely on its exact value.

**Table 7.1.** Mean assembly size under PV inhibition for different thresholds and input sizes. At gains of 0 and 0.1, the assembly was empty in every setting. The two larger input sizes were added after the first results were known.

| **Setting** | **Gain 0.25** | **0.5** | **1** | **2** | **4** |
|---|---:|---:|---:|---:|---:|
| Reference model | 2.1 | 24.8 | 41.5 | 82.3 | 88.6 |
| $\theta \times 0.9$ | 9.5 | 72.3 | 108.4 | 197.7 | 207.8 |
| $\theta \times 1.1$ | 0.5 | 7.2 | 17.6 | 29.9 | 31.9 |
| 512 input bits | 0.7 | 15.0 | 42.4 | 79.9 | 113.7 |
| 1024 input bits | 0.1 | 10.3 | 39.2 | 103.8 | 111.9 |

With larger inputs, the assembly grew above the reference in every seed. Between a gain of 1 and a gain of 4, it more than doubled in all 10 seeds, both with 512 and with 1024 input bits. The flat seeds are therefore a property of the small input and not of the PV operator.

Random inputs show a limit of both rules. With 21 active bits at random positions, the PV operator activated 41.0 minicolumns (36.0 to 56.3), about as many as for an encoded number. With fewer active bits the assembly was larger, with 117.4 minicolumns at 10 bits and 166.8 at 5 bits, because the overlaps then differ more relative to their mean. With 40 bits it was smaller, with 14.0 minicolumns, and a single active bit activated none. kWTA returned 40 minicolumns in every case. Without learning, the connections hold no information about which inputs are familiar, so neither rule can tell a random input from an encoded one.

### 7.1.4 Outcome

The PV operator meets all three criteria of the gate:

1. The assembly size changed with the total input drive. It rose from 0 to 88.6 minicolumns with the gain and fell from 41.5 to 0 with the background.
2. Weak input left the assembly empty, for every input at a gain of 0.1 and for one quarter of the inputs at 0.25.
3. The graded response $r_i$ can be read after the selection (Section 6.2).

The first two were met with the same parameters, and at the reference no input left the assembly empty. The operator therefore does not reach these properties by silencing every input. The kWTA baseline met neither of the first two. The gate is passed, and the PV operator is used in the later simulations.

The results also support H1a for a column without learning. PV strength determined the size of the assembly, and normalisation, not the threshold alone, kept it sparse. Three limits remain. The assembly size is sensitive to $\theta$, growth above the reference is limited and can be absent with small inputs, and the connections were random. Whether the same holds after learning has to be shown in the later simulations.