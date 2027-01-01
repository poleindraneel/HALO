# 5 Methodology

## 5.3 Column Model and kWTA Baseline

Both inhibition rules compared in this chapter act on the same column model. This section describes how the model computes the drive to each minicolumn, how the kWTA baseline selects from it, and which parts of the model are switched off.

### 5.3.1 From Input to Overlap

The column model is the Spatial Pooler of Section 2.2.2, as implemented in the HALO framework. It has $N = 2048$ minicolumns, which stand for the L2/3 population. Its input is a binary vector *x* of $M = 256$ bits from a scalar encoder, which represents a number as a block of 21 neighbouring active bits. Similar numbers therefore share active bits, and every encoded number activates the same number of bits.

Each minicolumn has a potential pool of half the input bits, drawn at random. The permanence of each synapse in this pool is drawn uniformly between 0.4 and 0.6, and a synapse is connected if its permanence is at least 0.5. About one quarter of all possible synapses are therefore connected. With $C_{ij} = 1$ if input bit *j* is connected to minicolumn *i*, and $C_{ij} = 0$ otherwise, the overlap of minicolumn *i* is

$$o_i = \sum_{j=1}^{M} C_{ij}\, x_j. \tag{5.1}$$

With 21 active bits, the expected overlap is $21 \times 0.25 = 5.25$. Because nothing has been learned, the overlaps differ between minicolumns only through their random connections.

In the reference condition, the drive is equal to the overlap, $d_i = o_i$. Section 5.5 describes how the drive is changed to vary input strength and background.

### 5.3.2 The kWTA Baseline

The baseline activates the *k* minicolumns with the largest drive,

$$a_i = \begin{cases} 1 & \text{if } d_i \text{ is among the } k \text{ largest drives,} \\ 0 & \text{otherwise,} \end{cases} \tag{5.2}$$

with $k = \lfloor 0.02\,N \rfloor = 40$. The target of 2 % is the typical value for the Spatial Pooler [1], and the selection is global, so all minicolumns compete with each other.

Two properties matter for the comparison. First, the assembly always contains exactly *k* minicolumns. Only the ranking of the drives counts, so multiplying all drives by the same factor or adding the same amount to all of them does not change its size. This holds even if every drive is zero. Second, overlaps are integers, so several minicolumns often share the drive at the cut-off. Which of them are selected is then arbitrary, whereas a rule based on a threshold treats minicolumns with equal drive alike.

The Spatial Pooler can also apply a stimulus threshold, a minimum overlap that a minicolumn must reach before it can compete. It is set to zero here, so that no second mechanism silences weakly driven minicolumns and the two inhibition rules are compared directly.

### 5.3.3 Learning, Boosting and Temporal Memory

Learning, boosting and Temporal Memory are switched off in the gate. Without learning, the permanences keep their initial values, so all conditions of a run use the same connections. Boosting raises the drive of minicolumns that are rarely active and so evens out activity across the population. It would work against a variable assembly size, which is what the gate measures. Temporal Memory is not needed, because the gate presents single inputs and not sequences. The gate therefore tests the inhibition rule and not a trained column.

## 5.4 The PV Operator

The baseline of Section 5.3 selects a fixed number of minicolumns by rank. The PV operator replaces this selection step and leaves everything before it unchanged. Its form follows the description of PV cells in Section 1.3. They act close to the site where spikes are initiated, so the operator is applied to the summed drive of a minicolumn and not to its separate inputs. Their local connections are dense and relatively non-selective [2], so all minicolumns share one inhibitory signal. That this signal divides the drive is a modelling choice, for the reasons given in Section 2.6.1.

### 5.4.1 Definition

Let $d_i \geq 0$ be the drive to minicolumn *i*, and let *N* be the number of minicolumns. The operator first computes a graded response,

$$r_i = \frac{d_i}{\varepsilon + \lambda \bar{d}}, \qquad \bar{d} = \frac{1}{N} \sum_{j=1}^{N} d_j, \tag{5.3}$$

where $\lambda \geq 0$ is the strength of PV inhibition and $\varepsilon > 0$ is a constant in units of drive. A minicolumn becomes active if its response exceeds a firing threshold $\theta > 0$,

$$a_i = \begin{cases} 1 & \text{if } r_i > \theta, \\ 0 & \text{otherwise.} \end{cases} \tag{5.4}$$

The assembly size is the number of active minicolumns, $\sum_i a_i$. It is a result of the operator and not one of its parameters. The binary vector *a* has the same format as the output of kWTA, and the graded responses $r_i$ are kept alongside it. The response is computed in a single step from the current drive, so the time course of PV inhibition is not modelled.

Equation (5.3) is a special case of the standard normalisation model in Equation (2.1), with $n = 1$, $\gamma = N/\lambda$ and $\sigma = N\varepsilon/\lambda$ for $\lambda > 0$. Writing the pool as a mean instead of a sum does not change the operator, but it gives $\lambda$ a meaning that does not depend on the number of minicolumns. The exponent is fixed at one, the simplest case, so that the steepness of the response is not an additional parameter.

The three parameters are not independent. Multiplying $\theta$ by a constant and dividing $\varepsilon$ and $\lambda$ by the same constant leaves every $a_i$ unchanged. One of them can therefore be fixed freely, and the reference model uses $\lambda = 1$. Section 5.6 describes how $\varepsilon$ and $\theta$ are then set. When the strength of PV inhibition is varied to test H1a, $\varepsilon$ and $\theta$ keep these values.

### 5.4.2 An Input-Dependent Threshold

Combining Equations (5.3) and (5.4) shows what the operator does to the drive. Minicolumn *i* is active if

$$d_i > \theta\varepsilon + \theta\lambda\bar{d}. \tag{5.5}$$

PV inhibition thus acts as a threshold on the drive that rises with the mean drive of the population. Three properties follow.

First, the ranking of the minicolumns is preserved. If a minicolumn is active, every minicolumn with a larger drive is active as well. The PV operator and kWTA therefore favour the same minicolumns and differ in how many they admit.

Second, the assembly size has no preset value. The assembly is empty whenever the largest drive does not exceed the threshold, whereas the kWTA baseline returns *k* minicolumns even if every drive is zero.

Third, without PV inhibition ($\lambda = 0$) the second term disappears and a fixed threshold remains. A fixed threshold also lets the assembly size vary with the input, so variation alone does not show an effect of normalisation. For this reason, a fixed threshold without PV inhibition is included as a control in Section 5.7.

### 5.4.3 The Role of ε

The constant $\varepsilon$ decides whether the operator can respond to input strength at all. If the drive of every minicolumn is multiplied by a gain $g > 0$, the response becomes

$$r_i(g) = \frac{g\,d_i}{\varepsilon + \lambda g \bar{d}} = \frac{d_i}{\varepsilon/g + \lambda \bar{d}}. \tag{5.6}$$

For $\varepsilon = 0$ the gain cancels. The operator then selects the same minicolumns at every input strength, which makes it as insensitive to strength as kWTA, and the first criterion of RQ3 could not be met.

For $\varepsilon > 0$ and $\lambda > 0$, the response of every driven minicolumn rises with the gain, so a stronger version of the same pattern can enlarge the assembly but never shrink it. The two limits of Equation (5.6) show where this matters. As *g* approaches zero, all responses approach zero and the assembly becomes empty. As *g* grows, each response approaches $d_i/(\lambda\bar{d})$ and the influence of $\varepsilon$ disappears. Relative to its value at $g = 1$, a response can rise by at most a factor of $1 + \varepsilon/(\lambda\bar{d})$. With $\lambda = 1$ and $\varepsilon$ set to one tenth of the mean reference drive, as in this thesis, this is an increase of about 10 % for a typical reference input. The operator is therefore expected to respond strongly to inputs weaker than the reference and only to a limited extent to stronger ones.

These properties describe what the operator can do. Whether the assembly size changes in practice depends on how the drives are distributed around the threshold, which is why it is tested in the gate and not assumed.
## 5.5 Input Strength and Background

The gate needs inputs of different strength, but the encoder cannot provide them, because its output is binary and every encoded number activates 21 bits. Input strength is therefore varied after the overlap has been computed, in a relay that stands for layer 4.

### 5.5.1 The Layer 4 Relay

In the canonical microcircuit of Section 1.4, feedforward input reaches layer 4 first and is passed on to layers 2/3. The relay represents this step as a linear function of the overlap,

$$d_i = g\,o_i + b, \tag{5.7}$$

where the gain $g \geq 0$ is the input strength and $b \geq 0$ is a background drive in units of overlap. The reference condition is $g = 1$ and $b = 0$. The relay does not select minicolumns. Inhibition within layer 4 is left out, so that the assembly size depends only on the inhibition rule in L2/3.

The two parameters change the drive in different ways. The gain multiplies all drives and keeps their ratios, as if the same pattern were presented more strongly. The background adds the same amount to every minicolumn, whatever the input is. It keeps the differences between the drives but makes them smaller relative to the mean. Gain and background are varied separately. Changing the number of active input bits instead would change the strength of the drive and its relative spread at the same time.

### 5.5.2 Expected Effects

The effect of the gain on the PV operator follows from Equation (5.6). For the background, inserting $d_i = o_i + b$ into Equation (5.5) shows that minicolumn *i* is active if

$$o_i > \theta\varepsilon + \theta\lambda\bar{o} + (\theta\lambda - 1)\,b, \tag{5.8}$$

where $\bar{o}$ is the mean overlap. Each drive rises by *b*, but the threshold rises by $\theta\lambda b$. If $\theta\lambda > 1$, the threshold rises faster than the drives, so more background can only shrink the assembly, until it is empty. If $\theta\lambda < 1$, more background would enlarge the assembly instead. With $\lambda = 1$, the first case applies whenever the calibrated $\theta$ is above one, which holds in every run (Section 5.6).

Table 5.1 compares this with the other two rules. A fixed threshold does not react to the mean drive, so gain and background can both only enlarge the assembly. Under kWTA, neither changes its size. The opposite directions of gain and background therefore distinguish PV inhibition from both alternatives.

**Table 5.1.** Expected change in assembly size under each inhibition rule. Because overlaps are integers, the size changes in steps and can stay the same between two neighbouring levels.

| **Rule** | **Higher gain** | **More background** |
|---|---|---|
| kWTA | No change | No change |
| Fixed threshold | Grows | Grows |
| PV operator | Grows, with a limit | Shrinks until empty |

## 5.6 Parameters

With $\lambda = 1$, the PV operator has two parameters left to set. The constant $\varepsilon$ was chosen in a pilot study, and the firing threshold $\theta$ is calibrated so that PV inhibition and kWTA start from the same assembly size.

### 5.6.1 The Choice of ε

The value of $\varepsilon$ is given relative to the mean drive of the reference inputs, $\varepsilon = \rho\,\bar{d}_{\mathrm{ref}}$, so that it does not depend on the units of drive. The ratio $\rho$ has to meet two requirements. The assembly must grow with the gain, which rules out $\rho = 0$ (Section 5.4.3), and it must shrink with the background, which requires $\theta\lambda > 1$ (Section 5.5.2).

The second requirement sets an upper limit. In the reference condition, the calibrated threshold on the drive, $\theta(\varepsilon + \lambda\bar{d}_{\mathrm{ref}})$, lies at the drive $d_c$ that separates the *k* most strongly driven minicolumns from the rest. With $\lambda = 1$, the requirement $\theta\lambda > 1$ then becomes

$$\rho < \frac{d_c}{\bar{d}_{\mathrm{ref}}} - 1. \tag{5.9}$$

The limit is higher when the strongest drives lie further above the mean.

The pilot study was conducted before the operator was added to HALO. It used 2048 minicolumns, 1024 input bits, connection probabilities of 0.1, 0.25 and 0.5, and five random seeds. For every ratio, $\theta$ was calibrated again, to an assembly of 41 minicolumns. Background began to enlarge the assembly at a ratio between 0.58 and 0.80, between 0.30 and 0.42, and between 0.16 and 0.22, respectively. Denser connections lower the limit, because they make the drives more alike relative to their mean. The ratio $\rho = 0.1$ lies below the limit at all three densities and is used throughout this thesis. It is an initial model parameter and not a measured biological constant.

### 5.6.2 Calibration of θ

The calibration is done once for each random seed, on 50 reference inputs that encode evenly spaced numbers from the lower part of the encoder range. Their mean drive gives $\varepsilon$. The threshold $\theta$ is then chosen so that the number of active minicolumns, averaged over the 50 inputs, is as close as possible to $k = 40$. The average is used because overlaps are integers. Many minicolumns have the same response, and a small change in $\theta$ adds or removes all of them at once, so a single input rarely gives exactly 40.

After the calibration, $\varepsilon$ and $\theta$ stay fixed, except in the test that varies $\theta$ on purpose (Section 5.7). The fixed-threshold control is calibrated in the same way on the same inputs, with $\lambda = 0$. All three rules therefore start from about the same assembly size, and any later difference comes from how each rule reacts to a change in the drive. The match holds on average and only in the reference condition. Table 5.2 lists the values used.

**Table 5.2.** Parameters of the reference model. Calibrated values are given as the lowest and highest of 10 random seeds.

| **Parameter** | **Symbol** | **Value** |
|---|---|---|
| Minicolumns | *N* | 2048 |
| Input bits | *M* | 256, of which 21 active |
| Potential pool | | 50 % of the input bits |
| Permanence needed for a connection | | 0.5 |
| Assembly size under kWTA | *k* | 40 |
| PV strength | $\lambda$ | 1 |
| Ratio of $\varepsilon$ to the mean reference drive | $\rho$ | 0.1 |
| Constant of the PV operator | $\varepsilon$ | 0.52 to 0.53 (calibrated) |
| Firing threshold | $\theta$ | 1.57 to 1.72 (calibrated) |

## 5.7 Design of the kWTA Gate

The gate asks whether the PV operator behaves differently from kWTA before any later simulation is built on it. It addresses RQ3 and gives the first test of H1a.

### 5.7.1 Procedure

Every run starts from a random seed that determines the connections of the column. After the calibration of Section 5.6.2, the column receives 50 test inputs. They encode evenly spaced numbers between 0.55 and 1, whereas the reference inputs cover the range from 0 to 0.45. No test input shares an active bit with a reference input, so the results do not depend on the inputs to which $\theta$ was fitted.

For each test input, the overlaps are computed once, and the relay turns them into the drive for the chosen gain and background. The same drive is then passed to each inhibition rule. Any difference between the rules therefore comes from the rules themselves and not from the input or the connections. The procedure is repeated for 10 seeds.

### 5.7.2 Conditions

Table 5.3 lists the conditions. In each of them, every factor that is not mentioned stays at its reference value.

**Table 5.3.** Conditions of the gate. The background is given in units of overlap.

| **Factor** | **Levels** | **Purpose** |
|---|---|---|
| Gain *g* | 0, 0.1, 0.25, 0.5, 1, 2, 4 | Response to input strength (RQ3) |
| Background *b* | 0, 0.5, 1, 2, 5, 10 | Response to unspecific drive |
| PV strength $\lambda$ | 0, 0.5, 0.75, 1, 1.25, 1.5, 2 | Control of assembly size by PV (H1a) |
| Fixed threshold, no PV | Gain and background as above | Control for the effect of a threshold alone |
| Threshold $\theta$ | 0.9 and 1.1 times the calibrated value, at every gain | Sensitivity to the calibration |
| Input size *M* | 512 and 1024 bits, at every gain | Dependence on the number of input bits |
| Random input | 1, 5, 10, 21 and 40 active bits | Response to input without structure |

For the larger inputs, the number of active bits is raised to 42 and 84, which keeps the share of active bits the same, and the calibration is repeated. In the last condition, 50 inputs with active bits at random positions replace the encoded numbers.

Three of these conditions were added after the first results were known. The input size was varied because the assembly hardly grew above the reference in some seeds. The fixed threshold was added because a response to input strength alone does not show that normalisation is responsible. The PV strength, which H1a requires to be varied, was added at the same time. All three are marked as later additions in the results.

### 5.7.3 Measures and Criteria

Two measures are taken from every condition: the assembly size and the share of test inputs that leave the assembly empty. Both are averaged over the 50 inputs of a seed. The results report the mean over the 10 seeds together with the lowest and the highest seed, because the seeds and not the single inputs are the independent repetitions.

The gate is passed if the PV operator meets the three criteria of RQ3 (Section 4.2):

1. The assembly size changes with the total input drive.
2. Weak input can leave the assembly empty.
3. The graded response $r_i$ is available after the selection.

The first two must be met in the same parameter setting. If the operator reached them only where every input is silenced, this would count as no demonstrated difference from kWTA. The third criterion is a property of the implementation and is checked by a unit test and not by the simulation. H1a adds a further expectation: with $\varepsilon$ and $\theta$ fixed, the assembly must shrink as $\lambda$ increases.