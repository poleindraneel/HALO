# 5 Methodology

## 5.4 The PV Operator

The baseline of Section 5.3 selects a fixed number of minicolumns by rank. The PV operator replaces this selection step and leaves everything before it unchanged. Its form follows the description of PV cells in Section 1.3. They act close to the site where spikes are initiated, so the operator is applied to the summed drive of a minicolumn and not to its separate inputs. Their local connections are dense and relatively non-selective [1], so all minicolumns share one inhibitory signal. That this signal divides the drive is a modelling choice, for the reasons given in Section 2.6.1.

### 5.4.1 Definition

Let $d_i \geq 0$ be the drive to minicolumn *i*, and let *N* be the number of minicolumns. The operator first computes a graded response,

$$r_i = \frac{d_i}{\varepsilon + \lambda \bar{d}}, \qquad \bar{d} = \frac{1}{N} \sum_{j=1}^{N} d_j, \tag{5.1}$$

where $\lambda \geq 0$ is the strength of PV inhibition and $\varepsilon > 0$ is a constant in units of drive. A minicolumn becomes active if its response exceeds a firing threshold $\theta > 0$,

$$a_i = \begin{cases} 1 & \text{if } r_i > \theta, \\ 0 & \text{otherwise.} \end{cases} \tag{5.2}$$

The assembly size is the number of active minicolumns, $\sum_i a_i$. It is a result of the operator and not one of its parameters. The binary vector *a* has the same format as the output of kWTA, and the graded responses $r_i$ are kept alongside it. The response is computed in a single step from the current drive, so the time course of PV inhibition is not modelled.

Equation (5.1) is a special case of the standard normalisation model in Equation (2.1), with $n = 1$, $\gamma = N/\lambda$ and $\sigma = N\varepsilon/\lambda$ for $\lambda > 0$. Writing the pool as a mean instead of a sum does not change the operator, but it gives $\lambda$ a meaning that does not depend on the number of minicolumns. The exponent is fixed at one, the simplest case, so that the steepness of the response is not an additional parameter.

The three parameters are not independent. Multiplying $\theta$ by a constant and dividing $\varepsilon$ and $\lambda$ by the same constant leaves every $a_i$ unchanged. One of them can therefore be fixed freely, and the reference model uses $\lambda = 1$. Section 5.6 describes how $\varepsilon$ and $\theta$ are then set. When the strength of PV inhibition is varied to test H1a, $\varepsilon$ and $\theta$ keep these values.

### 5.4.2 An Input-Dependent Threshold

Combining Equations (5.1) and (5.2) shows what the operator does to the drive. Minicolumn *i* is active if

$$d_i > \theta\varepsilon + \theta\lambda\bar{d}. \tag{5.3}$$

PV inhibition thus acts as a threshold on the drive that rises with the mean drive of the population. Three properties follow.

First, the ranking of the minicolumns is preserved. If a minicolumn is active, every minicolumn with a larger drive is active as well. The PV operator and kWTA therefore favour the same minicolumns and differ in how many they admit.

Second, the assembly size has no preset value. The assembly is empty whenever the largest drive does not exceed the threshold, whereas the kWTA baseline returns *k* minicolumns even if every drive is zero.

Third, without PV inhibition ($\lambda = 0$) the second term disappears and a fixed threshold remains. A fixed threshold also lets the assembly size vary with the input, so variation alone does not show an effect of normalisation. For this reason, a fixed threshold without PV inhibition is included as a control in Section 5.7.

### 5.4.3 The Role of ε

The constant $\varepsilon$ decides whether the operator can respond to input strength at all. If the drive of every minicolumn is multiplied by a gain $g > 0$, the response becomes

$$r_i(g) = \frac{g\,d_i}{\varepsilon + \lambda g \bar{d}} = \frac{d_i}{\varepsilon/g + \lambda \bar{d}}. \tag{5.4}$$

For $\varepsilon = 0$ the gain cancels. The operator then selects the same minicolumns at every input strength, which makes it as insensitive to strength as kWTA, and the first criterion of RQ3 could not be met.

For $\varepsilon > 0$ and $\lambda > 0$, the response of every driven minicolumn rises with the gain, so a stronger version of the same pattern can enlarge the assembly but never shrink it. The two limits of Equation (5.4) show where this matters. As *g* approaches zero, all responses approach zero and the assembly becomes empty. As *g* grows, each response approaches $d_i/(\lambda\bar{d})$ and the influence of $\varepsilon$ disappears. Relative to its value at $g = 1$, a response can rise by at most a factor of $1 + \varepsilon/(\lambda\bar{d})$. With $\lambda = 1$ and $\varepsilon$ set to one tenth of the mean reference drive, as in this thesis, this is an increase of about 10 % for a typical reference input. The operator is therefore expected to respond strongly to inputs weaker than the reference and only to a limited extent to stronger ones.

These properties describe what the operator can do. Whether the assembly size changes in practice depends on how the drives are distributed around the threshold, which is why it is tested in the gate and not assumed.