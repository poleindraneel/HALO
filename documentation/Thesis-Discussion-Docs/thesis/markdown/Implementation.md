# 6 Implementation

This chapter describes how the model of Chapter 5 was built into software and how the code was checked. It covers the parts needed for the gate.

## 6.1 HALO and the Changes Made

HALO is a Python framework for cortical learning models that learn without backpropagation. It existed before this thesis and provides the scalar encoder, the Spatial Pooler with kWTA, Temporal Memory and a configuration system. Three changes were needed to compare PV inhibition with kWTA.

First, the calculation of the drive was separated from the selection of the winners. The original code did both in one method. The drive now has its own function, which reads the state of the column but does not change it. The same drive can therefore be passed to several inhibition rules, as the gate requires (Section 5.7.1).

Second, the PV operator and the layer 4 relay were added as new modules. The PV module contains one function each for the graded response, the selection and the calibration. None of these functions stores a state, so each can be tested separately and used outside a full column.

Third, the inhibition rule became a setting. A new section in the configuration file selects kWTA or PV and sets $\lambda$ and $\rho$. The default is kWTA, so existing configurations behave as before. A column with PV inhibition has to be calibrated before its first use. Without calibration it stops with an error and does not run with an arbitrary threshold. The graded responses to the last input are stored and can be read after the selection, while the binary output keeps the format that Temporal Memory expects.

Table 6.1 lists the files. The gate does not use the full HALO pipeline. Its script combines the encoder, the drive calculation, the relay and the inhibition rules directly, which keeps all other components of HALO out of the comparison.

**Table 6.1.** Files added to or changed in HALO for the gate. The two scripts are in the folder `experiments`, all other files in `halo`.

| **File** | **Status** | **Content** |
|---|---|---|
| `models/inhibition.py` | New | PV response, selection and calibration |
| `models/l4.py` | New | Layer 4 relay with gain and background |
| `models/cortical_unit.py` | Changed | Separate drive calculation, choice of rule, stored graded responses |
| `config/schema.py`, `config/loader.py` | Changed | Settings for the inhibition rule |
| `orchestration/pipeline.py` | Changed | Passes the settings to each column |
| `run_h1a_gate.py` | New | Runs the gate and saves the results |
| `plot_h1a_gate.py` | New | Draws the figures from the saved results |

## 6.2 Verification

The code was checked in three ways. The first check concerns the baseline. A comparison with kWTA is only valid if kWTA still works as it did before the changes. All 224 tests that HALO already had pass without any change to their expected results.

The second check concerns the new code. It is covered by 31 additional unit tests. They compare the PV response and the calibration with examples worked out by hand. They also test the properties derived in Section 5.4: with $\varepsilon = 0$ the selection does not depend on input strength, added background shrinks the assembly, and zero drive activates no minicolumn. Further tests confirm that the stored graded responses match the selected minicolumns, which is the third criterion of the gate, and that invalid settings are rejected.

The third check concerns reproducibility. All random numbers come from fixed seeds, and the gate saves one line for every seed and condition. Running the script again produced an identical result file, also under a different Python version. Every number and figure in the results chapter can therefore be traced back to this file.