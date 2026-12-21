# Preparation-time software checks
Python syntax compilation of the reconstructed script and unit tests: passed.
Colab launcher code-cell syntax parsing: passed.
Synthetic software unit checks: 5/5 passed (partition arithmetic, training-only preprocessing behavior, MixUp interpolation and deterministic label policy, probability averaging and metrics, paired statistics and correction).
Historical notebook and audit utilities: byte-for-byte identical to the prior recovered-source archive.
No actual diabetes dataset, model training, final evaluation, clinical validation, or full dependency installation was executed here. No research performance metrics are provided by these checks.
Preparation environment: Python 3.12.16; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; scikit-learn 1.8.0. These are not the proposed pinned environment or the historical environment.
