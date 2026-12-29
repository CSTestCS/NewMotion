"""NewMotion - turn video footage of a character into a Mixamo-compatible animation."""
import os

# The solvers multiply many small matrices; a BLAS thread pool per product is
# far slower than one thread.  This must be set before NumPy is first imported.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

__version__ = "0.1.0"
APP_NAME = "NewMotion"
