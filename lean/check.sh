#!/bin/bash
# Checks the proofs three times. Lean builds them, leanchecker replays the compiled files in the
# kernel of Lean, and Nanoda, a checker written independently in Rust, checks them once more.
# Lean 4.37.1 includes the three programs.
set -euo pipefail
cd "$(dirname "$0")"

lake build
lake env leanchecker LowMem.Plan LowMem.Numbers
echo "leanchecker: no errors"

# The theorems of the paper and everything that they use, down to the axioms.
names=$(sed -n 's/^theorem \([A-Za-z_]*\).*/LowMem.\1/p' LowMem/Plan.lean LowMem/Numbers.lean)
mkdir -p .lake/check
lake env leanexport LowMem.Plan LowMem.Numbers -- $names > .lake/check/proofs.export
lake env nanoda_bin nanoda.json
