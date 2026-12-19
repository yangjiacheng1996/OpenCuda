#!/usr/bin/env bash
# SA-0174 — symbol classification tables for the understanding doc.
set -uo pipefail
W="$HOME/sa0174-work"
echo "########## CUSOLVER GAP (102 real symbols) ##########"
echo "-- source: \$W/miss.txt (132 nm tokens minus 2 artifacts: cublas, cublasLt)"
# config family
echo "== config/setter family =="
grep -E 'cublasSet(AtomicsMode|EmulationStrategy|EnvironmentMode|MatrixAsync)$' "$W/miss.txt" | sed 's/^/   /'
echo "== I-family (index amax/amin) =="
grep -E 'cublasI[cz]amax_v2$' "$W/miss.txt" | sed 's/^/   /'
echo "== by type letter (S/D/C/Z) count =="
grep -oE 'cublas[SDCZ]' "$W/miss.txt" | sort | uniq -c | sed 's/^/   /'
echo "== op families (suffix after type letter, _v2/_64 stripped) =="
grep -vE 'cublasSet(AtomicsMode|EmulationStrategy|EnvironmentMode|MatrixAsync)$|cublasI[cz]amax_v2$' "$W/miss.txt" \
 | sed -E 's/^cublas//; s/^[SDCZ]//; s/_v2_64$//; s/_v2$//; s/_64$//' | sort | uniq -c | sort -rn | sed 's/^/   /'
echo
echo "########## LINALG GAP (87 real C cublas symbols) ##########"
echo "-- source: \$W/linalg_catA_gap.txt (libtorch_cuda_linalg catA refs minus our surface)"
echo "== by type letter =="
grep -oE 'cublas[SDCZ]' "$W/linalg_catA_gap.txt" | sort | uniq -c | sed 's/^/   /'
echo "== I-family (amin) + async utilities =="
grep -E 'cublasI[cz]amin_v2$|Async$' "$W/linalg_catA_gap.txt" | sed 's/^/   /'
echo "== op families =="
grep -vE 'cublasI[cz]amin_v2$|Async$' "$W/linalg_catA_gap.txt" \
 | sed -E 's/^cublas//; s/^[SDCZ]//; s/_v2_64$//; s/_v2$//; s/_64$//' | sort | uniq -c | sort -rn | sed 's/^/   /'
echo
echo "########## TIER ASSIGNMENT ##########"
echo "Tier A (real, config setters w/ public sig): SetAtomicsMode, SetEmulationStrategy"
echo "Tier B (existence stubs, loud NOT_SUPPORTED): the other 100 cusolver-gap + 87 linalg-gap"
echo "PROMOTED to REAL (trsm): cublasStrsmBatched, cublasStrsm_v2 (fp32, OWN substitution kernel)"
echo "  (these 2 were SA-0163 STUB-tier symbols, removed from cublas163_stubs.c)"
echo CLASSIFY-DONE
