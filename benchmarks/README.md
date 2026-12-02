# Listing 1 calibration

The Python runner uses the 6 × 6 calibration data, all 26 observation times, the scalar covariance model (`sigma2R`), a two-strip episode window and 20 marginal emulator draws. Both profiles validate the prepared emulator on the ten held-out runs and recover posterior field, discrepancy and observation draws at all 36 sites.

| Profile | Conditional fits | Chains per fit | Warmup + sampling per chain | Pooled draws |
| --- | ---: | ---: | ---: | ---: |
| Pilot | First of 20 | 4 | 100 + 100 | 200 |
| Manuscript | All 20 | 4 | 1,000 + 1,000 | 4,000 |

From the project root with the calibration extra and CmdStan installed, run either command. `--workers` sets the number of concurrent conditional fits. The checkpoint directory lets the manuscript run resume after a completed conditional.

```sh
python benchmarks/listing1.py --profile pilot --output benchmarks/results/listing1/pilot.json
python benchmarks/listing1.py --profile manuscript --workers 8 --checkpoint-dir benchmarks/.cache/listing1 --output benchmarks/results/listing1/manuscript.json
```

For the local development installation used for the checked-in pilot, activate the environment and point CmdStanPy to the local toolchain first. Single-threaded BLAS was used for these timings.

```sh
source .venv/bin/activate
export CMDSTAN="$PWD/.venv/cmdstan/cmdstan-2.40.0"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Same-draw comparison with R

The comparison script starts R spDBL 1.2.1, fits the reference emulator, and passes the 20 coefficient and covariance draws through temporary binary files. Both languages fit their own design GPs and predict all 9,360 held-out field values. It also compares the change in calibration log density between two parameter vectors using the same field data, emulator draw, precision vector and priors. Taking the difference removes parameter-independent normalization constants.

```sh
python benchmarks/check_listing1.py --output benchmarks/results/listing1/parity.json
```

The R package must be available to `Rscript`. Set `R_LIBS` if version 1.2.1 is installed in a separate R library. The manuscript's archived R run used version 1.2.0 at commit `b4cfd32`. Its parameter summaries include contributions from all 20 conditional fits. [Archived R output](https://github.com/xiangchen-stat/spDBL/blob/4fb1a4f/benchmarks/results/listing1/listing1_output.txt)

## Local results

The same-draw comparison gave maximum absolute differences of 0.0000302 for predictive means and 0.00000344 for predictive standard deviations. The log-density change differed by 0.00000262. [Comparison report](results/listing1/parity.json)

The Python pilot took 26.5 seconds on the local Apple Silicon machine. The four short chains recorded zero divergences and zero maximum-tree-depth hits. The largest per-parameter R-hat was 1.038. CmdStan reported rejected proposals with a non-positive-definite covariance. These settings exercise the workflow and provide a timing estimate. [Pilot report](results/listing1/pilot.json)

## Hoffman2

The Slurm script runs the manuscript profile in a dedicated working directory on shared storage. Create `input/`, `wheels/`, and `logs/` there. Put the Python wheel built from this checkout, `benchmarks/listing1.py`, and the CmdStan 2.40.0 release archive in `input/`. On the login node, use `module load python/3.12.13` and `python3 -m pip download --only-binary=:all: -d wheels cmdstanpy==1.3.2 numpy==2.4.6 scipy==1.17.1` to stage the Linux dependencies. Submit from the working directory with `sbatch /path/to/listing1.sbatch`. The compute job builds CmdStan, runs 20 emulator conditionals concurrently and writes `reports/manuscript.json` plus one archive per conditional in `checkpoints/`. Resubmitting in the same directory reuses compatible checkpoints. [Slurm script](hoffman2/listing1.sbatch)

Hoffman2 job `3809444` completed the manuscript profile on December 2, 2026 on node `n1149` (Intel Xeon 6 6736P, 20 CPUs). Total job time was 26 min 3 s, including setup. Calibration and recovery took 20 min 12 s. The result contains 4,000 equally weighted posterior samples across 20 conditional fits. Each field array has shape `(4000, 26, 36)`. The 20 downloaded NumPy checkpoint archives in `results/listing1/checkpoints/` matched their cluster SHA-256 checksums. [Full report](results/listing1/manuscript.json) · [Slurm accounting](results/listing1/slurm-3809444.txt)

| Free parameter | Python posterior mean | Python central 95% interval | Archived R posterior mean |
| --- | ---: | --- | ---: |
| eta1 | 2.974919 | 2.915896–3.039842 | 2.974253 |
| eta2 | 0.306704 | 0.282209–0.319741 | 0.306549 |
| alpha2 | 0.104599 | 0.097996–0.111362 | 0.104639 |

Across the conditional fits, the largest R-hat was 1.0081 and the smallest bulk and tail effective sample sizes were 2,150 and 895. Stan logged rejected proposals with a non-positive-definite covariance matrix or a precision of zero. The sampler recorded zero post-warmup divergences and zero maximum-tree-depth hits. The ten held-out runs had offline RMSE 0.3134 and 96.52% coverage for the nominal 95% pointwise intervals.
