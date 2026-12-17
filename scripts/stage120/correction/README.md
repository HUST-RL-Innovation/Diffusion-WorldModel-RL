# Stage 12.0 corrections

These are the corrected crossed-grid analysis scripts from the readiness review.
They are separate from the earlier `scripts/stage120/bootstrap.py` and
`x01_boot.py`; the paper uses these outputs.

```bash
cd scripts/stage120/correction
python -B read_inputs.py /path/to/repo
python -B estimates.py
python -B verify_and_net.py
python -B figure.py
```

`read_inputs.py` expects `docs/results/stage120_{r05,r06,r07,r08,x01,x02a,x02b}/*_results.tar.gz`
and the corresponding frozen/choice files. Copy the archives from the external
artifact package first (see `REPRODUCE.md`).

The validated outputs and the review note are in
`docs/results/stage120_correction/` and its `review/` subdirectory.
