# Code, 12 November: richer spectral inputs (Oleg's go), two arms

From the head, approved by Thomas. Oleg (12 November): "Point 3 [moments] sounds interesting"; next steps "richer
descriptions of the spectrum sounds good! Also, at each iteration you could enrich the spectral probe with few
additional Ritz values of the state matrix at that iteration."

**GPU budget:** 2 GPUs, free once the 4 jobs now running have finished. So at most 2 runs at a time; plan arms of 2 seeds
(8000 and 8100) and run them one arm after the other.

## Arm W: moments on realistic spectra with a wider network (existing code, launch first)

- Why: C1 (moments, usual spectra) beat every 10-step model on built spectra by up to 1.7 times, but diverged on realistic
  matrices; C2 (moments, realistic mix) was no better than A. Your untested guess: width 16 is too small for the harder mix.
- Run: C2's configuration (realistic mix, MOMENTS=4) with a wider coefficient network (`relu_mlp_norm_hid`, hidden 64),
  if `train_logm_step2r.py` passes the block through; otherwise say what is missing.
- Hypothesis (write yours before launch): W beats C2 and A on the realistic matrices and stays within 1.3 times of C1 on
  built spectra. If W is no better than C2, width is not the limit.

## Arm P: Oleg's per-step Ritz values (new code, build now, launch second)

- Idea: at each step t, run a few Lanczos steps (k about 4 to 8) on the current state matrix and feed the log Ritz values
  to step t's coefficient network, along with the usual input. The recurrence then adapts to how its current polynomial
  maps the spectrum, as PRISM refits its coefficient to the evolving spectrum, instead of fixing every coefficient
  from one look at A.
- Which state matrix: your choice, with a reason (for example the main block, or a residual-like combination such as
  the gap between the current state and log A is not available, so the main block p1 or the block that multiplies A).
- In training (diagonal matrices) the Lanczos run on a state is cheap: the state is a vector of values q_t(λ_i). At
  inference it costs k matrix-vector products per step, far below one matrix product. Count it in the cost table.
- Training spectra: the realistic mix (as A), so that it can be compared with A, C2 and W. Usual 5+5 input, or the
  interval input if you argue it is safer (state which).
- New files only (a subclass of the backbone and a trainer variant, as for the moments). Smoke-test locally, then give
  Thomas the launch commands. Hypothesis before launch: P beats A and C2 on the realistic matrices; say by how much you
  expect.

## Deliver

A results file `phase1_logm/results/step2_next_inputs.md` (hypotheses first), launch commands for each arm when ready,
and short HANDOFF entries. Evaluate both arms with `step2r_eval.py` against A, B, C1, C2 and method 1 (s2int).
