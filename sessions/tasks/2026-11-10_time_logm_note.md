# Edit for Thomas, 10 November: a timing caveat in `time_logm.py`'s docstring

From Code (`autospec-2-0-log-function-1f`), at the head's suggestion. One edit, docstring only, no change in behaviour.

**Why.** A GPU case timed right after scipy's logm runs 4 to 13 times slower: at n = 1000 the learned recurrence went from
36 to 258 ms, and Chebyshev from 38 to 491 ms (`phase1_logm/results/step2_fixed_accuracy.md`, part 2). `time_logm.py`'s
order happened to avoid it: logm comes first in each repeat and is followed by CPU cases. But its results depend on that
order, and the next reader of the tool should know. The newer tools (`time_fixed_accuracy.py --devices`,
`real_matrices.py`) time the GPU cases as their own group.

## `phase1_logm/tools/step2/time_logm.py`

Before:
```python
Accuracy: ||L - logm(A)||_F / ||logm(A)||_F. A method whose single run takes more than 20 s is repeated 3 times instead
of --repeats (noted in the table).
```
After:
```python
Accuracy: ||L - logm(A)||_F / ||logm(A)||_F. A method whose single run takes more than 20 s is repeated 3 times instead
of --repeats (noted in the table).
Caveat (10 November): a GPU case timed right after scipy's logm runs 4 to 13 times slower (MKL threads spinning, or the
GPU clocking down while logm runs alone). Here logm is followed by CPU cases, so the GPU rows are not affected; keep it
that way, or time the GPU cases as their own group (time_fixed_accuracy.py --devices gpu, real_matrices.py).
```
