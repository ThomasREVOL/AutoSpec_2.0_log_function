#!/usr/bin/env python
"""Paired tables for the no-warm-up test (phase1_logm/results/step1_warmup.md, 8 November): paired_eval.py's Parts D, F
and C, with the arms named by warm-up ('w0.001' for the q1300_inlog_w0001 runs, 'w0.1' for their q1300_inlog twins).

    python phase1_logm/tools/step1/warmup_eval.py --dir job_summary/2026-11-08 --tag w0001
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired_eval  # noqa: E402


def short(m):
    return ('w0.001' if 'w0001' in m else 'w0.1'), int(re.search(r'seed_(\d+)', m).group(1))


paired_eval.short = short

if __name__ == '__main__':
    paired_eval.main()
