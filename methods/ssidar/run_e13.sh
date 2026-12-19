#!/bin/bash
# [E13] patchsize-1 pilot, one lane (EXPERIMENTS.md, Round 14 pre-registrations). Wrapper so resume_after_boot.sh can relaunch it.
cd "$(dirname "$0")" && exec bash run_q.sh E13 1
