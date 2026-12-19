#!/bin/bash
# [E12 relaunch after the 13:09 OOM] Remaining GDr288s1 classes through run_q.sh (EXP=E12: same exit-code file and E12_DONE marker).
# One lane only: the other GPU slot belongs to the shared fair-scheduled queue S (run_sched.sh); at most 2 GPU jobs in total.
cd "$(dirname "$0")" && exec bash run_q.sh E12 1
