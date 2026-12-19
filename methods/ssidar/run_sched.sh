#!/bin/bash
# Shared fair-scheduled queue S (Round 15+; shared/tools/sched.py writes S_queue.txt). At most 2 GPU jobs in total:
# lane 1 starts when the E13 pilot lane ends, lane 2 when E12 (its own lane) ends. Lanes wait for new jobs until S_STOP exists.
cd "$(dirname "$0")" && LANE_GATES="E13_DONE E12_DONE" PERSIST=1 exec bash run_q.sh S 2
