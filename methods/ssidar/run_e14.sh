#!/bin/bash
# [E14] resolution 320 pilot (EXPERIMENTS.md, Round 14 pre-registrations). Lane 1 starts when E12 ends; lane 2 when the E12 tail and E13 end.
# This keeps at most 3 training jobs: E12 lanes (2) are gone before lane 1 starts; tail + E13 + lane 1 = 3.
cd "$(dirname "$0")" && LANE_GATES="E12_DONE E12_TAIL_DONE+E13_DONE+E1516_DONE" exec bash run_q.sh E14 2
