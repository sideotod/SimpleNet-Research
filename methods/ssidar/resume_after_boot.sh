#!/bin/bash
# Restart experiment queues after a WSL reboot. Run by hand: bash resume_after_boot.sh now
# Installed as an @reboot crontab entry (user approved 2026-12-11); without "now" it first waits 90 s for the VM to settle.
# ACTIVE_QUEUES lines: <script> <run prefix> <exit codes file> <claims dir> <done marker>
# A run directory with that prefix and no exit-code line is incomplete: it is moved to simplenet_mvtec_srs_interrupted_<date>
# (never deleted or overwritten) and its claim is released, so the queue retrains it from scratch.
export PATH="$HOME/miniconda3/envs/simplenet/bin:$PATH"
cd "$HOME/Projects/SimpleNet_final_20261209" || exit 1
R=results/MVTecAD_Results/simplenet_mvtec_srs
I=results/MVTecAD_Results/simplenet_mvtec_srs_interrupted_$(date +%Y%m%d)
[ "${1:-}" = now ] || sleep 90
echo "== resume_after_boot $(date -Is) uptime-since $(uptime -s)"
pgrep -f "python main.py" >/dev/null && { echo "training already running; nothing done"; exit 0; }
test -f ACTIVE_QUEUES || { echo "no ACTIVE_QUEUES"; exit 0; }
# run_q.sh (new version) records each popped job in <EXP>_inflight/<NAME>: move its partial run aside and requeue it first
for f in "$R"/*_inflight/*; do
    [ -f "$f" ] || continue
    exp=$(basename "$(dirname "$f")"); exp=${exp%_inflight}; n=$(basename "$f"); line=$(cat "$f")
    if [ -d "$R/$n" ] && ! grep -qE "^$n [0-9]+ " "$R/${exp}_exit_codes.txt" 2>/dev/null; then
        mkdir -p "$I"; dst="$I/${n}_reboot$(date +%H%M)"
        test -e "$dst" && { echo "refusing to overwrite $dst"; continue; }
        mv "$R/$n" "$dst" && echo "moved incomplete $n -> $dst"
        echo "$n moved_incomplete_after_reboot $(date -Is)" >> "$R/${exp}_exit_codes.txt"
    fi
    q="$R/${exp}_queue.txt"; { echo "$line"; cat "$q" 2>/dev/null; } > "$q.new" && mv "$q.new" "$q" && rm -f "$f" && echo "requeued $n ($exp)"
done
while read -r script prefix codes claims done; do
    [ -z "$script" ] || [ "${script:0:1}" = "#" ] && continue
    test -e "$R/$done" && { echo "$script: already done"; continue; }
    for d in "$R"/${prefix}*; do
        [ -d "$d" ] || continue
        n=$(basename "$d")
        grep -qE "^$n [0-9]+ " "$R/$codes" && continue  # only a numeric exit code (0 or 99) marks a finished run
        mkdir -p "$I"; dst="$I/${n}_reboot$(date +%H%M)"
        test -e "$dst" && { echo "refusing to overwrite $dst"; continue; }
        mv "$d" "$dst" && echo "moved incomplete $n -> $dst"
        rmdir "$R/$claims/${n#$prefix}" 2>/dev/null && echo "released claim ${n#$prefix}"
        echo "$n moved_incomplete_after_reboot $(date -Is)" >> "$R/$codes"
        orig="$R/${codes%_exit_codes.txt}_queue.orig.txt"  # run_q.sh queues: the popped job must go back on the queue
        if test -f "$orig" && line=$(grep -m1 "^$n " "$orig"); then
            q="$R/${codes%_exit_codes.txt}_queue.txt"; { echo "$line"; cat "$q" 2>/dev/null; } > "$q.new" && mv "$q.new" "$q" && echo "requeued $n"
        fi
    done
    s=${script%.sh}_boot$(date +%H%M)
    tmux new -d -s "$s" "bash $script" && echo "relaunched $script in tmux $s"
done < ACTIVE_QUEUES
