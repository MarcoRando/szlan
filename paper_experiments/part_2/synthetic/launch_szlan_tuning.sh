#!/bin/bash
# Usage: launch_grid.sh input_file
# input_file: lines "algo;target;d;flags" produced by make_grid.py

if [ $# -ne 1 ]; then
    echo "Usage: $0 input_file"
    exit 1
fi

input_file="$1"
max_parallel=50

mkdir -p errors

while IFS= read -r line || [ -n "$line" ]; do
    [ -z "$line" ] && continue

    IFS=';' read -ra fields <<< "$line"

    while [ "$(ps aux | grep "run_synthetic.py" | wc -l)" -ge "$max_parallel" ]; do
        sleep 5
    done

    algo="$fields[0]"
    target="$fields[1]"
    d="$fields[2]"
    flags="$fields[3]"


    nohup python3 run_synthetic.py "$algo" "$target" "$d" "$flags" &
    # oarsub -n "synthetic_grid" -q besteffort \
    #     -l 'walltime=1:30:00' -O /dev/null -E /dev/null \
    #     "bash run_szlan_synth_exp.sh '${fields[0]}' '${fields[1]}' '${fields[2]}' '${fields[3]}'"

#    GPU variant:
#    oarsub -n "synthetic_grid" -q p1 -l 'gpu=1,walltime=6:00:00' -O /dev/null -E ./errors/%jobid%.err \
#        "bash run_exp.sh '${fields[0]}' '${fields[1]}' '${fields[2]}' '${fields[3]}'"

