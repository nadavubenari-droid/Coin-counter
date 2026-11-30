#!/bin/bash
# one round of attack: generate N scenes from seed S into D, run every engine, report
D=$1; N=$2; S=$3
set -e; rm -rf $D; mkdir -p $D/v
python3 /home/claude/lab/gen.py $D $N $S
python3 /home/claude/lab/yolo.py $D
node /home/claude/lab/chain.js dump $D
python3 /home/claude/lab/models.py $D
BLUR=1 node /home/claude/lab/chain.js apply $D
