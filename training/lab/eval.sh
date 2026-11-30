#!/bin/bash
# re-run decisions on an existing set (after the worker changed): crops + models + apply
D=$1; rm -rf $D/v; mkdir -p $D/v
[ -f $D/yolo.json ] || python3 /home/claude/lab/yolo.py $D
node /home/claude/lab/chain.js dump $D && python3 /home/claude/lab/models.py $D && DIAG=1 BLUR=1 node /home/claude/lab/chain.js apply $D
