#!/bin/sh
# s01d helper: wait ~5 min then print the newest training/downstream state
cd "$(dirname "$0")/.."
for i in $(seq ${1:-11}); do sleep 30; done
if [ -f work/DONE_S01D_DOWNSTREAM ]; then echo "DONE_S01D_DOWNSTREAM"; elif [ -f work/S01D_DOWNSTREAM_FAILED ]; then echo "FAILED: $(cat work/S01D_DOWNSTREAM_FAILED)"; else tail -2 work/train-lora4.log; tail -2 work/s01d-downstream.log; fi
