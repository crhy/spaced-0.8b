#!/bin/bash
work/venv/bin/python work/llama.cpp/convert_hf_to_gguf.py work/base --outfile work/gguf/base-f32.gguf --outtype f32 > work/conv_base.log 2>&1
echo DONE_CONV >> work/conv_base.log
