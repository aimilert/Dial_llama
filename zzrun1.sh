#!/usr/bin/env bash


./target/release/spm-cli \
  --mode master \
  --api 0.0.0.0:8082 \
  --vision-rknn /home/firefly/Documents/Spm_llama/vision_448.rknn \
  --vision-fixed-side 448
