#!/bin/bash
# Formal A-class evaluation on the pre-registered 30-state list, frozen configuration.
cd "$(dirname "$0")"
export DISPLAY= CUDA_VISIBLE_DEVICES=1
LOG=logs/formal30.log
mkdir -p logs
echo "[F] start $(date)" >> $LOG

echo "[F] T1 $(date)" >> $LOG
env LOCALIZE_KIND=det DET_MODE=vote YAWNET_DIR=checkpoints/yawnet_t1 DST_DIR=checkpoints/vloc2_t1 \
  DET_BIAS_SRC="0.001,0.0" DET_BIAS_DST="-0.016,-0.015" \
  SERVO_DESCEND_DZ=0.012 SERVO_PLACE_DZ=0.03 \
  python evaluate.py --policy localize --head-dir checkpoints/det_t1s2 \
  --checkpoint models/sft-simpler --task widowx_spoon_on_towel --episodes 30 \
  --eval-config configs/eval_states.json --output-dir results/A_final30/t1 \
  --run-name F30 --flip-mode none --no-video >> $LOG 2>&1

echo "[F] T2 $(date)" >> $LOG
env LOCALIZE_KIND=det DET_MODE=vote SRC_FROM_FULL=1 REFINER_DIR=checkpoints/ref_t2 DST_DIR=checkpoints/vloc_t2 \
  YAW_FIX=0 DET_SRC_Z=0.9379 DET_DST_Z=0.9359 \
  python evaluate.py --policy localize --head-dir checkpoints/det_t2_s0 \
  --checkpoint models/sft-simpler --task widowx_put_eggplant_in_basket --episodes 30 \
  --eval-config configs/eval_states.json --output-dir results/A_final30/t2 \
  --run-name F30 --flip-mode none --no-video >> $LOG 2>&1

echo "[F] T3 $(date)" >> $LOG
env LOCALIZE_KIND=det DET_MODE=vote YAWNET_DIR=checkpoints/yawnet_t3b REFINER_DIR=checkpoints/ref_carrot \
  DST_DIR=checkpoints/vloc_t3 DET_SRC_Z=0.8875 DET_DST_Z=0.8731 \
  DET_BIAS_SRC="0.004,0.002" DET_BIAS_DST="-0.013,-0.010" \
  python evaluate.py --policy localize --head-dir checkpoints/det_carrot_s2 \
  --checkpoint models/sft-simpler --task widowx_carrot_on_plate --episodes 30 \
  --eval-config configs/eval_states.json --output-dir results/A_final30/t3 \
  --run-name F30 --flip-mode none --no-video >> $LOG 2>&1

echo "[F] T4 $(date)" >> $LOG
env LOCALIZE_KIND=det DET_MODE=vote SRC_FROM_FULL=1 DST_DIR=checkpoints/vloc_t4 YAW_FIX=0 COLOR_REFINE=1 \
  COLOR_BIAS_SRC="0.003,0.012" COLOR_BIAS_DST="-0.008,-0.001" \
  DET_SRC_Z=0.8845 DET_DST_Z=0.8845 SERVO_DESCEND_DZ=0.012 SERVO_PLACE_DZ=0.04 \
  python evaluate.py --policy localize --head-dir checkpoints/det_cube_s0 \
  --checkpoint models/sft-simpler --task widowx_stack_cube --episodes 30 \
  --eval-config configs/eval_states.json --output-dir results/A_final30/t4 \
  --run-name F30 --flip-mode none --no-video >> $LOG 2>&1

echo "[F] DONE $(date)" >> $LOG
