#!/usr/bin/env bash
# Phase 1's checkpoint matrix: reference logits in each checkpoint's trained
# layout, then a load in every other layout, then the negative controls.
# Needs 4 GPUs and the three checkpoints, trained (in the training env) with:
#
#   C="--seq-len 128 --num-heads 8 --dropout 0 --num-steps 20"
#   torchrun --standalone --nproc-per-node 4 -m train.train $C \
#       --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 \
#       --output-dir checkpoints/phase1/tp2pp2
#   torchrun --standalone --nproc-per-node 2 -m train.train $C \
#       --num-moe-experts 4 --moe-ffn-hidden-size 1024 --moe-token-dispatcher-type alltoall \
#       --moe-grouped-gemm --expert-model-parallel-size 2 --output-dir checkpoints/phase1/moe_ep2_grouped
#   torchrun --standalone --nproc-per-node 2 -m train.train $C \
#       --num-moe-experts 4 --moe-ffn-hidden-size 1024 \
#       --tensor-model-parallel-size 2 --sequence-parallel --output-dir checkpoints/phase1/moe_tp2sp_seq
cd "$(dirname "$0")/.."
C=checkpoints/phase1
T="torchrun --standalone"
chk() { local n=$1; shift; $T --nproc-per-node $n -m tools.check_checkpoint "$@" 2>&1 | grep --line-buffered -E "^\[(ok|FAIL|saved)\]|Error:"; }

echo "### dense, trained TP2 x PP2"
chk 4 $C/tp2pp2/final --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --save-reference $C/ref_tp2pp2.pt
chk 1 $C/tp2pp2/final --reference $C/ref_tp2pp2.pt
chk 2 $C/tp2pp2/final --tensor-model-parallel-size 2 --reference $C/ref_tp2pp2.pt
chk 4 $C/tp2pp2/final --tensor-model-parallel-size 4 --reference $C/ref_tp2pp2.pt
chk 4 $C/tp2pp2/final --tensor-model-parallel-size 4 --sequence-parallel --reference $C/ref_tp2pp2.pt
chk 2 $C/tp2pp2/final --pipeline-model-parallel-size 2 --reference $C/ref_tp2pp2.pt
chk 4 $C/tp2pp2/final --pipeline-model-parallel-size 4 --reference $C/ref_tp2pp2.pt
chk 4 $C/tp2pp2/final --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 2 --reference $C/ref_tp2pp2.pt
echo "### negative controls (must FAIL)"
chk 1 $C/tp2pp2/final --reference $C/ref_tp2pp2.pt --break tp-order
chk 2 $C/tp2pp2/final --pipeline-model-parallel-size 2 --reference $C/ref_tp2pp2.pt --break pp-offset
chk 4 $C/tp2pp2/final --pipeline-model-parallel-size 4 --reference $C/ref_tp2pp2.pt --break pp-offset

echo "### MoE grouped, all-to-all, trained EP2 (DP2)"
chk 2 $C/moe_ep2_grouped/final --expert-model-parallel-size 2 --save-reference $C/ref_moe_ep2.pt
chk 1 $C/moe_ep2_grouped/final --reference $C/ref_moe_ep2.pt
chk 2 $C/moe_ep2_grouped/final --tensor-model-parallel-size 2 --sequence-parallel --reference $C/ref_moe_ep2.pt
chk 2 $C/moe_ep2_grouped/final --pipeline-model-parallel-size 2 --reference $C/ref_moe_ep2.pt

echo "### MoE sequential, all-gather, trained TP2 + SP"
chk 2 $C/moe_tp2sp_seq/final --tensor-model-parallel-size 2 --sequence-parallel --save-reference $C/ref_moe_seq.pt
chk 1 $C/moe_tp2sp_seq/final --reference $C/ref_moe_seq.pt
chk 4 $C/moe_tp2sp_seq/final --tensor-model-parallel-size 4 --reference $C/ref_moe_seq.pt
chk 4 $C/moe_tp2sp_seq/final --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --reference $C/ref_moe_seq.pt
echo "### negative control (must FAIL)"
chk 1 $C/moe_tp2sp_seq/final --reference $C/ref_moe_seq.pt --break tp-order
