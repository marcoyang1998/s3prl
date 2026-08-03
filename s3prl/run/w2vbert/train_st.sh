#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################

max_tokens=20000
lr=1e-3
accum_grad=1
world_size=4

total_steps=24000
# max_tokens=160000
# wavlm config: 1e-3 160k


feature_selection=hidden_states
exp_name=w2vbert-bsz-${bsz}-lr-${lr}-${world_size}-gpus

python3 -m torch.distributed.launch --nproc_per_node $world_size --master_port 18891 \
    run_downstream_zipformer.py -m train \
    -s $feature_selection \
    -n ST/${exp_name} \
    -u hf_w2v_bert \
    -o "config.downstream_expert.datarc.max_tokens=$max_tokens,,config.optimizer.lr=$lr,,config.runner.gradient_accumulate_steps=$accum_grad,,config.runner.total_steps=$total_steps" \
    -d speech_translation

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/ST/${exp_name}/dev-best.ckpt \
    -o "config.downstream_expert.datarc.max_tokens=10000"