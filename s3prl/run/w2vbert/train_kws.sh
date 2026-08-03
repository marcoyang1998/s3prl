#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder


export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


bsz=256
lr=1e-5
# wavlm config: 512, 1e-5

task=KWS
feature_selection=hidden_states

exp_name=w2vbert-bsz-${bsz}-lr-${lr}-$GPU_COUNT-gpus

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master-port 15132 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/speech_commands/config.yaml \
    -s $feature_selection \
    -n $task/${exp_name} \
    -u hf_w2v_bert \
    -o "config.downstream_expert.datarc.batch_size=$bsz,,config.optimizer.lr=$lr,,config.runner.total_steps=50000" \
    -d speech_commands

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/$task/${exp_name}/dev-best.ckpt