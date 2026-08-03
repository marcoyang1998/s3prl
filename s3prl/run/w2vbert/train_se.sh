#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


bsz=32
lr=2e-4
feature_selection=hidden_states

exp_name=w2vbert-bsz-${bsz}-lr-${lr}-${world_size}-gpus

python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 16630 \
    run_downstream_zipformer.py -m train \
    -c downstream/enhancement_stft/configs/cfg_voicebank.yaml \
    -s $feature_selection \
    -d enhancement_stft \
    -u hf_w2v_bert \
    -o "config.downstream_expert.loaderrc.train_batchsize=${bsz},,config.optimizer.lr=$lr,,config.runner.total_steps=80000" \
    -n SE/${exp_name}

exp_name=w2vbert-bsz-32-lr-2e-4--gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SE/${exp_name}/best-states-dev.ckpt