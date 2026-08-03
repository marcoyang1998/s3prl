#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


lr=1e-4
bsz=32
# wavlm: 128, 1e-4

task=ASR
feature=hidden_states

exp_name=w2vbert-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus
# exp_name=exp-debug

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 10991 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/asr/config.yaml \
    -d asr \
    -s $feature \
    -u hf_w2v_bert \
    -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.train_batch_size=$bsz,,config.downstream_expert.datarc.batch_size=$bsz" \
    -n $task/$exp_name

exp_name=w2vbert-bsz-32-lr-1e-4-4-gpus
python3 run_downstream_zipformer.py -m evaluate -s $feature \
    -t "test-clean" -e result/downstream/$task/$exp_name/dev-clean-best.ckpt