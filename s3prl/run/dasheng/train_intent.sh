#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/dasheng_dev:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################

dasheng_version=large
feature_selection=last_hidden_state
bsz=64
lr=5e-4
# wavlm: 128, 5e-4

exp_name=dasheng-${dasheng_version}-${feature_selection}-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus
# exp_name=daseng_large_debug

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 12341 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/fluent_commands/config.yaml \
    -s $feature_selection \
    -d fluent_commands \
    -u dasheng_${dasheng_version} \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr" \
    -n IC/$exp_name

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/IC/$exp_name/dev-best.ckpt