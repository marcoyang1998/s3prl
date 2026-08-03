#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/dasheng_dev:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################

lr=1e-4
bsz=16
# wavlm: 128, 1e-4

task=ASR
dasheng_version=large
feature_selection=last_hidden_state

exp_name=dasheng-${dasheng_version}-${feature_selection}-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus

# python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 10991 \
#     run_downstream_zipformer.py -m train \
#     -c ./downstream/asr/config.yaml \
#     -d asr \
#     -s $feature_selection \
#     -u dasheng_${dasheng_version} \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.train_batch_size=$bsz,,config.downstream_expert.datarc.batch_size=$bsz" \
#     -n $task/$exp_name

exp_name=dasheng-large-last_hidden_state-bsz-16-lr-1e-4-4-gpus
python3 run_downstream_zipformer.py -m evaluate \
    -t "test-clean" -e result/downstream/$task/$exp_name/dev-clean-best.ckpt