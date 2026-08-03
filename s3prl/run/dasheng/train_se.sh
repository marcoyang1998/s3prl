#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/dasheng_dev:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################

bsz=32
lr=2e-4
feature_selection=last_hidden_state

dasheng_version=large
exp_name=dasheng-${dasheng_version}-${feature_selection}-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus


python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 16630 \
    run_downstream_zipformer.py -m train \
    -c downstream/enhancement_stft/configs/cfg_voicebank.yaml \
    -s $feature_selection \
    -d enhancement_stft \
    -u dasheng_${dasheng_version} \
    -o "config.downstream_expert.loaderrc.train_batchsize=${bsz},,config.optimizer.lr=$lr,,config.runner.total_steps=80000" \
    -n SE/${exp_name}

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SE/${exp_name}/best-states-dev.ckpt