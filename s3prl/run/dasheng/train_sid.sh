#!/bin/bash

#### PYTHON env #####
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

work_dir=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
cd $work_dir

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/dasheng_dev:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH

######################

dasheng_version=large
feature_selection=last_hidden_state
bsz=32
lr=2e-2

exp_name=dasheng-${dasheng_version}-feature-${feature_selection}-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 16061 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/voxceleb1/config.yaml \
    -s $feature_selection \
    -n SID/${exp_name} \
    -u dasheng_${dasheng_version} \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr" \
    -d voxceleb1

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SID/${exp_name}/dev-best.ckpt