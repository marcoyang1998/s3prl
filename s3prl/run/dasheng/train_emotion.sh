#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/dasheng_dev:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH

pip install dasheng
#########################################

dasheng_version=large
feature_selection=hidden_states
bsz=16
lr=5e-6

task=emotion

for test_fold in fold1 fold2 fold3 fold4 fold5; do
    exp_name=dasheng-${dasheng_version}-${feature_selection}-${test_fold}-lr-${lr}-bsz-${bsz}-1gpus
    python3 -m torch.distributed.launch --nproc_per_node 1 --master_port 13848 \
        run_downstream_zipformer.py -m train \
        -d emotion -c downstream/emotion/config.yaml \
        -s $feature_selection \
        -n emotion/${exp_name} \
        -u dasheng_${dasheng_version} \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.test_fold='$test_fold',,config.downstream_expert.datarc.train_batch_size=$bsz"
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/$task/${exp_name}/dev-best.ckpt
done

