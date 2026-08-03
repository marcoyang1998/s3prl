#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


bsz=256
lr=1e-5
# wavlm config: 512, 1e-5

task=KWS
wavlm_version=base+
feature_selection=hidden_states

ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base+-lr-0.025-mask-p-0.65-l-10-cha-p-0.0-l-0-wavlm-mvq-md-400-8-gpus-fp32/iter-300000-avg-4.pt

exp_name=wavlm-mvq-${feature_selection}-md3200-300k-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master-port 15132 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/speech_commands/config.yaml \
    -s $feature_selection \
    -n $task/${exp_name} \
    -u wavlm_mvq_base_plus -k $ckpt \
    -o "config.downstream_expert.datarc.batch_size=$bsz,,config.optimizer.lr=$lr,,config.runner.total_steps=50000" \
    -d speech_commands

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/$task/${exp_name}/dev-best.ckpt