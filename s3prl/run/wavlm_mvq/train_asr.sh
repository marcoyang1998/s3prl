#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


lr=1e-4
bsz=64
# wavlm: 128, 1e-4

task=ASR
wavlm_version=base+
feature_selection=hidden_states

ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base+-lr-0.025-mask-p-0.65-l-10-cha-p-0.0-l-0-wavlm-mvq-md-400-8-gpus-fp32/iter-300000-avg-4.pt

exp_name=wavlm-mvq-${feature_selection}-md3200-300k-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus

# python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 10991 \
#     run_downstream_zipformer.py -m train \
#     -c ./downstream/asr/config.yaml \
#     -d asr \
#     -s $feature_selection \
#     -u wavlm_mvq_base_plus -k $ckpt \
#     --zipformer_layer_wise \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.train_batch_size=$bsz,,config.downstream_expert.datarc.batch_size=$bsz,,config.runner.total_steps=60000" \
#     -n $task/$exp_name

exp_name=zipformer-95m_uniform_v2_out_ds_1-hidden_states-wavlm-kmeans-2000-md4800-300k-bsz-64-lr-2e-4-ngpu-2

python3 run_downstream_zipformer.py -m evaluate -s $feature_selection \
    -t "test-clean" -e result/downstream/$task/$exp_name/dev-clean-best.ckpt