#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt

bsz=16
lr=5e-4
# wavlm config: bsz 64, lr 5e-4

task=SS
model_version=95m_uniform_v2_out_ds_1
feature_selection=hidden_states
exp_name=zipformer-${model_version}-${feature_selection}-wavlm-large-mvq-md4800-100k-token-mixing-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT


python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 13120 \
    run_downstream_zipformer.py -m train \
    -s $feature_selection \
    -c downstream/separation_stft/configs/cfg.yaml \
    -g upstream/log_stft/stft_mag.yaml \
    -n ${task}/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.optimizer.lr=$lr,,config.downstream_expert.loaderrc.train_batchsize=$bsz,,config.runner.total_steps=60000" \
    -d separation_stft

# exp_name=zipformer-95m_uniform_v2_out_ds_1-hidden_states-wavlm-large-mvq-md4800-100k-batch-mixing-bsz-16-lr-5e-4-ngpu-4
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/${task}/${exp_name}/best-states-dev.ckpt