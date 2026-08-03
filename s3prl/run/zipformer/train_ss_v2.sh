#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-224000-avg-4.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.4-min-snr--5-p-n-0.25-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-0/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.035-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-0/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2s-token-mix-p-0.2-min-snr--5-p-n-0.5-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2s-token-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.03-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2s-token-mix-p-0.2-min-snr--5-p-n-0.5-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-600-fix/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2s-token-mix-p-0.2-min-snr--5-p-n-0.5-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-600-fix/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.2-min-snr--5-p-n-0.5-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-0-fp32/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2s-token-mix-p-0.2-min-snr--5-p-n-0.5-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-600-rerun/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-vox-as-full-x2-all-audio-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-multi-mvq-wavlm-large-1.0-dasheng-0.2-only-mask-0-token-mix-prob-0.2-p-n-0.5-md600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-2-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-wavlm-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-spear-xlarge-norm-0-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-2-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-wavlm-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-spear-xlarge-norm-0-libri-as-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.5-min-snr--5-p-n-0.8-min-snr-5-noise-full-wavlm-large-layer-21-cb-16-shar-md-600-bf16-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-600M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-vox-all-audio-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-multi-mvq-wavlm-large-1.0-dasheng-0.2-only-mask-0-token-mix-prob-0.2-p-n-0.5-delay-1.5-md400/iter-500000-avg-4.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-SN-0-LS-1time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-ls-960-lr-0.04-lr-hours-10000-w2v2-time-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.2-wavlm-mvq-1.0-recon-mel-1.0-bf16-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-ls-960-lr-0.04-lr-hours-10000-w2v2-time-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.2-wavlm-mvq-1.0-recon-linear-1.0-bf16-1/iter-100000-avg-2.pt
ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-w2v2-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-1-p-0.5-recon-mel-1.0-loss-only-mask-0/iter-100000-avg-2.pt


bsz=16
lr=1e-3
# wavlm config: bsz 64, lr 5e-4

task=SS_v2
model_version=95m_uniform_v2_out_ds_1
feature_selection=hidden_states
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-large-mvq-md4800-100k\
# -token-mix-max-mode-snr-weighted-delay-2s-mix-prob-0.2-lr-0.04-loss-all-frames-rerun-\
# -bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-dasheng-multi-mvq-md4800-100k\
# -token-mix-max-mode-snr-weighted-delay-2s-mix-prob-0.2-lr-0.04-loss-all-frames\
# -bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

exp_name=zipformer-${model_version}-${feature_selection}-\
recon-mel-1.0-100k-\
bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

# wavlm-mvq-recon-linear-1.0-token-mix-p-0.2-delay-2.0-noise-full-100k-\
# -token-mix-p-0.1-noise-full-mix-p-0.4-lr-0.04-loss-all-frames-100k\
# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-dual-domain-500k\
# -bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

# -dual-target-token-mixing-max-snr-weighted-delay-2s-mix-prob-0.2-lr-0.04-loss-all\

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 13102 \
    run_downstream_zipformer.py -m train \
    -s $feature_selection \
    -c ./downstream/separation_stft2/configs/cfg.yaml \
    -g upstream/log_stft/stft_mag.yaml \
    -n ${task}/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.optimizer.lr=$lr,,config.downstream_expert.loaderrc.train_batchsize=$bsz,,config.runner.total_steps=60000" \
    -d separation_stft2

# exp_name=zipformer-95m_uniform_v2_out_ds_1-hidden_states-wavlm-large-mvq-md4800-100k-dual-target-token-mixing-max-snr-weighted-delay-2s-bsz-16-lr-1e-3-ngpu-1

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/${task}/${exp_name}/best-states-dev.ckpt