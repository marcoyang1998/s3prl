#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-snr-weighted-1-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-token-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-1-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-224000-avg-4.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.4-min-snr--5-p-n-0.25-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.025-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-0/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.03-warmup-5000-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-dual-target-weighted-max-delay-2.0-mix-p-0.3-min-snr--5-p-n-0.3-min-snr-5-wavlm-layer-21-norm-cb-16-md-600-only-mask-0/iter-100000-avg-2.pt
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
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-SN-0-LS-1time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-fixed-t-0.1-loss-only-masked/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-SN-0-LS-0-lh-mediumtime-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-ls-960-lr-0.04-lr-hours-10000-w2v2-time-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.2-wavlm-mvq-1.0-recon-mel-1.0-bf16-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-ls-960-lr-0.04-lr-hours-10000-w2v2-time-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.2-wavlm-mvq-1.0-recon-linear-1.0-bf16-1/iter-100000-avg-2.pt
ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-w2v2-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-1-p-0.5-recon-mel-1.0-loss-only-mask-0/iter-100000-avg-2.pt


bsz=64
lr=2e-2

model_version=95m_uniform_v2_out_ds_1
feature_selection=hidden_states

# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-dasheng-multi-mvq-\
# token-mix-max-mode-snr-weighted-delay-2s-mix-prob-0.2-lr-0.04-loss-all-frames-\
# md4800-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

# exp_name=zipformer-${model_version}-${feature_selection}\
# -token-mix-p-0.1-noise-mix-full-p-0.4-lr-0.04-loss-all-frames-100k\
# -md4800-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

exp_name=zipformer-${model_version}-${feature_selection}-\
recon-mel-1.0-100k-\
bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

# wavlm-mvq-recon-linear-1.0-token-mix-p-0.2-delay-2.0-noise-full-100k-\
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-ls-960-\
# token-mix-max-mode-snr-weighted-delay-2s-mix-prob-0.2-lr-0.04-loss-all-frames-rerun-\
# md4800-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

python3 -m torch.distributed.launch --nproc_per_node $GPU_COUNT --master_port 19601 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/voxceleb1/config.yaml \
    -s $feature_selection \
    -n SID/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr,,config.runner.total_steps=60000" \
    -d voxceleb1

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SID/${exp_name}/dev-best.ckpt