#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-1/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.4-min-snr--5-p-noise-0.7-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2s-token-mix-p-0.2-min-snr--5-p-n-0.5-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-600-rerun/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.5-min-snr--5-p-n-0.8-min-snr-5-noise-full-wavlm-large-layer-21-cb-16-shar-md-600-bf16-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-lh-giga-vox-lr-0.04-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.5-min-snr--5-p-n-0.8-min-snr-5-noise-full-wavlm-large-layer-21-cb-16-shar-md-600-bf16-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-SN-0-LS-1time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-fixed-t-0.1-loss-only-masked/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-audio-13k-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-ls-960-lr-0.04-lr-hours-10000-w2v2-time-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.2-wavlm-mvq-1.0-recon-mel-1.0-bf16-1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-ls-960-lr-0.04-lr-hours-10000-w2v2-time-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-max-delay-2.0s-token-mix-p-0.2-wavlm-mvq-1.0-recon-linear-1.0-bf16-1/iter-100000-avg-2.pt
ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-w2v2-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-1-p-0.5-recon-mel-1.0-loss-only-mask-0/iter-100000-avg-2.pt

bsz=64
lr=2e-4

model_version=95m_uniform_v2_out_ds_1
feature_selection=hidden_states
norm_fbank=0

# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-100k-\
# lr-hours-30k-norm-fbank-${norm_fbank}-batch-mix-0.4-p-noise-0.7-min-snr-5-layer-wise-bsz-${bsz}-lr-${lr}-2-gpus
# token-mixing-max-mode-p-0.1-snr-weighted-delay-2s-noise-all-p-0.4-lr-0.04-loss-lh-giga-vox-bf16-\
exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-\
recon-mel-1.0-100k-\
bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

# wavlm-mvq-recon-linear-1.0-token-mix-p-0.2-delay-2.0-noise-full-100k-\

python3 -m torch.distributed.launch --nproc_per_node 1 --master_port 15682 \
    run_downstream_zipformer.py -m train \
    -c downstream/enhancement_stft/configs/cfg_voicebank.yaml \
    -s $feature_selection \
    -d enhancement_stft \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.downstream_expert.loaderrc.train_batchsize=${bsz},,config.optimizer.lr=$lr,,config.runner.total_steps=25000" \
    -n SE/${exp_name} \

echo result/downstream/SE/${exp_name}

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SE/${exp_name}/best-states-dev.ckpt