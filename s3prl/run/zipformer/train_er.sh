#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-out-ds-1-zipformer-ls-960-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-800-norm-fbank-0/iter-300000-avg-4.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder_kmeans/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-large-layer-21-norm-libri-kmeans-2000-shar-md-600-loss-mask-only-1/iter-300000-avg-4.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-base+-layer-9-norm-1-libri-mvq-cb-16-shar-md-600/iter-300000-avg-4.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-vox-1-yodas-0-cv-1-as-full-x2-all-audio-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-multi-mvq-wavlm-all-wavlm-base+-cb16-1.0-atst-cb8-0.1-md400/iter-200000-avg-3.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-vox-1-cv-1-as-full-x2-all-audio-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-multi-mvq-wavlm-all-wavlm-base+-cb16-1.0-atst-cb8-0.2-only-mask-1-md600/iter-200000-avg-3.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-SN-0-LS-1time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-fixed-t-0.1-loss-only-masked/iter-100000-avg-2.pt
# ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-SN-0-LS-0-lh-mediumtime-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt
ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-zipformer-lr-hours-20000-as-full-audio-13k-time-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-flow-scale-1.0-linear-spec-static-dist-value-0.1/iter-100000-avg-2.pt

lr=1e-5
bsz=32
# wavlm config: 1e-5, 32

model_version=95m_uniform_v2
feature_selection=hidden_states

# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-cb16-ls-960-300k-md3200-lr-hours-10k-\
# batch-mix-0.2-p-noise-0.5-layer-wise-bsz-${bsz}-lr-${lr}-${GPU_COUNT}gpu
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-kmeans-2000-md4800-300k-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-base+-mvq-md4800-300k-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT
# exp_name=zipformer-${model_version}-${feature_selection}-usad-reproduce-multi-mvq-audio-0.2-mask-only-md4800-200k-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

exp_name=zipformer-${model_version}-${feature_selection}-\
flow-audio-13k-fixed-t-0.1-linear-spec-100k-\
-bsz-${bsz}-lr-${lr}-ngpu-$GPU_COUNT

for test_fold in fold1 fold2 fold3 fold4 fold5; do
    python3 -m torch.distributed.launch --nproc_per_node 1 --master_port 10819 \
        run_downstream_zipformer.py \
        -n emotion/${exp_name}-test-${test_fold} \
        -m train \
        -u zipformer --zipformer_version $model_version -k $ckpt \
        --zipformer_layer_wise \
        -s $feature_selection \
        -d emotion -c downstream/emotion/config.yaml \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.test_fold='$test_fold',,config.downstream_expert.datarc.train_batch_size=$bsz"
    
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/emotion/${exp_name}-test-$test_fold/dev-best.ckpt
done

