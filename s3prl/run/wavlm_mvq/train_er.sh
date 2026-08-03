#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder:$PYTHONPATH
export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-out-ds-1-zipformer-ls-960-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-800-norm-fbank-0/iter-300000-avg-4.pt

lr=1e-5
bsz=32
# wavlm config: 1e-5, 32

wavlm_version=base+
feature_selection=hidden_states

ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base+-lr-0.025-mask-p-0.65-l-10-cha-p-0.0-l-0-wavlm-mvq-md-400-8-gpus-fp32/iter-300000-avg-4.pt
exp_name=wavlm-mvq-${feature_selection}-md3200-300k-bsz-${bsz}-lr-${lr}-${GPU_COUNT}-gpus

for test_fold in fold1 fold2 fold3 fold4 fold5; do
    python3 -m torch.distributed.launch --nproc_per_node 1 --master_port 10898 \
        run_downstream_zipformer.py \
        -n emotion/${exp_name}-test-${test_fold} \
        -m train \
        -u wavlm_mvq_base_plus -k $ckpt \
        -s $feature_selection \
        -d emotion -c downstream/emotion/config.yaml \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.test_fold='$test_fold',,config.downstream_expert.datarc.train_batch_size=$bsz"
    
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/emotion/${exp_name}-test-$test_fold/dev-best.ckpt
done

