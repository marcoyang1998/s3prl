#!/usr/bin/env bash

echo "Num gpus: $GPU_COUNT"

cd /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
echo "Current dir: $PWD"

############## PYTHON env ###############
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH
#########################################


ckpt="/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-95m-uni-v2-out-ds-1-ls-960-emotion-1-lr-0.04-lr-batches-7500-lr-hours-10000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5-wavlm-layer-16-norm-1-libri-mvq-cb-16-shar-md-600/iter-224000-avg-4.pt"

lr=1e-5
bsz=32
# wavlm config: 1e-5, 32

model_version=95m_uniform_v2_out_ds_1
feature=hidden_states
# exp_name=emotion/zipformer-${model_version}-hubert-mvq-cb8-lh-400k-md4800-lr-hours-50k\
# batch-mix-0.3-p-noise-0.7-${feature}-layer-wise-lr-${lr}
exp_name=emotion/zipformer-${model_version}-wavlm-mvq-cb16-ls-960-emo-300-224k-md4800-bsz-${bsz}-lr-${lr}

# exp_name=emotion/zipformer-${model_version}-multi-mvq-with-wavlm-vox-mtg-300k-md6400-${feature}-layer-wise-lr-${lr}



for test_fold in fold1 fold2 fold3 fold4 fold5; do
    python3 -m torch.distributed.launch --nproc_per_node 1 --master_port 10899 \
        run_downstream_zipformer.py \
        -n ${exp_name}-test-${test_fold} \
        -m train \
        -u zipformer --zipformer_version $model_version -k $ckpt \
        --zipformer_layer_wise \
        -s $feature \
        -d emotion -c downstream/emotion/config.yaml \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.test_fold='$test_fold',,config.downstream_expert.datarc.train_batch_size=$bsz"
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/${exp_name}-test-$test_fold/dev-best.ckpt
done

