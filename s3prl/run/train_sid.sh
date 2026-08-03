#!/bin/bash

#### PYTHON env #####
source /home/housiyuan/miniconda3/etc/profile.d/conda.sh && conda activate encoder

work_dir=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
cd $work_dir

export PYTHONPATH=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

######################


bash /mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/mount_brainllm_h.sh

ls -lh /mnt/shared-storage-user/housiyuan/xiaoyu/dataset/VoxCeleb1

######################


ckpt=/mnt/shared-storage-user/housiyuan/xiaoyu/workspace/icefall_general_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-600M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-500000-avg-4.pt

bsz=128
lr=2e-2
world_size=4

model_version=600m_uniform_out_ds_1
feature_selection=hidden_states
exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-500k-md6400-\
batch-mix-0.3-p-noise-0.7-layer-wise-lr-${lr}-bsz-${bsz}-${world_size}gpus
# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-audio-0.1-as-x2-wavlm-all-100k-lr-hours-75k-\
# musan-mix-layer-wise-lr-${lr}-bsz-${bsz}-${world_size}-gpus
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-ls-960-\
# batch-mix-0.2-p-noise-0.5-md4800-300k-layer-wise-lr-${lr}-bsz-${bsz}-4gpus

python3 -m torch.distributed.launch --nproc_per_node $world_size --master_port 16061 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/voxceleb1/config.yaml \
    -s $feature_selection \
    -n SID/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr" \
    -d voxceleb1

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SID/${exp_name}/dev-best.ckpt