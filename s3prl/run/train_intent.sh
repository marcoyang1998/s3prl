
export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=/cpfs02/user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH


# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-zipformer-less-ds-v4-lh-large-giga-xl-voxpopuli-1-as-full-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-len-10-channel-mask-p-0.25-len-20-musan-1-p-0.5-min-snr-10-multi-mvq-wavlm-large-cb16-1.0-dasheng-as-cb8-0.3-md300-weighted-bucket/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-lr-batches-7500-lr-hours-50000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-hubert-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-400000-avg-4.pt


bsz=64
lr=2e-4
# wavlm: 128, 5e-4

model_version=316m_uniform_v2_out_ds_1
feature_selection=hidden_states
exp_name=zipformer-${model_version}-${feature_selection}-hubert-mvq-lh-md4800-400k-lr-hours-75k-\
batch-mix-0.3-p-noise-0.7-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2
# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-audio-0.3-500k-lr-hours-75k-\
# musan-mix-0.5-md6400-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2

python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 12341 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/fluent_commands/config.yaml \
    -s $feature_selection \
    -d fluent_commands \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr" \
    -n IC/$exp_name

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/IC/$exp_name/dev-best.ckpt