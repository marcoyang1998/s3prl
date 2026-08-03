export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-epochs-1.0-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-10-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-vox-1-lr-hours-75000-lr-batches-7500-w2v2-p-0.5-l-10-cha-p-0.25-l-15-inter-cb-1-block-3-scale-0.5-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-400/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-vox-1-lr-hours-75000-lr-batches-7500-w2v2-p-0.5-l-10-cha-p-0.25-l-15-inter-cb-1-block-3-scale-0.5-batch-mix-p-0.5-min-snr--5-p-noise-0.8-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-400/iter-100000-avg-2.pt

bsz=16
lr=5e-4
world_size=4
# wavlm config: bsz 64, lr 5e-4

task=SS
model_version=316m_uniform_v2_out_ds_1
feature_selection=hidden_states
exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-100k-lr-hours-75k-\
batch-mix-0.5-p-noise-0.8-min-snr-5-inter-cb-0.5-md6400-layer-wise-lr-${lr}-bsz-${bsz}-$world_size-gpus
# md6400-layer-wise-lr-${lr}-bsz-${bsz}-$world_size-gpus
# exp_name=zipformer-debug


python3 -m torch.distributed.launch --nproc_per_node $world_size --master_port 13120 \
    run_downstream_zipformer.py -m train \
    -s $feature_selection \
    -c downstream/separation_stft/configs/cfg.yaml \
    -g upstream/log_stft/stft_mag.yaml \
    -n ${task}/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.optimizer.lr=$lr,,config.downstream_expert.loaderrc.train_batchsize=$bsz,,config.runner.total_steps=60000" \
    -d separation_stft

# exp_name=zipformer-316m_uniform-hidden_states-hubert-mvq-lh-giga-emo-300k-md6400-layer-wise-lr-1e-3-bsz-64-4-gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/${task}/${exp_name}/best-states-dev.ckpt