export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-vox-1-lr-hours-75000-lr-batches-7500-w2v2-p-0.5-l-10-cha-p-0.25-l-15-inter-cb-1-block-3-scale-0.5-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-400/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-600000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-voxpopuli-1-as-full-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-as-cb8-0.25-md300-24-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-voxpopuli-1-as-full-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-as-cb8-0.25-md300-24-gpus/iter-300000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-voxpopuli-1-as-full-x5-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-cb8-0.3-md300/iter-500000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-lr-batches-7500-lr-hours-50000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-hubert-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-voxpopuli-1-as-full-x2-all-audio-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-multi-mvq-wavlm-all-wavlm-large-cb16-1.0-dasheng-cb8-0.1-md300/iter-100000-avg-2.pt


bsz=32
lr=2e-4

model_version=316m_uniform_v2
feature_selection=hidden_states
# exp_name=zipformer-${model_version}-${feature_selection}-hubert-mvq-lh-giga-vox-md4800-400k-lr-hours-50k-\
# batch-mix-0.3-p-noise-0.7-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2-fix-bsz
# musan-mix-min-snr-10-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2-fix-bsz


exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-audio-scale-0.1-as-x2-wavlm-all-md6400-100k-lr-hours-75k-\
musan-mix-min-snr-10-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2-fix-bsz
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-md6400-100k-lr-hours-75k-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2-fix-bsz
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-md6400-400k-lr-hours-75k-layer-wise-bsz-${bsz}-lr-${lr}-ngpu-2

# python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 16630 \
#     run_downstream_zipformer.py -m train \
#     -c downstream/enhancement_stft/configs/cfg_voicebank.yaml \
#     -s $feature_selection \
#     -d enhancement_stft \
#     -u zipformer --zipformer_version $model_version -k $ckpt \
#     --zipformer_layer_wise \
#     -o "config.downstream_expert.loaderrc.train_batchsize=${bsz},,config.optimizer.lr=$lr,,config.runner.total_steps=80000" \
#     -n SE/${exp_name}

# exp_name=zipformer-316m_uniform_v2_out_ds_1-hidden_states-hubert-mvq-lh-400k-lr-hours-50k-batch-mix-0.3-p-noise-0.7-md4800-layer-wise-lr-1e-3-bsz-64-4-gpus-eval-100

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SE/${exp_name}/best-states-dev.ckpt