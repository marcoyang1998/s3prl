export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v5-zipformer-lh-large-giga-xl-emo-0-vox-1-lr-hours-30000-lr-batches-7500-w2v2-mask-p-0.65-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-5-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v6-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v7-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-voxpopuli-1-as-full-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-as-cb8-0.25-md300-24-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-voxpopuli-1-as-full-x5-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-cb8-0.3-md300/iter-100000-avg-2.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-400000-avg-4.pt

lr=2e-4
bsz=64
world_size=2
# wavlm config: 2e-4, 128

task=PR
model_version=95m_uniform_v2_out_ds_1
feature=hidden_states
exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-400k-lr-hours-30k-\
batch-mix-0.2-p-noise-0.5-min-snr-5-md4800-layer-wise-bsz-${bsz}-lr-${lr}-4-gpu
# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-audio-0.3-100k-lr-hours-75k-\
# musan-mix-min-snr-10-md6400-layer-wise-bsz-${bsz}-lr-${lr}-4-gpu
# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-emo-400k-lr-hours-75k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-4-gpu
# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-lh-giga-vox-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-4-gpu


# python3 -m torch.distributed.launch --nproc_per_node $world_size --master_port 11801 \
#     run_downstream_zipformer.py -m train \
#     -d ctc -c downstream/ctc/libriphone.yaml \
#     -s $feature \
#     -u zipformer --zipformer_version $model_version --zipformer_layer_wise \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz" \
#     -k $ckpt \
#     -n $task/$exp_name

exp_name=zipformer-95m_uniform_v2_out_ds_1--wavlm-mvq-lh-giga-vox-400k-lr-hours-30k-batch-mix-0.2-p-noise-0.5-min-snr-5-md4800-layer-wise-bsz-64-lr-2e-4-4-gpu
python3 run_downstream_zipformer.py -m evaluate -s $feature \
    -e result/downstream/$task/$exp_name/dev-best.ckpt