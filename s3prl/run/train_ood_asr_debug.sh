export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-1/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-inter-cb-1-block-3-scale-1.0musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-1/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-inter-cb-1-block-3-scale-0.5musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-1/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.4-min-snr--5-p-noise-0.7-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-1-lh-large-giga-xl-vox-1-lr-hours-75000-lr-batches-7500-w2v2-p-0.5-l-10-cha-p-0.25-l-15-inter-cb-1-block-3-scale-0.5-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-cb-16-shar-md-400/iter-100000-avg-2.pt

lr=1e-4
bsz=8
# wavlm: 1e-4, 16

task=OOD-ASR
model_version=316m_uniform_v2_out_ds_1
feature=hidden_states
norm_fbank=0
world_size=2

lang=SBCSAE
exp_name=zipformer-${model_version}-${lang}-${feature}-wavlm-mvq-lh-giga-vox-100k-lr-hours-75k-\
batch-mix-0.3-p-noise-0.7-min-snr-5-inter-cb-0.5-md6400-layer-wise-bsz-${bsz}-lr-${lr}-${world_size}-gpus
# batch-mix-0.4-p-noise-0.7-min-snr-5-norm-fbank-${norm_fbank}-md3200-layer-wise-bsz-${bsz}-lr-${lr}-${world_size}-gpus

# python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 16188 \
#     run_downstream_zipformer.py -m train \
#     -c downstream/ctc/sbcsae.yaml \
#     -d ctc \
#     -s $feature \
#     -u zipformer --zipformer_version $model_version -k $ckpt \
#     --zipformer_layer_wise \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz,,config.runner.total_steps=126000" \
#     -n $task/$exp_name

# exp_name=zipformer-316m_uniform_out_ds_1-SBCSAE-hidden_states-wavlm-mvq-lh-giga-vox-100k-lr-hours-75k-md6400-layer-wise-bsz-8-lr-1e-4-2-gpus
# python3 run_downstream_zipformer.py -m evaluate \
#     -e result/downstream/$task/$exp_name/dev-best.ckpt

exit

for lang in ar; do
    exp_name=zipformer-${model_version}-${lang}-${feature}-wavlm-mvq-lh-giga-vox-400k-lr-hours-30k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
    # exp_name=zipformer-${model_version}-${lang}-${feature}-hubert-mvq-lh-giga-emo-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
    # exp_name=zipformer-${model_version}-${lang}-${feature}-multi-mvq-with-wavlm-vox-mtg-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
    python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 10888 \
        run_downstream_zipformer.py -m train \
        -c downstream/ctc/cv_config/cv_${lang}.yaml \
        -d ctc \
        -s $feature \
        -u zipformer --zipformer_version $model_version --zipformer_layer_wise -k $ckpt \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz" \
        -n $task/$exp_name
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/$task/$exp_name/dev-best.ckpt
done

exit



