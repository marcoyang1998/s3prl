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
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-100000-avg-2.pt

bsz=64
lr=5e-5
# lr=1e-4
world_size=4
# wavlm: 128, 1e-4

task=SF
model_version=95m_uniform_out_ds_1
feature_selection=hidden_states
norm_fbank=0

# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-100k-lr-hours-30k-md6400-norm-fbank-${norm_fbank}-layer-wise-lr-${lr}-bsz-${bsz}-${world_size}-gpus
exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-100k-lr-hours-30k-batch-mix-0.3-p-noise-0.7-min-snr-5-norm-fbank-${norm_fbank}-layer-wise-lr-${lr}-bsz-${bsz}-${world_size}-gpus


# python3 -m torch.distributed.launch --nproc_per_node $world_size --master_port 19868 \
#     run_downstream_zipformer.py -m train \
#     -c ./downstream/ctc/snips.yaml \
#     -s $feature_selection \
#     -n ${task}/${exp_name} \
#     -u zipformer --zipformer_version $model_version -k $ckpt \
#     --zipformer_layer_wise \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz,,config.runner.total_steps=100000" \
#     -d ctc

exp_name=zipformer-316m_uniform_v2_out_ds_1-hidden_states-wavlm-mvq-lh-giga-vox-300k-lr-hours-75k-batch-mix-0.3-p-noise-0.7-inter-cb-0.5-md6400-layer-wise-lr-5e-5-bsz-64-4-gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/${task}/${exp_name}/dev-best.ckpt