export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH


# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-epochs-1.0-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-10-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-lr-batches-7500-lr-hours-50000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-hubert-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-400000-avg-4.pt

bsz=64
lr=5e-5
# wavlm paper 5e-5, 512

model_version=316m_uniform_v2_out_ds_1
feature_selection=hidden_states

exp_name=zipformer-${model_version}-${feature_selection}-hubert-mvq-lh-md4800-400k-lr-hours-50k-\
batch-mix-0.3-p-noise-0.7-layer-wise-bsz-${bsz}-8-gpu
# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-lh-giga-with-vox-mtg-md6400-400k-layer-wise-bsz-${bsz}-ngpu-8
# exp_name=zipformer-test-ddp

# python3 -m torch.distributed.launch --nproc_per_node 8 \
#     run_downstream_zipformer.py -m train \
#     -c ./downstream/sv_voxceleb1/config.yaml \
#     -s $feature_selection \
#     -n SV/${exp_name} \
#     -u zipformer --zipformer_version $model_version -k $ckpt \
#     --zipformer_layer_wise \
#     --auto_resume \
#     -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr" \
#     -d sv_voxceleb1


exp_name=zipformer-316m_uniform_v2_out_ds_1-hidden_states-hubert-mvq-lh-md4800-400k-lr-hours-50k-batch-mix-0.3-p-noise-0.7-layer-wise-bsz-64-8-gpu
for ckpt in 180000 160000; do
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/SV/$exp_name/states-$ckpt.ckpt
done