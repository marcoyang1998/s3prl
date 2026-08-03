export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH


# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-voxpopuli-1-as-full-x5-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-cb8-0.3-md300/iter-500000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-zipformer-out-ds-2-lh-large-giga-xl-voxpopuli-1-as-full-x2-vgg-bbc-fs-m4a-1-mtg-w2v2-mask-p-0.65-l-10-cha-mask-p-0.25-l-20-musan-p-0.5-min-snr-10-min-snr-5-multi-mvq-wavlm-large-cb16-1.0-dasheng-cb8-0.1-md300/iter-300000-avg-4.pt

lr=1e-4
bsz=32
# wavlm: 128, 1e-4

task=ASR
model_version=316m_uniform_v2
feature=hidden_states
# exp_name=zipformer-${model_version}-${feature}-wavlm-mvq-lh-giga-vox-400k-md4800-lr-hours-30k-\
# batch-mix-0.2-p-noise-0.5-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
# musan-mix-layer-wise-bsz-${bsz}-lr-${lr}-2gpus

exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-audio-0.3-as-x2-300k-md6400-\
layer-wise-bsz-${bsz}-lr-${lr}-4gpus

# python3 -m torch.distributed.launch --nproc_per_node 4 --master_port 10991 \
#     run_downstream_zipformer.py -m train \
#     -c ./downstream/asr/config.yaml \
#     -d asr \
#     -s $feature \
#     -u zipformer --zipformer_version $model_version \
#     --zipformer_layer_wise \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.train_batch_size=$bsz,,config.downstream_expert.datarc.batch_size=$bsz" \
#     -k $ckpt \
#     -n $task/$exp_name

exp_name=zipformer-95m_uniform_v2_out_ds_1-hidden_states-wavlm-mvq-lh-giga-vox-400k-md4800-lr-hours-30k-batch-mix-0.2-p-noise-0.5-layer-wise-bsz-32-lr-1e-4-2gpus
python3 run_downstream_zipformer.py -m evaluate -s $feature \
    -t "test-clean" -e result/downstream/$task/$exp_name/dev-clean-best.ckpt