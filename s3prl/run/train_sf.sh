export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH


# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-10-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-300000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-10-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v6-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-100000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-500000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-vox-1-lr-batches-7500-lr-hours-30000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.5-min-snr-5wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-norm-fbank-0/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-lr-batches-7500-lr-hours-50000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-hubert-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-400000-avg-4.pt

bsz=32
lr=1e-4
total_steps=200000
# lr=1e-4
# wavlm: 128, 1e-4

task=SF

model_version=316m_uniform_v2_out_ds_1
feature_selection=hidden_states
exp_name=zipformer-${model_version}-${feature_selection}-hubert-mvq-lh-400k-lr-hours-50k-\
batch-mix-0.3-p-noise-0.7-md4800-layer-wise-lr-${lr}-bsz-${bsz}-4-gpus

# exp_name=zipformer-${model_version}-${feature_selection}-multi-mvq-audio-0.3-500k-lr-hours-75k-\
# musan-mix-md6400-layer-wise-lr-${lr}-bsz-${bsz}-4-gpus

# exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-500k-lr-hours-75k-\
# batch-mix-0.3-p-noise-0.7-md6400-layer-wise-lr-${lr}-bsz-${bsz}-4-gpus

python3 -m torch.distributed.launch --nproc_per_node 4 --master_port 16960 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/ctc/snips.yaml \
    -s $feature_selection \
    -n ${task}/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz,,config.runner.total_steps=$total_steps" \
    -d ctc

# exp_name=zipformer-95m_uniform_v2_out_ds_1-hidden_states-wavlm-mvq-lh-giga-vox-400k-lr-hours-30k-batch-mix-0.2-p-noise-0.5-md4800-layer-wise-lr-1e-4-bsz-32-4-gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/${task}/${exp_name}/dev-best.ckpt
    # -e result/downstream/${task}/${exp_name}/states-193500.ckpt
    
    
    
    
    
    
    
    
    
    