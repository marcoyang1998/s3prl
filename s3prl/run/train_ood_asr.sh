export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-100000-avg-2.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-epochs-1.0-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-10-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-lr-batches-7500-lr-hours-50000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-hubert-large-layer-21-libri-mvq-cb-16-shar-md-600/iter-400000-avg-4.pt

lr=1e-4
bsz=8
# wavlm: 1e-4, 16

task=OOD-ASR
model_version=316m_uniform_v2_out_ds_1
feature=hidden_states

exp_name=zipformer-316m_uniform_v2_out_ds_1-zh-hidden_states-hubert-mvq-lh-giga-vox-400k-md6400-lr-hours-50k-batch-mix-0.3-p-noise-0.7-layer-wise-bsz-8-lr-1e-4-2gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/$task/$exp_name/dev-best.ckpt

exit

for lang in zh; do
    exp_name=zipformer-${model_version}-${lang}-${feature}-hubert-mvq-lh-giga-vox-400k-md6400-lr-hours-50k-batch-mix-0.3-p-noise-0.7-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
    # exp_name=zipformer-${model_version}-${lang}-${feature}-hubert-mvq-lh-giga-emo-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
    # exp_name=zipformer-${model_version}-${lang}-${feature}-multi-mvq-with-wavlm-vox-mtg-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
    python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 10889 \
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

lang=SBCSAE
exp_name=zipformer-${model_version}-${lang}-${feature}-hubert-mvq-lh-giga-vox-400k-md6400-lr-hours-50k-\
batch-mix-0.3-p-noise-0.7-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
# exp_name=zipformer-${model_version}-SBCSAE-${feature}-hubert-mvq-lh-giga-emo-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus
# exp_name=zipformer-${model_version}-SBCSAE-${feature}-multi-mvq-with-wavlm-vox-mtg-400k-md6400-layer-wise-bsz-${bsz}-lr-${lr}-2gpus

python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 14139 \
    run_downstream_zipformer.py -m train \
    -c downstream/ctc/sbcsae.yaml \
    -d ctc \
    -s $feature \
    -u zipformer --zipformer_version $model_version --zipformer_layer_wise -k $ckpt \
    -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz" \
    -n $task/$exp_name


