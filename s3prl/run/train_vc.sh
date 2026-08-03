export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-p-0.5-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v3-zipformer-lh-large-giga-xl-emo-4lr-epochs-1.5-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-epochs-1.0-w2v2-mask-prob-0.5-mask-len-10-channel-mask-prob-0.25-len-15-musan-1-min-snr-10-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt

lr=1e-4
bsz=6

model_version=316m_uniform
feature_selection=hidden_states

# for spkr in TEF1 TEF2 TEM1 TEM2; do
#     # exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-400k-md6400-layer-wise-lr-${lr}-bsz-${bsz}-spkr-${spkr}
#     exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-emo-vox-400k-md6400-layer-wise-lr-${lr}-bsz-${bsz}-spkr-${spkr}
#     python3 -m torch.distributed.launch --nproc_per_node 2 --master_port 10891 \
#         run_downstream_zipformer.py -m train \
#         -c ./downstream/a2o-vc-vcc2020/config.yaml \
#         -s $feature_selection \
#         -n VC/${exp_name} \
#         -u zipformer --zipformer_version $model_version -k $ckpt \
#         --zipformer_layer_wise \
#         -o "config.optimizer.lr=$lr,,config.downstream_expert.trgspk=$spkr,,config.downstream_expert.datarc.train_batch_size=$bsz" \
#         -d a2o-vc-vcc2020
# done

#for spkr in TEF1 TEF2 TEM1 TEM2; do
for spkr in TEF1; do
    # exp_name=zipformer-${model_version}-${feature_selection}-hubert-mvq-lh-emo-vox-400k-md6400-layer-wise-lr-${lr}-bsz-${bsz}-spkr-${spkr}
    exp_name=zipformer-316m_uniform-hidden_states-hubert-mvq-lh-emo-vox-400k-md6400-layer-wise-lr-1e-4-bsz-6-spkr-TEF1
    for step in $(seq 500 500 8000); do
        ./downstream/a2o-vc-vcc2020/decode.sh \
            ./downstream/a2o-vc-vcc2020/pwg_task1 \
            ./result/downstream/VC/$exp_name/$step \
            $spkr > result/downstream/VC/$exp_name/log.$step
    done
done
