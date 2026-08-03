export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

# ckpt=/cpfs02/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-300M-zipformer-non-streaming-lh-large-out-ds-2-mask-ratio-1.0-musan-1-rir-0-hubert-large-layer-21-normalized-mvq-cb16-shar/iter-400000-avg-4.pt
# ckpt=/cpfs02/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-zipformer-non-streaming-lh-large-out-ds-2-mask-ratio-1.0-musan-1-rir-0-hubert-large-layer-21-normalized-mvq-cb16-shar/iter-300000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-96M-zipformer-non-streaming-ls-960-mask-fbank-w2v2-mask-prob-0.5-mask-len-10--channel-mask-prob-0.25-len-15-loss-only-mask-0-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb-16-shar/iter-224000-avg-4.pt
# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-epochs-1.0-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-musan-1-p-0.5-min-snr-10-max-snr-20-rir-0-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-316M-uniform-v2-out-ds-1-zipformer-lh-large-giga-xl-emo-0-voxpopuli-1-lr-batches-7500-lr-hours-75000-w2v2-mask-p-0.5-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.3-min-snr--5-p-noise-0.7-min-snr-5-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-400-16-gpus/iter-400000-avg-4.pt


task=quesst14_dtw
model_version=316m_uniform_v2_out_ds_1
feature=hidden_states
dist_fn=cosine_exp
# dist_fn=cosine


for layer in -1 -2; do
    for subset in dev test; do
        exp_name=zipformer-${model_version}-layer-${layer}-wavlm-mvq-lh-giga-vox-400k-md6400-lr-hours-75k-dist-${dist_fn}_${subset}
        python3 run_downstream_zipformer.py -m evaluate \
            -d quesst14_dtw -t $subset \
            -l $layer \
            -s $feature \
            -u zipformer --zipformer_version $model_version --zipformer_layer_wise \
            -o config.downstream_expert.dtwrc.dist_method=$dist_fn \
            -k $ckpt \
            -n $task/$exp_name
    done
done

CORPORA_DIR=/cpfs02/shared/speechllm/superb_data/
export S3PRL_DIR=/cpfs04/user/housiyuan/xiaoyu/workspace/s3prl_superb/s3prl
cd $CORPORA_DIR/quesst14Database/scoring

for layer in -1 -2; do
    
    exp_name=zipformer-${model_version}-layer-${layer}-wavlm-mvq-lh-giga-vox-400k-md6400-lr-hours-75k-dist-${dist_fn}_dev
    ./score-TWV-Cnxe.sh $S3PRL_DIR/result/downstream/$task/$exp_name \
        groundtruth_quesst14_dev -10

    exp_name=zipformer-${model_version}-layer-${layer}-wavlm-mvq-lh-giga-vox-400k-md6400-lr-hours-75k-dist-${dist_fn}_test
    ./score-TWV-Cnxe.sh $S3PRL_DIR/result/downstream/$task/$exp_name \
        groundtruth_quesst14_eval -10
done
