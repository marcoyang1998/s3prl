export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH


# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base-adamw-lr-5e-4-warm-32000-giga-xl-lh-large-mask-prob-0.65-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb16-md-300-shar/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-large-adamw-lr-1.5e-3-warm-32000-giga-xl-lh-large-mask-prob-0.65-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb16-md-200-shar/iter-300000-avg-4.pt

model_version=large
feature_selection=hidden_states
lr=1e-5
exp_name=emotion/wavlm-${model_version}-${feature_selection}-hubert-large-mvq-lh-giga-pretrain-p-0.65-300k-lr-${lr}


# export CUDA_VISIBLE_DEVICES="1"

for test_fold in fold1 fold2 fold3 fold4 fold5; do
    python3 run_downstream_zipformer.py \
        -n ${exp_name}-test-${test_fold} \
        -m train \
        -u wavlm_mvq --wavlm_version $model_version -k $ckpt \
        -s $feature_selection \
        -d emotion -c downstream/emotion/config.yaml \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.test_fold='$test_fold'"
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/${exp_name}-test-$test_fold/dev-best.ckpt
done

