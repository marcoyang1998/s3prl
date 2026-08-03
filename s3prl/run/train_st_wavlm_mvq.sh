export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH


# ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base-adamw-lr-5e-4-warm-32000-giga-xl-lh-large-mask-prob-0.65-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb16-md-300-shar/iter-400000-avg-4.pt
ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-large-adamw-lr-1.5e-3-warm-32000-giga-xl-lh-large-mask-prob-0.65-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb16-md-200-shar/iter-300000-avg-4.pt

model_version=large
feature_selection=hidden_states
exp_name=wavlm-${model_version}-${feature_selection}-hubert-mvq-lh-giga-300k

# python3 run_downstream_zipformer.py -m train \
#     -s $feature_selection \
#     -n ST/${exp_name} \
#     -u wavlm_mvq --wavlm_version $model_version -k $ckpt \
#     -o "config.runner.gradient_accumulate_steps=4,,config.downstream_expert.datarc.max_tokens=40000" \
#     -d speech_translation

export CUDA_VISIBLE_DEVICES=1
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/ST/${exp_name}/dev-best.ckpt