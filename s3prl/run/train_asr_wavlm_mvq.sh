export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base-adamw-lr-5e-4-warm-32000-ls-full-mask-prob-0.65-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb16-shar/iter-300000-avg-4.pt

# export CUDA_VISIBLE_DEVICES="0"
model_version=base
feature_selection=hidden_states
exp_name=wavlm-${model_version}-${feature_selection}-hubert-large-mvq-ls-960-pretrain-p-0.65-300k-bsz-256-no-amp

# python3 run_downstream_zipformer.py -m train \
#     -c ./downstream/asr/config.yaml \
#     -s hidden_state \
#     -u wavlm_mvq --wavlm_version $model_version -k $ckpt \
#     -n ASR/$exp_name \
#     -d asr

python3 run_downstream_zipformer.py -m evaluate -s $feature_selection \
    -t "test-clean" -e result/downstream/ASR/$exp_name/dev-clean-best.ckpt