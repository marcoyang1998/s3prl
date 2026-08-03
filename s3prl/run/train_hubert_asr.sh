export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=/cpfs02/user/housiyuan/xiaoyu/workspace/s3prl_superb:$PYTHONPATH

ckpt=/cpfs02/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-300M-zipformer-non-streaming-lh-large-out-ds-2-mask-ratio-1.0-musan-1-rir-0-hubert-large-layer-21-normalized-mvq-cb16-shar/iter-400000-avg-4.pt

# export CUDA_VISIBLE_DEVICES="0"

exp_name=asr-zipformer-xlarge-hubert-large-bsz-128-last-hidden


python3 run_downstream_zipformer.py -m train \
    -c ./downstream/asr/config_large_bsz.yaml \
    -d asr \
    -s last_hidden_state \
    -u hubert_large_ll60k \
    -k $ckpt \
    -n $exp_name

python3 run_downstream_zipformer.py -m evaluate -s last_hidden_state \
    -t "test-clean" -e result/downstream/$exp_name/dev-clean-best.ckpt