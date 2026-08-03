export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

task=ST

upstream=wavlm_large
max_tokens=40000
feature=hidden_states

# export CUDA_VISIBLE_DEVICES="3"
exp_name=ST/${upstream}-$feature-tokens-${max_tokens}-lr-${lr}-8gpus
# exp_name=SID/exp-debug

# python3 -m torch.distributed.launch --nproc_per_node 8 --master_port 12144 \
#     run_downstream_zipformer.py -m train \
#     -n $exp_name \
#     -s $feature \
#     -o "config.downstream_expert.datarc.max_tokens=$max_tokens" \
#     -u $upstream \
#     -d speech_translation

exp_name=wavlm_large-hidden_states-bsz--lr--4gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/ST/${exp_name}/dev-best.ckpt \
    -o "config.downstream_expert.datarc.max_tokens=10000"