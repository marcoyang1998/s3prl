export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

bsz=64
lr=2e-2

upstream=hf_w2v_bert
feature_selection=hidden_states
exp_name=${upstream}-${feature_selection}-lr-${lr}-bsz-${bsz}-4gpus
# exp_name=exp-debug

python3 -m torch.distributed.launch --nproc_per_node 4 --master_port 13848 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/voxceleb1/config.yaml \
    -s $feature_selection \
    -n SID/${exp_name} \
    -u $upstream \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.optimizer.lr=$lr" \
    -d voxceleb1

python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/SID/${exp_name}/dev-best.ckpt