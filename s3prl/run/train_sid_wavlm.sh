export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

upstream=wavlm_large
bsz=32
accum_grad=2
lr=2e-2
feature=last_hidden_state

# export CUDA_VISIBLE_DEVICES="3"
exp_name=SID/${upstream}-$feature-bsz-$bsz-lr-${lr}-4gpus
# exp_name=SID/exp-debug

python3 -m torch.distributed.launch --nproc_per_node 4 --master_port 12134 \
    run_downstream_zipformer.py -m train \
    -c ./downstream/voxceleb1/config.yaml \
    -n $exp_name \
    -s $feature \
    -o "config.downstream_expert.datarc.train_batch_size=$bsz,,config.runner.gradient_accumulate_steps=$accum_grad,,config.optimizer.lr=$lr" \
    -u $upstream -d voxceleb1