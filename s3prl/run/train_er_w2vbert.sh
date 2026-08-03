export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

bsz=8
lr=1e-5

task=emotion
upstream=hf_w2v_bert
feature_selection=hidden_states

for test_fold in fold1 fold2 fold3 fold4 fold5; do
    exp_name=${upstream}-${feature_selection}-${test_fold}-lr-${lr}-bsz-${bsz}-4gpus
    python3 -m torch.distributed.launch --nproc_per_node 1 --master_port 13848 \
        run_downstream_zipformer.py -m train \
        -d emotion -c downstream/emotion/config.yaml \
        -s $feature_selection \
        -n emotion/${exp_name} \
        -u $upstream \
        -o "config.optimizer.lr=$lr,,config.downstream_expert.datarc.test_fold='$test_fold',,config.downstream_expert.datarc.train_batch_size=$bsz"
    python3 run_downstream_zipformer.py -m evaluate \
        -e result/downstream/$task/${exp_name}/dev-best.ckpt
done

