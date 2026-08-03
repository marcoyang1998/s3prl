export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH


ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-620M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-260-24-gpus/iter-100000-avg-2.pt

max_tokens=80000
# max_tokens=160000
# wavlm config: 1e-3 160k

model_version=620m_uniform_out_ds_1
feature_selection=hidden_states

exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-100k-lr-hours-75k-batch-mix-0.2-p-noise-0.1-layer-wise-max-token-${max_tokens}-4gpu


python3 -m torch.distributed.launch --nproc_per_node 4 --master_port 18888 \
    run_downstream_zipformer.py -m train \
    -s $feature_selection \
    -n ST/${exp_name} \
    -u zipformer --zipformer_version $model_version -k $ckpt \
    --zipformer_layer_wise \
    -o "config.downstream_expert.datarc.max_tokens=$max_tokens,,config.runner.total_steps=17000" \
    -d speech_translation


python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/ST/${exp_name}/dev-best.ckpt \
    -o "config.downstream_expert.datarc.max_tokens=10000"

exit