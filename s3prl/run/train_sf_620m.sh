export PYTHONPATH=/mnt/workspace/xiaoyu/workspace/icefall_prompt_multi_task:$PYTHONPATH
export PYTHONPATH=./../:$PYTHONPATH

ckpt=/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/zipformer_audio_encoder/exp-620M-uniform-less-ds-v4-zipformer-out-ds-1-lh-large-giga-xl-emo-0-vox-1-lr-hours-75000-lr-batches-7500-w2v2-mask-p-0.5-mask-l-10-cha-mask-p-0.25-l-15-batch-mix-p-0.2-min-snr--5-p-noise-0.1-wavlm-large-layer-21-libri-mvq-cb-16-shar-md-260-24-gpus/iter-100000-avg-2.pt

bsz=64
lr=5e-5
# lr=1e-4
# wavlm: 128, 1e-4

task=SF

model_version=620m_uniform_out_ds_1
feature_selection=hidden_states

exp_name=zipformer-${model_version}-${feature_selection}-wavlm-mvq-lh-giga-vox-100k-lr-hours-75k-batch-mix-0.2-p-noise-0.1-md6400-layer-wise-lr-${lr}-bsz-${bsz}-4-gpus

# python3 -m torch.distributed.launch --nproc_per_node 4 --master_port 16666 \
#     run_downstream_zipformer.py -m train \
#     -c ./downstream/ctc/snips.yaml \
#     -s $feature_selection \
#     -n ${task}/${exp_name} \
#     -u zipformer --zipformer_version $model_version -k $ckpt \
#     --zipformer_layer_wise \
#     -o "config.optimizer.lr=$lr,,config.downstream_expert.corpus.batch_size=$bsz,,config.runner.total_steps=40000" \
#     -d ctc


# exp_name=zipformer-316m_uniform_less_ds_v4_out_ds_1-hidden_states-wavlm-mvq-lh-giga-vox-100k-lr-hours-75k-batch-mix-0.2-p-noise-0.1-md6400-layer-wise-lr-5e-5-bsz-64-4-gpus
python3 run_downstream_zipformer.py -m evaluate \
    -e result/downstream/${task}/${exp_name}/dev-best.ckpt