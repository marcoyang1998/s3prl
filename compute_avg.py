
keys = [
    "SID-Acc", "SV-EER", "SD-DER", "PR-PER", "ASR-WER", "OOD-ASR-WER", "KS-Acc", "QbE-MTWV", "ST-BLEU", "IC-Acc", "SF-F1", "SF-CER", 
    "ER-Acc", "SE-PESQ", "SE-STOI", "SI-SDRi", "VC-MCD", "VC-WER", "VC-ASV"
]

wavlm_score = [
    95.49, 3.77, 3.24, 3.06, 3.44, 32.27, 97.86 ,0.0886, 26.57, 99.31, 92.21, 18.36,70.62, 2.7, 94.5, 11.19, 7.3, 9.0, 99.0
]

hubert_score = [
    90.33, 5.98, 5.75, 3.53, 3.62, 44.08, 95.29, 0.0353, 20.01, 98.76, 89.81, 21.76, 67.62, 2.64, 94.2, 10.45, 7.22, 9.0, 99.25
]

task_map = {
    "SID": ["SID-Acc"],
    "ASV": ["SV-EER"],
    "SD": ["SD-DER"],
    "PR": ["PR-PER"],
    "ASR": ["ASR-WER"],
    "OOD-ASR": ["OOD-ASR-WER"],
    "KS": ["KS-Acc"],
    "QbE": ["QbE-MTWV"],
    "ST": ["ST-BLEU"],
    "IC": ["IC-Acc"],
    "SF": ["SF-F1","SF-CER"],
    "ER": ["ER-Acc"],
    "SE": ["SE-PESQ","SE-STOI"],
    "SS": ["SI-SDRi"],
    "VC": ["VC-MCD","VC-WER","VC-ASV"]
}

wavlm_score_map = {k:v for k, v in zip(keys, wavlm_score)}
hubert_score_map = {k:v for k, v in zip(keys, hubert_score)}

def compute_score2(mapped):
    # 逐任务平均
    task_scores = []
    for name, metrics in task_map.items():
        cur_vals = []
        for m in metrics:
            if "EER" in m or "DER" in m or "PER" in m or "WER" in m or "CER" in m:
                val = 100 - mapped[m]
            elif "MTWV" in m:
                val = mapped[m] * 100
            else:
                val = mapped[m]
            print(f"Metric: {m}, value: {val}")
            cur_vals.append(val)
        task_scores.append((name, sum(cur_vals) / len(cur_vals)))

    overall = sum(score for _, score in task_scores) / len(task_scores)
    return overall

wavlm_new_score = compute_score2(wavlm_score_map)
print(wavlm_new_score)
hubert_new_score = compute_score2(hubert_score_map)
print(hubert_new_score)

# def compute_avg(scores):
#     new_scores = []
#     for k, v in scores.items():
#         if "MTWV" in k:
#             v = v * 100
#         if "EER" in k or "DER" in k or "PER" in k or "WER" in k or "CER" in k:
#             v = 100 - v
#         new_scores.append(v)
#     print(new_scores)
#     avg_score = sum(new_scores) / len(new_scores)
#     return avg_score
    
# print(compute_avg(score_map))