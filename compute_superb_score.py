

keys = [
    "SID-Acc", "SV-EER", "SD-DER", "PR-PER", "ASR-WER", "OOD-ASR-WER", "KS-Acc", "QbE-MTWV", "ST-BLEU", "IC-Acc", "SF-F1", "SF-CER", 
    "ER-Acc", "SE-PESQ", "SE-STOI", "SI-SDRi", "VC-MCD", "VC-WER", "VC-ASV"
]

enhancement_keys = {
    "SE": ["SE-STOI", "SE-PESQ"], 
    "SS": ["SI-SDRi"]
}
understanding_keys = {
    "PR": ["PR-PER"],
    "ASR": ["ASR-WER"], 
    "IC": ["IC-Acc"],
    "KS": ["KS-Acc"],
    "SF": ["SF-F1", "SF-CER"],
    "ST": ["ST-BLEU"],
    "OOD-ASR": ["OOD-ASR-WER"],
}
speaker_keys = {
    "SID": ["SID-Acc"], 
    "ASV": ["SV-EER"],
    "SD": ["SD-DER"],
}

# SOTA_UNDERSTANDING = {
#    "PR-PER": 3.09,
#    "ASR-WER": 3.36,
#    "IC-Acc": 99.34,
#    "KS-Acc": 97.89,
#    "SF-F1": 92.25,
#    "SF-CER": 17.61,
#    "ST-BLEU": 25.52,
# }

# Understanding
SOTA_UNDERSTANDING = {
   "PR-PER": 3.06,
   "ASR-WER": 3.44,
   "IC-Acc": 99.31,
   "KS-Acc": 97.86,
   "SF-F1": 92.21,
   "SF-CER": 18.36,
   "ST-BLEU": 26.57,
   "OOD-ASR-WER": 32.27,
}

FBANK_UNDERSTANDING = {
   "PR-PER": 82.00,
   "ASR-WER": 23.18,
   "IC-Acc": 10.44,
   "KS-Acc": 8.63,
   "SF-F1":  69.64,
   "SF-CER": 52.92,
   "ST-BLEU": 2.32,
   "OOD-ASR-WER": 63.58,
}

# Enhancement
SOTA_ENHANCEMENT = {
    "SE-PESQ": 2.70,
    "SE-STOI": 0.945,
    "SI-SDRi": 11.19,
}

FBANK_ENHANCEMENT = {
    "SE-PESQ": 2.55,
    "SE-STOI": 0.936,
    "SI-SDRi": 9.23,
}

# Speaker
SOTA_SPEAKER = {
    "SID-Acc": 95.49,
    "SV-EER": 3.77,
    "SD-DER": 3.24,
}

FBANK_SPEAKER = {
    "SID-Acc": 8.5E-4,
    "SV-EER": 9.56,
    "SD-DER": 10.05,
}

def compute_understanding_score(scores):
    superb_scores = []
    for task in understanding_keys:
        task_scores = []
        for metric in understanding_keys[task]:
            val = scores[metric]
            norm_val = (val - FBANK_UNDERSTANDING[metric]) / (SOTA_UNDERSTANDING[metric] - FBANK_UNDERSTANDING[metric])
            task_scores.append(norm_val)
        avg_task_score = sum(task_scores) / len(task_scores)
        superb_scores.append(avg_task_score)
    assert len(superb_scores) == len(understanding_keys)
    superb_score = 1000 * sum(superb_scores) / len(superb_scores)
    return superb_score, superb_scores

def compute_enhancement_score(scores):
    superb_scores = []
    for task in enhancement_keys:
        task_scores = []
        for metric in enhancement_keys[task]:
            val = scores[metric]
            norm_val = (val - FBANK_ENHANCEMENT[metric]) / (SOTA_ENHANCEMENT[metric] - FBANK_ENHANCEMENT[metric])
            task_scores.append(norm_val)
        avg_task_score = sum(task_scores) / len(task_scores)
        superb_scores.append(avg_task_score)
    assert len(superb_scores) == len(enhancement_keys)
    superb_score = 1000 * sum(superb_scores) / len(superb_scores)
    return superb_score, superb_scores

def compute_speaker_score(scores):
    superb_scores = []
    for task in speaker_keys:
        task_scores = []
        for metric in speaker_keys[task]:
            val = scores[metric]
            norm_val = (val - FBANK_SPEAKER[metric]) / (SOTA_SPEAKER[metric] - FBANK_SPEAKER[metric])
            task_scores.append(norm_val)
        avg_task_score = sum(task_scores) / len(task_scores)
        superb_scores.append(avg_task_score)
    assert len(superb_scores) == len(speaker_keys)
    superb_score = 1000 * sum(superb_scores) / len(superb_scores)
    return superb_score, superb_scores

def print_wavlm_scores():
    wavlm_large_understanding_scores = {
        "PR-PER": 3.06,
        "ASR-WER": 3.44,
        "IC-Acc": 99.31,
        "KS-Acc": 97.86,
        "SF-F1": 92.21,
        "SF-CER": 18.36,
        "ST-BLEU": 26.57,
        "OOD-ASR-WER": 32.27,
    }
    
    wavlm_score, wavlm_scores = compute_understanding_score(wavlm_large_understanding_scores)
    print(f"WavLM understanding scores: {wavlm_scores}")
    print(f"WavLM SUPERB understanding Score: {wavlm_score}")
    
    wavlm_large_enhancement_scores = {
        "SE-PESQ": 2.70,
        "SE-STOI": 0.945,
        "SI-SDRi": 11.19,
    }
    
    wavlm_score, wavlm_scores = compute_enhancement_score(wavlm_large_enhancement_scores)
    print(f"WavLM enhancement scores: {wavlm_scores}")
    print(f"WavLM SUPERB enhancement Score: {wavlm_score}")
    
    wavlm_large_speaker_scores = {
        "SID-Acc": 95.49,
        "SV-EER": 3.77,
        "SD-DER": 3.24,
    }
    wavlm_score, wavlm_scores = compute_speaker_score(wavlm_large_speaker_scores)
    print(f"WavLM speaker scores: {wavlm_scores}")
    print(f"WavLM SUPERB speaker Score: {wavlm_score}")
    

if __name__ == "__main__":
    scores = {
        "PR-PER": 3.15,
        "ASR-WER": 3.78,
        "IC-Acc": 98.76,
        "KS-Acc": 97.76,
        "SF-F1": 90.57,
        "SF-CER": 20.60,
        "ST-BLEU": 21.05,
    }
    
    print_wavlm_scores()
    
    zipformer_scores_uni_o_1 = {
        "PR-PER": 3.4,
        "ASR-WER": 3.18,
        "IC-Acc": 99.39,
        "KS-Acc": 97.89,
        "SF-F1": 92.0,
        "SF-CER": 18.1,
        "ST-BLEU": 26.0,
        "OOD-ASR-WER": 32.0,
        # "ST-BLEU": 26.5,
    }
    
    # zipformer_score, zipformer_scores = compute_understanding_score(zipformer_scores_uni_o_1)
    # print(f"Zipformer (uniform out ds 1) scores: {zipformer_scores}")
    # print(f"Zipformer (uniform out ds 1) SUPERB Score: {zipformer_score}")
    
    
    zipformer_scores = {
        "PR-PER": 2.6,
        "ASR-WER": 3.32,
        "IC-Acc": 99.58,
        "KS-Acc": 97.92,
        "SF-F1": 91.98,
        "SF-CER": 18.1,
        "ST-BLEU": 25.47,
        "OOD-ASR-WER": 31.0,
        # "ST-BLEU": 26.5,
    }
    
    zipformer_enhancement_scores = {
        "SE-PESQ": 2.76,
        "SE-STOI": 0.947,   
        "SI-SDRi": 11.19,
    }
    
    zipformer_speaker_scores = {
        "SID-Acc": 94.91,
        "SV-EER": 3.08,
        "SD-DER": 3.57,
    }
    
    zipformer_score, zipformer_scores = compute_understanding_score(zipformer_scores)
    print(f"Zipformer scores: {zipformer_scores}")
    print(f"Zipformer SUPERB Score: {zipformer_score}")
    
    zipformer_score, zipformer_scores = compute_enhancement_score(zipformer_enhancement_scores)
    print(f"Zipformer enhancement scores: {zipformer_scores}")  
    print(f"Zipformer enhancement SUPERB Score: {zipformer_score}")
    
    zipformer_score, zipformer_scores = compute_speaker_score(zipformer_speaker_scores)
    print(f"Zipformer speaker scores: {zipformer_scores}")
    print(f"Zipformer speaker SUPERB Score: {zipformer_score}")

    
    