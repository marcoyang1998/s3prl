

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
paralinguistic_keys = {
    "SID": ["SID-Acc"], 
    "ASV": ["SV-EER"],
    "SD": ["SD-DER"],
    "ER": ["ER-Acc"]
}


SOTA_SUPERB = {
    "PR-PER": 3.06,
    "ASR-WER": 3.44,
    "IC-Acc": 99.31,
    "KS-Acc": 97.86,
    "SF-F1": 92.21,
    "SF-CER": 18.36,
    "ST-BLEU": 26.57,
    "OOD-ASR-WER": 32.27,
    "SE-PESQ": 2.70,
    "SE-STOI": 0.945,
    "SI-SDRi": 11.19,
    "SID-Acc": 95.49,
    "SV-EER": 3.77,
    "SD-DER": 3.24,
    "ER-Acc": 70.62,
}

FBANK_SUPERB = {
    "PR-PER": 82.00,
    "ASR-WER": 23.18,
    "IC-Acc": 10.44,
    "KS-Acc": 8.63,
    "SF-F1":  69.64,
    "SF-CER": 52.92,
    "ST-BLEU": 2.32,
    "OOD-ASR-WER": 63.58,
    "SE-PESQ": 2.55,
    "SE-STOI": 0.936,
    "SI-SDRi": 9.23,
    "SID-Acc": 8.5E-4,
    "SV-EER": 9.56,
    "SD-DER": 10.05,
    "ER-Acc": 35.39,
}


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

SOTA_PARA = {
    "SID-Acc": 95.49,
    "SV-EER": 3.77,
    "SD-DER": 3.24,
    "ER-Acc": 70.62,
}

FBANK_PARA = {
    "SID-Acc": 8.5E-4,
    "SV-EER": 9.56,
    "SD-DER": 10.05,
    "ER-Acc": 35.39,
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

def compute_score_one_categopy(scores, sota_scores, fbank_scores, keys):
    # scores: a dictionary of metric scores, from the model to be evaluated
    # keys: a dictionary of task to list of metrics
    superb_scores = []
    for task in keys:
        task_scores = []
        for metric in keys[task]:
            val = scores[metric]
            norm_val = (val - fbank_scores[metric]) / (sota_scores[metric] - fbank_scores[metric])
            task_scores.append(norm_val)
        avg_task_score = sum(task_scores) / len(task_scores)
        superb_scores.append(avg_task_score)
    assert len(superb_scores) == len(keys)
    superb_score = 1000 * sum(superb_scores) / len(superb_scores)
    return superb_score, superb_scores
    

def compute_superb_category_score(scores, category: str = "understanding"):
    if category == "understanding":
        keys = understanding_keys
    elif category == "enhancement":
        keys = enhancement_keys
    elif category == "paralinguistic":
        keys = paralinguistic_keys
    elif category == "all":
        keys = {
            **understanding_keys,
            **enhancement_keys,
            **paralinguistic_keys
        }
    else:
        raise ValueError(f"Unknown category: {category}")
    
    sota = {}
    fbank = {}
    for task in keys:
        for metric in keys[task]:
            sota[metric] = SOTA_SUPERB[metric]
            fbank[metric] = FBANK_SUPERB[metric]
    
    # compute the categorical score
    superb_score, _ = compute_score_one_categopy(scores, sota, fbank, keys)
    # print(f"SUPERB {category} score: {superb_score}") 
    return superb_score, _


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
    
def print_wavlm_base_plus_score():
    model_name = "wavlm_base_plus"
    scores = {
        "PR-PER": 3.5,
        "ASR-WER": 3.92,
        "IC-Acc": 99.0,
        "KS-Acc": 97.37,
        "SF-F1": 90.58,
        "SF-CER": 21.20,
        "ST-BLEU": 24.25,
        "OOD-ASR-WER": 38.32,
        "SE-PESQ": 2.63,
        "SE-STOI": 0.943,   
        "SI-SDRi": 10.85,
        "SID-Acc": 89.42,
        "SV-EER": 4.07,
        "SD-DER": 3.5,
        "ER-Acc": 68.65,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(scores, category=category)
        print(f"{model_name}: {category} scores: {results[0]}")

def print_wavlm_large_score():
    model_name = "wavlm_large"
    scores = {
        "PR-PER": 3.06,
        "ASR-WER": 3.44,
        "IC-Acc": 99.31,
        "KS-Acc": 97.86,
        "SF-F1": 92.21,
        "SF-CER": 18.36,
        "ST-BLEU": 26.57,
        "OOD-ASR-WER": 32.27,
        "SE-PESQ": 2.7,
        "SE-STOI": 0.945,   
        "SI-SDRi": 11.19,
        "SID-Acc": 95.49,
        "SV-EER": 3.77,
        "SD-DER": 3.24,
        "ER-Acc": 70.62,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(scores, category=category)
        print(f"{model_name}: {category} scores: {results[0]}")

def print_hubert_large_score():
    model_name = "hubert_large"
    scores = {
        "PR-PER": 4.25,
        "ASR-WER": 3.75,
        "IC-Acc": 98.76,
        "KS-Acc": 95.29,
        "SF-F1": 89.81,
        "SF-CER": 21.76,
        "ST-BLEU": 20.10,
        "OOD-ASR-WER": 44.89,
        "SE-PESQ": 2.52,
        "SE-STOI": 0.94,   
        "SI-SDRi": 10.45,
        "SID-Acc": 90.33,
        "SV-EER": 5.98,
        "SD-DER": 5.75,
        "ER-Acc": 67.62,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(scores, category=category)
        print(f"{model_name}: {category} scores: {results[0]}")

def print_zipformer_94m_speech_mvq_score():
    model_name = "94m_speech_mvq"
    zipformer_scores = {
        "PR-PER": 3.44,
        "ASR-WER": 3.46,
        "IC-Acc": 99.17,
        "KS-Acc": 97.5,
        "SF-F1": 90.96,
        "SF-CER": 19.22,
        "ST-BLEU": 24.37,
        "OOD-ASR-WER": 34.35,
        "SE-PESQ": 2.64,
        "SE-STOI": 0.943,   
        "SI-SDRi": 10.84, # 10.64
        "SID-Acc": 90.5,
        "SV-EER": 3.75,
        "SD-DER": 3.57,
        "ER-Acc": 69.21,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(zipformer_scores, category=category)
        print(f"Zipformer {model_name}: {category} scores: {results[0]}")

def print_zipformer_94m_multi_mvq_score():
    model_name = "94m_multi_mvq"
    zipformer_scores = {
        "PR-PER": 3.89,
        "ASR-WER": 3.76,
        "IC-Acc": 98.05,
        "KS-Acc": 97.58,
        "SF-F1": 90.54,
        "SF-CER": 20.14,
        "ST-BLEU": 24.07,
        "OOD-ASR-WER": 34.30,
        "SE-PESQ": 2.66,
        "SE-STOI": 0.945,   
        "SI-SDRi": 10.89,
        "SID-Acc": 90.02,
        "SV-EER": 3.85,
        "SD-DER": 4.13,
        "ER-Acc": 69.4,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(zipformer_scores, category=category)
        print(f"Zipformer {model_name}: {category} scores: {results[0]}")


def print_zipformer_327m_speech_mvq_score():
    model_name = "327m_speech_mvq"
    zipformer_scores = {
        "PR-PER": 2.56,
        "ASR-WER": 3.27,
        "IC-Acc": 99.47,
        "KS-Acc": 97.89,
        "SF-F1": 92.79,
        "SF-CER": 17.1,
        "ST-BLEU": 26.21,
        "OOD-ASR-WER": 31.53,
        "SE-PESQ": 2.71,
        "SE-STOI": 0.945,   
        "SI-SDRi": 11.20,
        "SID-Acc": 95.49,
        "SV-EER": 3.14,
        "SD-DER": 3.20,
        "ER-Acc": 72.1,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(zipformer_scores, category=category)
        print(f"Zipformer {model_name}: {category} scores: {results[0]}")

def print_zipformer_327m_multi_mvq_score():
    model_name = "327m_multi_mvq"
    zipformer_scores = {
        "PR-PER": 3.08,
        "ASR-WER": 3.39,
        "IC-Acc": 99.4,
        "KS-Acc": 97.92,
        "SF-F1": 92.07,
        "SF-CER": 18.04,
        "ST-BLEU": 25.64,
        "OOD-ASR-WER": 31.22,
        "SE-PESQ": 2.72,
        "SE-STOI": 0.946,   
        "SI-SDRi": 11.12,
        "SID-Acc": 95.01,
        "SV-EER": 3.3,
        "SD-DER": 3.8,
        "ER-Acc": 71.57,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(zipformer_scores, category=category)
        print(f"Zipformer {model_name}: {category} scores: {results[0]}")
        
def print_zipformer_600m_multi_mvq_score():
    model_name = "600m_multi_mvq"
    zipformer_scores = {
        "PR-PER": 2.94,
        "ASR-WER": 3.19,
        "IC-Acc": 99.61,
        "KS-Acc": 98.12,
        "SF-F1": 92.86,
        "SF-CER": 17.23,
        "ST-BLEU": 26.64,
        "OOD-ASR-WER": 31.10,
        "SE-PESQ": 2.72,
        "SE-STOI": 0.946,   
        "SI-SDRi": 11.24,
        "SID-Acc": 96.34,
        "SV-EER": 2.86,
        "SD-DER": 3.17,
        "ER-Acc": 73.29,
    }
    
    for category in ["understanding", "enhancement", "paralinguistic", "all"]:
        results = compute_superb_category_score(zipformer_scores, category=category)
        print(f"Zipformer {model_name}: {category} scores: {results[0]}")


if __name__ == "__main__":
    print_wavlm_base_plus_score()
    print("\n------------------------------\n")
    print_wavlm_large_score()
    print("\n------------------------------\n")
    print_hubert_large_score()
    print("\n------------------------------\n")
    print_zipformer_94m_speech_mvq_score()
    print("\n------------------------------\n")
    print_zipformer_327m_speech_mvq_score()
    print("\n------------------------------\n")
    print_zipformer_94m_multi_mvq_score()
    print("\n------------------------------\n")
    print_zipformer_327m_multi_mvq_score()
    print("\n------------------------------\n")
    print_zipformer_600m_multi_mvq_score()
     
    # zipformer_score, zipformer_scores = compute_enhancement_score(zipformer_enhancement_scores)
    # print(f"Zipformer enhancement scores: {zipformer_scores}")  
    # print(f"Zipformer enhancement SUPERB Score: {zipformer_score}")
    
    # zipformer_score, zipformer_scores = compute_speaker_score(zipformer_speaker_scores)
    # print(f"Zipformer speaker scores: {zipformer_scores}")
    # print(f"Zipformer speaker SUPERB Score: {zipformer_score}")

    
    