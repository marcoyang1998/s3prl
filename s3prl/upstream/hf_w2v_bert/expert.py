import logging

import torch
from transformers import Wav2Vec2BertModel, SeamlessM4TFeatureExtractor

SAMPLE_RATE = 16000

logger = logging.getLogger(__name__)

PRETRAINED_DIR="/cpfs02/user/housiyuan/xiaoyu/models/w2v-bert-2.0"

class UpstreamExpert(torch.nn.Module):
    def __init__(self, ckpt, **kwds):
        super().__init__()
        
        processor = SeamlessM4TFeatureExtractor.from_pretrained("/cpfs02/user/housiyuan/xiaoyu/models/w2v-bert-2.0")
        model = Wav2Vec2BertModel.from_pretrained("/cpfs02/user/housiyuan/xiaoyu/models/w2v-bert-2.0")
        self.processor = processor
        self.model = model
        
    def get_downsample_rates(self, key: str = None) -> int:
        return 320
    
    def forward(self, wavs):
        device = wavs[0].device
        wavs = [wav.detach().cpu().numpy() for wav in wavs]
        input_values = self.processor(
            wavs,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
            sampling_rate=SAMPLE_RATE,
        ).to(device)
        output_values = self.model(**input_values, output_hidden_states=True)

        return {
            "hidden_states": output_values.hidden_states
        }
        