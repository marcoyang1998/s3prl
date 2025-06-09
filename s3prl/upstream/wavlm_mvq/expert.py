import logging
import math
import time
from functools import cached_property

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from lhotse import Fbank, FbankConfig
import kaldifeat

from ..interfaces import UpstreamBase
from .wavlm_encoder import get_model

logger = logging.getLogger(__name__)

class WavlmMvqUpstreamExpert(UpstreamBase):
    def __init__(
        self,
        ckpt: str,
        model_version: str = "base",
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.model = get_model(model_version=model_version)
        state_dict = self.modify_state_dict(ckpt)
        info = self.model.load_state_dict(state_dict, strict=False)
        logging.info(f"Finish loading. {info}")
        
    def modify_state_dict(self, ckpt: str):
        # modify a pre-trained state dict to match keys
        state_dict = torch.load(ckpt, map_location="cpu")["model"]
        new_state_dict = {}
        for k in state_dict:
            new_k = k.replace("encoder.model", "model")
            new_state_dict[new_k] = state_dict[k]
        return new_state_dict
    
    
    def get_downsample_rates(self, key: str) -> int:
        return 320
    
    def forward(self, wavs):
        # wavs: a list of 2D tensors
        device = next(self.parameters()).device
        
        wav_len = torch.tensor([w.shape[0] for w in wavs]).to(device)
        wavs = pad_sequence(wavs, batch_first=True)
        
        last_hidden_state, hidden_states, embedding_lens = self.model(wavs, wav_len)
        
        return {
                "last_hidden_state": last_hidden_state,
                "hidden_states": hidden_states,
            }