# Copyright (c) Facebook, Inc. All Rights Reserved

# -*- coding: utf-8 -*- #
"""*********************************************************************************************"""
#   FileName     [ upstream/hubert/expert.py ]
#   Synopsis     [ the HuBERT wrapper ]
#   Author       [ Kushal Lakhotia ]
"""*********************************************************************************************"""

import logging
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from lhotse import Fbank, FbankConfig

from ..interfaces import UpstreamBase
from .model import get_model

logger = logging.getLogger(__name__)

class ZipformerUpstreamExpert(UpstreamBase):
    def __init__(
        self,
        ckpt,
        model_version: str = "95m",
        feature_selection: str = "last_hidden_state",
        **kwargs
    ):
        super().__init__(**kwargs)
        assert feature_selection in ["last_hidden_state", "hidden_states"]
        model = get_model(
            model_version=model_version
        )
        self.model = model
        self.extractor = Fbank(FbankConfig(num_mel_bins=128))
        
        if ckpt:
            weights = torch.load(ckpt)["model"]
            weights = self.modify_state_dict(weights)
            self.model.load_state_dict(weights, strict=True)
        self.feature_selection = feature_selection
        
    def modify_state_dict(self, state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            if "encoder." in k or "encoder_embed." in k:
                new_state_dict[k] = v
        return new_state_dict
        
    def get_downsample_rates(self, key: str) -> int:
        if self.feature_selection == "hidden_states":
            return 320
        elif self.feature_selection == "last_hidden_state":
            return 640
        else:
            raise ValueError(f"Unseen type of feature selection: {self.feature_selection}")
    
    def compute_fbank(self, wavs, device):
        # wavs: a list of 1D tensors
        features = []
        for wav in wavs:
            feat = self.extractor.extract(wav, sampling_rate=16000)
            features.append(feat)
        feat_len = torch.tensor([f.shape[0] for f in features]).to(device)
        features = pad_sequence(features, batch_first=True, padding_value=math.log(1e-10)).to(device)
        return features, feat_len
    
    def forward(self, wavs):
        # x is fbank
        device = next(self.parameters()).device
        
        x, x_lens = self.compute_fbank(wavs, device)
        outputs = self.model(
            x,
            x_lens,
            return_middle_out=True if self.feature_selection == "hidden_states" else False,
        )
        if len(outputs) == 2:
            encoder_out, encoder_out_lens = outputs
            return {
                "last_hidden_state": encoder_out,
                "hidden_states": [encoder_out],
            }
        else:
            # Here, we pad each zipformer encoder block's output to the 
            # maximum channel dimension (i.e the encoder_dim).
            encoder_out, encoder_out_lens, hidden_states = outputs
        
            return {
                "last_hidden_state": encoder_out,
                "hidden_states": hidden_states,
            }
        