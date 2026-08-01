# Copyright (c) Facebook, Inc. All Rights Reserved

# -*- coding: utf-8 -*- #
"""*********************************************************************************************"""
#   FileName     [ upstream/zipformer/expert.py ]
#   Synopsis     [ the HuBERT wrapper ]
#   Author       [ Kushal Lakhotia ]
"""*********************************************************************************************"""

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
from .model import get_model

logger = logging.getLogger(__name__)

class ZipformerUpstreamExpert(UpstreamBase):
    def __init__(
        self,
        ckpt: str = None,
        model_version: str = "95m",
        feature_selection: str = "last_hidden_state",
        layer_wise: bool = False,
        repeat_feature: bool = False,
        use_conv_features: bool = False,
        normalize_fbank: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        assert feature_selection in ["last_hidden_state", "hidden_states"], feature_selection
        if layer_wise:
            assert feature_selection == "hidden_states", "Layerwise weighted sum is only possible when using hidden_states"
        if repeat_feature:
            logging.info(f"Repeat the features to match the final output dimension!")
        model = get_model(
            model_version=model_version, layer_wise=layer_wise, repeat_feature=repeat_feature, normalize_fbank=normalize_fbank
        )
        self.model = model
        self.extractor = Fbank(FbankConfig(num_mel_bins=128))
        
        if ckpt:
            logging.info(f"Loading from {ckpt}")
            weights = torch.load(ckpt)["model"]
            weights = self.modify_state_dict(weights)
            self.model.load_state_dict(weights, strict=True)
        
        self.feature_selection = feature_selection
        self.repeat_feature = repeat_feature
        self.use_conv_features = use_conv_features
        
    @cached_property
    def kaldifeat_fbank(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = next(self.model.parameters()).device
        logging.info(f"Setting the fbank extractor's device to {device}")
        opts = kaldifeat.FbankOptions()
        opts.device = device
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = False
        opts.frame_opts.samp_freq = 16000
        opts.mel_opts.num_bins = 128
        opts.mel_opts.high_freq = -400
        
        fbank = kaldifeat.Fbank(opts)
        return fbank
    
    def modify_state_dict(self, state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            # if "encoder." in k or "encoder_embed." in k:
            if k.startswith("encoder.") or k.startswith("encoder_embed"):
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
    
    def compute_fbank_kaldifeat(self, wavs, device):
        wavs = [w.squeeze() for w in wavs]
        features = self.kaldifeat_fbank(wavs)
        feat_len = torch.tensor([f.size(0) for f in features]).to(device)

        features = pad_sequence(features, batch_first=True, padding_value=math.log(1e-10))
        return features, feat_len
    
    def forward(self, wavs):
        # x is fbank
        device = next(self.parameters()).device
        
        x, x_lens = self.compute_fbank_kaldifeat(wavs, device)
        # with torch.cuda.amp.autocast(enabled=True):
        
        # TODO: enable autocast with dtype
        outputs = self.model(
            x,
            x_lens,
            return_middle_out=True if self.feature_selection == "hidden_states" else False,
            return_conv_feat=self.use_conv_features,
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

if __name__=="__main__":
    device = torch.device("cuda")
    feature_selection = "hidden_states"
    repeat_feature = True
    
    wavs = [torch.zeros(1, 16000 * 10).to(device) for i in range(15)]
    wavs.append(torch.zeros(1, 16000 * 9).to(device))
    
    model = ZipformerUpstreamExpert(
        model_version="95m",
        feature_selection=feature_selection,
        layer_wise=True,
        repeat_feature=repeat_feature,
    )
    model.eval()
    model.to(device)
    
    fbank_times = []
    model_times = []

    out = model(wavs)

        