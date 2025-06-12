import logging

import torch
import torch.nn as nn

from .subsampling import Conv2dSubsampling
from .zipformer import Zipformer2
from .scaling import ScheduledFloat

from icefall.utils import AttributeDict, make_pad_mask


class ZipformerEncoder(nn.Module):
    def __init__(self, encoder_embed, encoder, repeat_feature: bool = False):
        super().__init__()
        self.encoder_embed = encoder_embed
        self.encoder = encoder
        self.output_dim = 512
        self.repeat_feature = repeat_feature # if repeat the lower-dimensional features
        
    def forward(self, x: torch.Tensor, x_lens:torch.Tensor, return_middle_out: bool = False):
        x, x_lens = self.encoder_embed(x, x_lens)

        src_key_padding_mask = make_pad_mask(x_lens)
        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)
        
        outputs = self.encoder(
            x,
            x_lens,
            src_key_padding_mask,
            return_middle_out=return_middle_out
        )
        if len(outputs) == 2:
            encoder_out, encoder_out_lens = outputs
            encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
            return encoder_out, encoder_out_lens
        else:
            # we are using the layer-wise features
            assert len(outputs) == 3
            
            encoder_out, encoder_out_lens, hidden_states = outputs
            if self.repeat_feature:
                max_dim = max([h.shape[2] for h in hidden_states])
                hidden_states_padded = []
                for h in hidden_states:
                    h = h.permute(1,0,2)
                    padded = self.repeat_feature_do_dim(h, max_dim)
                    hidden_states_padded.append(padded)
                    
            else:
                max_dim = max([h.shape[2] for h in hidden_states])
                hidden_states_padded = []
                for h in hidden_states:
                    h = h.permute(1,0,2) # (T, N, C) -> (N, T, C)
                    N, T, cur_dim = h.shape
                    padded = torch.zeros(N,T,max_dim).to(h.device)
                    padded[...,:cur_dim] = h
                    hidden_states_padded.append(padded)
            
            encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
            return encoder_out, encoder_out_lens, hidden_states_padded
    
    @staticmethod
    def repeat_feature_do_dim(feature: torch.Tensor, max_dim: int):
        cur_dim = feature.shape[-1]
        repeat_times = (max_dim + cur_dim - 1) // cur_dim  # 向上取整
        x_repeated = feature.repeat(1,1, repeat_times)  # (N, T, C × repeat_times)
        return x_repeated[..., :max_dim]  # 截断多余部分

    
def _to_int_tuple(s: str):
    return tuple(map(int, s.split(",")))


def get_encoder_embed(params: AttributeDict) -> nn.Module:
    # encoder_embed converts the input of shape (N, T, num_features)
    # to the shape (N, (T - 7) // 2, encoder_dims).
    # That is, it does two things simultaneously:
    #   (1) subsampling: T -> (T - 7) // 2
    #   (2) embedding: num_features -> encoder_dims
    # In the normal configuration, we will downsample once more at the end
    # by a factor of 2, and most of the encoder stacks will run at a lower
    # sampling rate.
    encoder_embed = Conv2dSubsampling(
        in_channels=params.feature_dim,
        out_channels=192,
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
    )
    return encoder_embed

def get_encoder_model(params: AttributeDict) -> nn.Module:
    if params.layer_wise:
        from .zipformer_layer_wise import Zipformer2
    else:
        from .zipformer import Zipformer2
    encoder = Zipformer2(
        output_downsampling_factor=2,
        downsampling_factor=_to_int_tuple("1,2,4,8,4,2"),
        num_encoder_layers=_to_int_tuple(params.num_encoder_layers),
        encoder_dim=_to_int_tuple(params.encoder_dim),
        encoder_unmasked_dim=_to_int_tuple(params.encoder_unmasked_dim),
        query_head_dim=_to_int_tuple("32"),
        pos_head_dim=_to_int_tuple("4"),
        value_head_dim=_to_int_tuple("12"),
        pos_dim=params.pos_dim,
        num_heads=_to_int_tuple("4,4,4,8,4,4"),
        feedforward_dim=_to_int_tuple(params.feedforward_dim),
        cnn_module_kernel=_to_int_tuple("31,31,15,15,15,31"),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=False,
    )
    return encoder

def get_model(
    model_version: str,
    layer_wise: bool = False,
    repeat_feature: bool = False,
) -> nn.Module:
    """Return a Zipformer Encoder

    Args:
        model_version (str): Which version of Zipformer
        layer_wise (bool, optional): If use layer-wise features or block-wise features. Defaults to False.
        repeat_feature (bool, optional): If repeat the feature for matching the biggest block dimension in zipformer. 
            Otherwise we perform zero padding to the biggest dimension.
    """
    params = AttributeDict()
    
    params.feature_dim = 128 # num mel
    params.pos_dim = 48
    params.layer_wise = layer_wise
    params.repeat_feature = repeat_feature
    
    if model_version == "95m":
        params.num_encoder_layers = "2,2,3,4,3,2"
        params.feedforward_dim = "512,768,1024,1536,1024,768"
        params.encoder_dim = "192,256,448,768,448,192"
        params.encoder_unmasked_dim = "192,192,256,256,256,192"
    elif model_version == "300m":
        params.num_encoder_layers = "2,2,4,5,4,2"
        params.feedforward_dim = "512,1024,2048,3072,2048,1024"
        params.encoder_dim = "192,384,768,1024,768,384"
        params.encoder_unmasked_dim = "192,256,320,512,320,256"
    else:
        raise ValueError()
    
    logging.info(params)
    
    encoder_embed = get_encoder_embed(params)
    encoder = get_encoder_model(params)
    
    return ZipformerEncoder(
        encoder_embed,
        encoder,
        repeat_feature=repeat_feature,
    )