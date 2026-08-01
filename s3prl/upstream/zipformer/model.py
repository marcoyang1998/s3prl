import logging

import torch
import torch.nn as nn

from .subsampling import Conv2dSubsampling
from .zipformer import Zipformer2
from .scaling import ScheduledFloat

def make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    """
    Args:
      lengths:
        A 1-D tensor containing sentence lengths.
      max_len:
        The length of masks.
    Returns:
      Return a 2-D bool tensor, where masked positions
      are filled with `True` and non-masked positions are
      filled with `False`.

    >>> lengths = torch.tensor([1, 3, 2, 5])
    >>> make_pad_mask(lengths)
    tensor([[False,  True,  True,  True,  True],
            [False, False, False,  True,  True],
            [False, False,  True,  True,  True],
            [False, False, False, False, False]])
    """
    assert lengths.ndim == 1, lengths.ndim
    max_len = max(max_len, lengths.max())
    n = lengths.size(0)
    seq_range = torch.arange(0, max_len, device=lengths.device)
    expaned_lengths = seq_range.unsqueeze(0).expand(n, max_len)

    return expaned_lengths >= lengths.unsqueeze(-1)

class ZipformerConfig:
    def __init__(self):
        # 用 _config 存储所有参数
        self._config = {
            "output_downsampling_factor": 2,
            "feature_dim": 128,
            "pos_dim": 48,
            "downsampling_factor": "1,2,4,8,4,2",
            "num_encoder_layers": "2,2,3,4,3,2",
            "feedforward_dim": "512,768,1024,1536,1024,768",
            "encoder_dim": "192,256,448,768,448,192",
            "encoder_unmasked_dim": "192,192,256,256,256,192",
            "cnn_module_kernel": "31,31,15,15,15,31",
            "num_heads": "4,4,4,8,4,4"
        }

    def __getattr__(self, key):
        if key in self._config:
            return self._config[key]
        raise AttributeError(f"'ZipformerConfig' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        if key == "_config":
            super().__setattr__(key, value)
        else:
            self._config[key] = value

    def __delattr__(self, key):
        if key in self._config:
            del self._config[key]
        else:
            raise AttributeError(f"'ZipformerConfig' object has no attribute '{key}'")

    def to_dict(self):
        return dict(self._config)

    def __repr__(self):
        return f"ZipformerConfig({self._config})"
        
    
class ZipformerEncoder(nn.Module):
    def __init__(
        self,
        encoder_embed,
        encoder,
        repeat_feature: bool = False,
        normalize_fbank: bool = False,
    ):
        super().__init__()
        self.encoder_embed = encoder_embed
        self.encoder = encoder
        # self.output_dim = 512
        self.repeat_feature = repeat_feature # if repeat the lower-dimensional features
        self.normalize_fbank = normalize_fbank # if normalize the fbank features before feeding into the model
        
    def forward(
        self,
        x: torch.Tensor,
        x_lens:torch.Tensor,
        return_middle_out: bool = False,
        return_conv_feat: bool = False,
    ):
        # check if we need to normalize the fbank on utterance level
        if self.normalize_fbank:
            x = self._normalize_fbank(x, x_lens)
        
        x, x_lens = self.encoder_embed(x, x_lens)

        src_key_padding_mask = make_pad_mask(x_lens)
        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)
        
        outputs = self.encoder(
            x,
            x_lens,
            src_key_padding_mask,
            return_middle_out=return_middle_out
        )
        if len(outputs) == 2: # only output the last hidden state
            encoder_out, encoder_out_lens = outputs
            encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
            return encoder_out, encoder_out_lens
        else:
            # we are using the layer-wise features
            assert len(outputs) == 3
            
            encoder_out, encoder_out_lens, hidden_states = outputs
            
            # add the features before the encoder to the hidden states
            if return_conv_feat:
                hidden_states = [x] + hidden_states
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
    def _normalize_fbank(x: torch.Tensor, x_lens: torch.Tensor, eps: float=1e-9):
        """
        x: (B, T, D) fbank 特征，已 padding 到同一 T
        x_lens: (B,) 每条样本的有效帧数 (int)
        """
        device = x.device
        B, T, D = x.shape

        # mask: (B, T, 1)
        mask = torch.arange(T, device=device).unsqueeze(0) < x_lens.unsqueeze(1)
        mask = mask.unsqueeze(-1)  # (B, T, 1), bool

        lengths = x_lens.view(B, 1, 1).to(x.dtype)  # (B, 1, 1)

        # 均值
        sum_feats = (x * mask).sum(dim=1, keepdim=True)  # (B, 1, D)
        mean = sum_feats / lengths

        # 方差
        sum_sq = ((x - mean) * mask).pow(2).sum(dim=1, keepdim=True)
        std = torch.sqrt(sum_sq / lengths + eps)

        # 归一化
        x_norm = (x - mean) / (std + eps)
        # set masking positions to value 0
        x_norm = x_norm * mask

        return x_norm
    
    @staticmethod
    def repeat_feature_do_dim(feature: torch.Tensor, max_dim: int):
        cur_dim = feature.shape[-1]
        repeat_times = (max_dim + cur_dim - 1) // cur_dim  # 向上取整
        x_repeated = feature.repeat(1,1, repeat_times)  # (N, T, C × repeat_times)
        return x_repeated[..., :max_dim]  # 截断多余部分

    
def _to_int_tuple(s: str):
    return tuple(map(int, s.split(",")))


def get_encoder_embed(params: ZipformerConfig) -> nn.Module:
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
        out_channels=_to_int_tuple(params.encoder_dim)[0],
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
    )
    return encoder_embed

def get_encoder_model(params: ZipformerConfig) -> nn.Module:
    if params.layer_wise:
        from .zipformer_layer_wise import Zipformer2
    else:
        from .zipformer import Zipformer2
    encoder = Zipformer2(
        output_downsampling_factor=params.output_downsampling_factor,
        downsampling_factor=_to_int_tuple(params.downsampling_factor),
        num_encoder_layers=_to_int_tuple(params.num_encoder_layers),
        encoder_dim=_to_int_tuple(params.encoder_dim),
        encoder_unmasked_dim=_to_int_tuple(params.encoder_unmasked_dim),
        query_head_dim=_to_int_tuple("32"),
        pos_head_dim=_to_int_tuple("4"),
        value_head_dim=_to_int_tuple("12"),
        pos_dim=params.pos_dim,
        num_heads=_to_int_tuple(params.num_heads),
        feedforward_dim=_to_int_tuple(params.feedforward_dim),
        cnn_module_kernel=_to_int_tuple(params.cnn_module_kernel),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=False,
    )
    return encoder

def get_model(
    model_version: str,
    layer_wise: bool = False,
    repeat_feature: bool = False,
    normalize_fbank: bool = False,
) -> nn.Module:
    """Return a Zipformer Encoder

    Args:
        model_version (str): Which version of Zipformer
        layer_wise (bool, optional): If use layer-wise features or block-wise features. Defaults to False.
        repeat_feature (bool, optional): If repeat the feature for matching the biggest block dimension in zipformer. 
            Otherwise we perform zero padding to the biggest dimension.
    """
    params = ZipformerConfig()
    
    # params.feature_dim = 128 # num mel
    # params.pos_dim = 48
    params.layer_wise = layer_wise
    params.repeat_feature = repeat_feature
    params.normalize_fbank = normalize_fbank
    
    if model_version == "95m":
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "2,2,3,4,3,2"
        params.feedforward_dim = "512,768,1024,1536,1024,768"
        params.encoder_dim = "192,256,448,768,448,192"
        params.encoder_unmasked_dim = "192,192,256,256,256,192"
    elif model_version == "95m_uniform":
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "1,1,2,2,2,1"
        params.feedforward_dim = "1536,1536,1536,1536,1536,1536"
        params.encoder_dim = "640,640,640,640,640,640"
        params.encoder_unmasked_dim = "256,256,256,256,256,256"
    elif model_version == "95m_uniform_v2":
        params.output_downsampling_factor = 2
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,3,3,1,1,1"
        params.feedforward_dim = "1536,1536,1536,1536,1536,1536,1536"
        params.encoder_dim = "512,512,512,512,512,512,512"
        params.encoder_unmasked_dim = "256,256,256,256,256,256,256"
        params.num_heads = "8,8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
    elif model_version == "95m_uniform_v2_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,3,3,1,1,1"
        params.feedforward_dim = "1536,1536,1536,1536,1536,1536,1536"
        params.encoder_dim = "512,512,512,512,512,512,512"
        params.encoder_unmasked_dim = "256,256,256,256,256,256,256"
        params.num_heads = "8,8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
    elif model_version == "95m_uniform_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "1,1,2,2,2,1"
        params.feedforward_dim = "1536,1536,1536,1536,1536,1536"
        params.encoder_dim = "640,640,640,640,640,640"
        params.encoder_unmasked_dim = "256,256,256,256,256,256"
    elif model_version == "95m_uniform_less_ds":
        params.downsampling_factor = "1,2,2,4,2,1"
        params.num_encoder_layers = "1,1,2,2,2,1"
        params.feedforward_dim = "1536,1536,1536,1536,1536,1536"
        params.encoder_dim = "640,640,640,640,640,640"
        params.encoder_unmasked_dim = "256,256,256,256,256,256"
    elif model_version == "300m":
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "2,2,4,5,4,2"
        params.feedforward_dim = "512,1024,2048,3072,2048,1024"
        params.encoder_dim = "192,384,768,1024,768,384"
        params.encoder_unmasked_dim = "192,256,320,512,320,256"
    elif model_version == "316m":
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "2,2,4,6,4,2"
        params.feedforward_dim = "512,1024,2048,3072,2048,1024"
        params.encoder_dim = "192,384,768,1024,768,384"
        params.encoder_unmasked_dim = "192,256,320,512,320,256"
    elif model_version == "316m_uniform":
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
    elif model_version == "316m_uniform_out_ds_1":
        params.output_downsampling_factor = 1 
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
    elif model_version == "316m_uniform_v2":
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,2,3,1,1,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512,512"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
        params.num_heads = "8,8,8,8,8,8,8"
    elif model_version == "327m_uniform_v2":
        # note that this version has the same config as 316m_uniform_v2
        # it's just an alias
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,2,3,1,1,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512,512"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
        params.num_heads = "8,8,8,8,8,8,8"
    elif model_version == "316m_uniform_v2_out_ds_1":
        params.output_downsampling_factor = 1 
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,2,3,1,1,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512,512"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
        params.num_heads = "8,8,8,8,8,8,8"
    elif model_version == "327m_uniform_v2_out_ds_1":
        # note that this version has the same config as 327m_uniform_v2_out_ds_1
        # it's just an alias
        params.output_downsampling_factor = 1 
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,2,3,1,1,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512,512"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
        params.num_heads = "8,8,8,8,8,8,8"
    elif model_version == "316m_uniform_less_ds":
        params.downsampling_factor = "1,2,2,4,2,2"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
    elif model_version == "316m_uniform_less_ds_v2":
        params.downsampling_factor = "1,2,4,4,4,1"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
    elif model_version == "316m_uniform_less_ds_v3":
        params.downsampling_factor = "1,2,4,2"
        params.num_encoder_layers = "1,2,6,2"
        params.feedforward_dim = "3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512"
        params.num_heads = "8,8,8,8"
        params.cnn_module_kernel = "31,31,15,31"
    elif model_version == "316m_uniform_less_ds_v4":
        params.downsampling_factor = "1,2,2,4,2,1"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
        params.num_heads = "8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,31,15,31,31"
    elif model_version == "316m_uniform_less_ds_v4_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,2,4,2,1"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
        params.num_heads = "8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,31,15,31,31"
    elif model_version == "316m_uniform_less_ds_v5":
        params.downsampling_factor = "1,2,4,2,1"
        params.num_encoder_layers = "1,2,5,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512"
        params.num_heads = "8,8,8,8,8"
        params.cnn_module_kernel = "31,31,15,31,31"
    elif model_version == "316m_uniform_less_ds_v5_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,2,1"
        params.num_encoder_layers = "1,2,5,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512"
        params.num_heads = "8,8,8,8,8"
        params.cnn_module_kernel = "31,31,15,31,31"
    elif model_version == "316m_uniform_less_ds_v6_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,3,1,2,1,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512,512"
        params.num_heads = "8,8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,31,15,31,31,31"
    elif model_version == "316m_uniform_less_ds_v7_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,3,3,1,1,1,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512,512"
        params.num_heads = "8,8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,31,15,31,31,31"
    elif model_version == "316m_uniform_less_ds_v8_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,2,4,2,2"
        params.num_encoder_layers = "1,2,2,3,2,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
        params.num_heads = "8,8,8,8,8,8"
        params.cnn_module_kernel = "31,31,31,15,31,31"
    elif model_version == "324m_uniform":
        params.downsampling_factor = "1,2,4,8,4,2"
        params.num_encoder_layers = "2,3,4,6,4,2"
        params.feedforward_dim = "2048,2048,2048,2048,2048,2048"
        params.encoder_dim = "768,768,768,768,768,768"
        params.encoder_unmasked_dim = "512,512,512,512,512,512"
    elif model_version == "600m_uniform":
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,3,4,1,1,1"
        params.feedforward_dim = "3840,3840,3840,3840,3840,3840,3840"
        params.encoder_dim = "1280,1280,1280,1280,1280,1280,1280"
        params.encoder_unmasked_dim = "768,768,768,768,768,768,768"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
        params.num_heads = "8,8,8,8,8,8,8"
    elif model_version == "600m_uniform_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,8,4,2,1"
        params.num_encoder_layers = "1,2,3,4,1,1,1"
        params.feedforward_dim = "3840,3840,3840,3840,3840,3840,3840"
        params.encoder_dim = "1280,1280,1280,1280,1280,1280,1280"
        params.encoder_unmasked_dim = "768,768,768,768,768,768,768"
        params.cnn_module_kernel = "31,31,15,15,15,31,31"
        params.num_heads = "8,8,8,8,8,8,8"
    elif model_version == "620m_uniform_out_ds_1":
        params.output_downsampling_factor = 1
        params.downsampling_factor = "1,2,4,2,1"
        params.num_encoder_layers = "2,6,8,4,1"
        params.feedforward_dim = "3072,3072,3072,3072,3072"
        params.encoder_dim = "1024,1024,1024,1024,1024"
        params.encoder_unmasked_dim = "512,512,512,512,512"
        params.cnn_module_kernel = "31,31,15,31,31"
        params.num_heads = "8,8,8,8,8"
    else:
        raise ValueError()
    
    logging.info(params)
    
    encoder_embed = get_encoder_embed(params)
    encoder = get_encoder_model(params)
    
    return ZipformerEncoder(
        encoder_embed,
        encoder,
        repeat_feature=repeat_feature,
        normalize_fbank=normalize_fbank,
    )