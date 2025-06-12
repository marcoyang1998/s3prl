import logging

import torch
from torch.nn.utils.rnn import pad_sequence

from s3prl.upstream.interfaces import UpstreamBase
from s3prl.upstream.wavlm_mvq.wavlm_encoder import get_model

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
        # wavs: a list of 1-D tensors
        device = next(self.parameters()).device
        
        wav_len = torch.tensor([w.shape[0] for w in wavs]).to(device)
        wavs = pad_sequence(wavs, batch_first=True)
        
        last_hidden_state, hidden_states, embedding_lens = self.model(wavs, wav_len)
        
        return {
                "last_hidden_state": last_hidden_state,
                "hidden_states": hidden_states,
            }

def _test_wavlm():
    ckpt = "/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavlm_pretrain/exp-wavlm-base-adamw-lr-5e-4-warm-32000-ls-full-mask-prob-0.65-musan-1-rir-0-hubert-large-layer-21-libri-mvq-cb16-shar/iter-300000-avg-4.pt"
    device = torch.device("cuda")
    model = WavlmMvqUpstreamExpert(ckpt=ckpt, model_version="base")
    model.eval()
    
    model.to(device)
    wavs_file = "/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wavs.pt"
    wav_lens_file = "/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/wav_lens.pt"
    wavs = torch.load(wavs_file).to(device)
    wav_lens = torch.load(wav_lens_file).to(device)
    import pdb; pdb.set_trace()
    wavs = [wavs[i, : wav_lens[i]] for i in range(len(wav_lens))]
    
    outputs = model(wavs)
    last_hidden_state = outputs["last_hidden_state"]
    
    encoder_out_gt = "/cpfs04/user/housiyuan/xiaoyu/workspace/icefall_general_audio_encoder/egs/general_audio_encoder/mtl/encoder_out_gt.pt"
    encoder_out_gt = torch.load(encoder_out_gt).to(device)
    import pdb; pdb.set_trace()
    assert torch.all(last_hidden_state == encoder_out_gt)
    print(last_hidden_state)


if __name__=="__main__":
    _test_wavlm()