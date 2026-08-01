import logging
from .expert import ZipformerUpstreamExpert

logger = logging.getLogger(__name__)

CKPT_LIST = {
    "spear_large_speech_audio": "/mnt/shared-storage-user/housiyuan/xiaoyu/models/spear_encoders/327M-uni-v2-dual-domain-mvq/iter-496000-avg-4.pt",
    "spear_large_speech": "/mnt/shared-storage-user/housiyuan/xiaoyu/models/spear_encoders/327M-uni-v2-batch-mix-0.3-p-n0.5/iter-500000-avg-4.pt",
    "spear_large_audio": "",
    "spear_xlarge_speech_audio": "/mnt/shared-storage-user/housiyuan/xiaoyu/models/spear_encoders/600M-uni-dual-domain-mvq/iter-448000-avg-2.pt",
    "spear_base_speech_audio": "/mnt/shared-storage-user/housiyuan/xiaoyu/models/spear_encoders/94m-uni-v2-dual-domain-mvq/iter-400000-avg-4.pt",
    "spear_base_speech": "/mnt/shared-storage-user/housiyuan/xiaoyu/models/spear_encoders/94m-uni-v2-speech-mvq/iter-400000-avg-4.pt",
    "spear_base_audio": "",
}

def zipformer_custom(
    model_version: str,
    model_ckpt: str,
    refresh: bool = False, 
):
    # Load from a custom checkpoint, must provide the model_version and the ckpt path
    logger.info(f"Loading zipformer encoder version: {model_version} from {model_ckpt}")
    model = ZipformerUpstreamExpert(
        ckpt=model_ckpt,
        model_version=model_version,
        feature_selection="hidden_states",
        repeat_feature=True,
        normalize_fbank=False,
        layer_wise=True, # return every layer's feature
    )
    return model

def spear_base_speech(refresh: bool = False, model_version: str = None, model_ckpt: str = None):
    # this model has downsampling rate of 1
    model_version = "95m_uniform_v2_out_ds_1"
    model_ckpt = CKPT_LIST["spear_base_speech"]
    return zipformer_custom(
        model_version=model_version,
        model_ckpt=model_ckpt
    )
def spear_base_speech_audio(refresh: bool = False, model_version: str = None, model_ckpt: str = None):
    # this model has downsampling rate of 2
    model_version = "95m_uniform_v2"
    model_ckpt = CKPT_LIST["spear_base_speech_audio"]
    return zipformer_custom(
        model_version=model_version,
        model_ckpt=model_ckpt
    )

def spear_large_speech(refresh: bool = False, model_version: str = None, model_ckpt: str = None):
    # this model has downsampling rate of 1
    model_version = "327m_uniform_v2_out_ds_1"
    model_ckpt = CKPT_LIST["spear_large_speech"]
    return zipformer_custom(
        model_version=model_version,
        model_ckpt=model_ckpt
    )
    
def spear_large_speech_audio(refresh: bool = False, model_version: str = None, model_ckpt: str = None):
    # this model has downsampling rate of 2
    model_version = "327m_uniform_v2"
    model_ckpt = CKPT_LIST["spear_large_speech_audio"]
    return zipformer_custom(
        model_version=model_version,
        model_ckpt=model_ckpt
    )

def spear_xlarge_speech_audio(refresh: bool = False, model_version: str = None, model_ckpt: str = None):
    # this model has downsampling rate of 2
    model_version = "600m_uniform"
    model_ckpt = CKPT_LIST["spear_xlarge_speech_audio"]
    return zipformer_custom(
        model_version=model_version,
        model_ckpt=model_ckpt
    )
