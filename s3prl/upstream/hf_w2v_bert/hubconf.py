from .expert import UpstreamExpert as _UpstreamExpert


def hf_w2v_bert(ckpt, *args, **kwargs):
    return _UpstreamExpert(ckpt, *args, **kwargs)
