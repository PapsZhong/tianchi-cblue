"""Load a CMedCausal checkpoint in the format saved by causal_linker.fit."""
from pathlib import Path

from safetensors.torch import load_file
from transformers import AutoModel

from cblue_project.causal_linker import LinkModel


def load(checkpoint, device):
    path = Path(checkpoint)
    model = LinkModel(AutoModel.from_pretrained(path, local_files_only=True))
    model.projection.load_state_dict(load_file(str(path / "link_head.safetensors")))
    return model.to(device).eval()
