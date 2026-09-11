"""Read-only dependency identity check; no profiling or sudo."""
import hashlib
import json
import sys
from pathlib import Path
import torch
import tilelang
import flash_attn_interface
import flash_attn_3._C as extension
try:
    import flash_attn_config
    build_config = flash_attn_config.CONFIG
except ModuleNotFoundError:
    build_config = None

def identity(path):
    return dict(path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

print(json.dumps(dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                     tilelang=tilelang.__version__,
                     interface=identity(flash_attn_interface.__file__),
                     extension=identity(extension.__file__),
                     build_config=build_config), indent=2))
