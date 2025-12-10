import torch
import yaml
from types import SimpleNamespace
from models.UpPoinTr import UpPoinTr


class DictNamespace(SimpleNamespace):
    """Acts like both dict and SimpleNamespace."""
    def __getitem__(self, key):
        return getattr(self, key)
    def __iter__(self):
        return iter(self.__dict__)
    def items(self):
        return self.__dict__.items()
    def keys(self):
        return self.__dict__.keys()
    def values(self):
        return self.__dict__.values()


def dict_to_namespace(d):
    """Recursively convert dicts to DictNamespace for hybrid access"""
    if isinstance(d, dict):
        return DictNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_namespace(x) for x in d]
    else:
        return d


# --- 1️⃣ Load YAML config
with open("cfgs/PCN_models/UpPoinTr.yaml", "r") as f:
    full_cfg = yaml.safe_load(f)
cfg_dict = full_cfg.get("model", full_cfg)

# --- 2️⃣ Convert recursively into DictNamespace
cfg = dict_to_namespace(cfg_dict)

# --- 3️⃣ Initialize model (should now handle both styles)
model = UpPoinTr(cfg)

# --- 4️⃣ Load checkpoint
ckpt_path = "ckpts/UpPoinTr.pth"
ckpt = torch.load(ckpt_path, map_location="cpu")
model.load_state_dict(ckpt["model"], strict=False)

print("✅ Model and checkpoint loaded successfully!")
