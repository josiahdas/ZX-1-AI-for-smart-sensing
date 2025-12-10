# UpPoinTr inference-only model loader
# Cleaned for Windows (no custom CUDA extensions required)

from .build import build_model_from_cfg

# Commented out unused models that depend on CUDA extensions
# import models.TopNet
# import models.PoinTr
# import models.GRNet
# import models.PCN
# import models.FoldingNet
# import models.SnowFlakeNet
# import models.AdaPoinTr

# Only keep UpPoinTr active (used in ColoRadar config)
import models.UpPoinTr
