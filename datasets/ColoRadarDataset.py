import os
import numpy as np
import open3d as o3d
from torch.utils.data import Dataset
from utils.registry import DATASETS  # ✅ Make sure this import exists

@DATASETS.register_module(name="ColoRadar")  # ✅ Correct decorator syntax
class ColoRadarDataset(Dataset):
    def __init__(self, config):
        self.data_root = config.DATA_PATH
        self.input_path = config.INPUT_PATH
        self.gt_path = config.GT_PATH
        self.npoints = config.N_POINTS
        self.transforms = None

        list_path = os.path.join(self.data_root, "test.txt")
        with open(list_path, "r") as f:
            lines = f.readlines()

        self.file_list = []
        for line in lines:
            line = line.strip()
            self.file_list.append({
                "taxonomy_id": "ColoRadar",
                "model_id": line,
                "input_path": self.input_path % line,
                "gt_path": self.gt_path % line,
            })

        print(f"[DATASET] {len(self.file_list)} instances were loaded")

    def pc_norm(self, input, gt):
        centroid = np.mean(gt, axis=0)
        gt = gt - centroid
        m = 2 * np.max(np.sqrt(np.sum(gt**2, axis=1)))
        gt = gt / m
        input = (input - centroid) / m
        input = np.clip(input, -1, 1)
        return input, gt

    def __getitem__(self, idx):
        sample = self.file_list[idx]
        input_points = np.asarray(o3d.io.read_point_cloud(sample["input_path"]).points)
        gt_points = np.asarray(o3d.io.read_point_cloud(sample["gt_path"]).points)

        input_points, gt_points = self.pc_norm(input_points, gt_points)
        return sample["taxonomy_id"], sample["model_id"], (input_points, gt_points)

    def __len__(self):
        return len(self.file_list)
