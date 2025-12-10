import open3d as o3d
import numpy as np
import os

class IO:
    @staticmethod
    def get(file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"[IO] File not found: {file_path}")
        pcd = o3d.io.read_point_cloud(file_path)
        return np.asarray(pcd.points)

    @staticmethod
    def save(points, file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        o3d.io.write_point_cloud(file_path, pcd)
