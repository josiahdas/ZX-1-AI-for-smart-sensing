import open3d as o3d
import numpy as np

# Example sample (you can change the name to any sample from your dataset)
partial_path = "data/ColoRadar/input/aspen_run0_0041.pcd"
gt_path      = "data/ColoRadar/gt/aspen_run0_0041.pcd"

# Load the point clouds
partial = o3d.io.read_point_cloud(partial_path)
gt = o3d.io.read_point_cloud(gt_path)

print("Partial:", np.asarray(partial.points).shape)
print("Ground truth:", np.asarray(gt.points).shape)

# Color for distinction
partial.paint_uniform_color([1, 0.706, 0])   # yellow
gt.paint_uniform_color([0, 0.651, 0.929])    # blue

# Move them apart for side-by-side view
partial.translate((-1.0, 0, 0))
gt.translate((1.0, 0, 0))

# Show in interactive window
o3d.visualization.draw_geometries([partial, gt])
