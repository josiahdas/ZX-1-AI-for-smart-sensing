#include <torch/extension.h>
#include <vector>

torch::Tensor gridding_distance_forward(
    torch::Tensor points1,
    torch::Tensor points2,
    float voxel_size);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &gridding_distance_forward, "Gridding Distance forward (CUDA)");
}
