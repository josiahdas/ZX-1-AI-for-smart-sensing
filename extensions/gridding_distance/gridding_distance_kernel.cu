#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

__global__ void gridding_distance_kernel(
    const float* __restrict__ pts1,
    const float* __restrict__ pts2,
    float* __restrict__ dist,
    const int N1,
    const int N2,
    const float voxel_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N1) return;
  float min_dist = 1e10f;
  for (int j = 0; j < N2; ++j) {
    float dx = pts1[idx * 3] - pts2[j * 3];
    float dy = pts1[idx * 3 + 1] - pts2[j * 3 + 1];
    float dz = pts1[idx * 3 + 2] - pts2[j * 3 + 2];
    float d = dx * dx + dy * dy + dz * dz;
    if (d < min_dist) min_dist = d;
  }
  dist[idx] = sqrtf(min_dist) / voxel_size;
}

torch::Tensor gridding_distance_forward(
    torch::Tensor points1,
    torch::Tensor points2,
    float voxel_size) {
  const auto N1 = points1.size(0);
  const auto N2 = points2.size(0);
  auto dist = torch::zeros({N1}, points1.options());

  const int threads = 256;
  const int blocks = (N1 + threads - 1) / threads;
  gridding_distance_kernel<<<blocks, threads>>>(
      points1.data_ptr<float>(),
      points2.data_ptr<float>(),
      dist.data_ptr<float>(),
      N1, N2, voxel_size);
  return dist;
}
