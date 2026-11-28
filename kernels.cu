constexpr int kTile = 16;

__device__ int Clamp(int value, int limit) {
  return max(0, min(value, limit - 1));
}

extern "C" __global__ void SmoothHorizontal(
    const float* before, const float* after, float* before_out,
    float* after_out, int width, int height, int radius) {
  extern __shared__ float tile[];
  const int stride = kTile + 2 * radius;
  const int tile_size = kTile * stride;
  const int thread = threadIdx.y * kTile + threadIdx.x;
  for (int i = thread; i < tile_size; i += kTile * kTile) {
    const int x = Clamp(blockIdx.x * kTile + i % stride - radius, width);
    const int y = Clamp(blockIdx.y * kTile + i / stride, height);
    tile[i] = before[y * width + x];
    tile[tile_size + i] = after[y * width + x];
  }
  __syncthreads();

  const int x = blockIdx.x * kTile + threadIdx.x;
  const int y = blockIdx.y * kTile + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  float before_sum = 0.0f;
  float after_sum = 0.0f;
  for (int offset = 0; offset <= 2 * radius; ++offset) {
    const int i = threadIdx.y * stride + threadIdx.x + offset;
    before_sum += tile[i];
    after_sum += tile[tile_size + i];
  }
  before_out[y * width + x] = before_sum / (2 * radius + 1);
  after_out[y * width + x] = after_sum / (2 * radius + 1);
}

extern "C" __global__ void SmoothVertical(
    const float* before, const float* after, float* before_out,
    float* after_out, int width, int height, int radius) {
  extern __shared__ float tile[];
  const int tile_size = (kTile + 2 * radius) * kTile;
  const int thread = threadIdx.y * kTile + threadIdx.x;
  for (int i = thread; i < tile_size; i += kTile * kTile) {
    const int x = Clamp(blockIdx.x * kTile + i % kTile, width);
    const int y = Clamp(blockIdx.y * kTile + i / kTile - radius, height);
    tile[i] = before[y * width + x];
    tile[tile_size + i] = after[y * width + x];
  }
  __syncthreads();

  const int x = blockIdx.x * kTile + threadIdx.x;
  const int y = blockIdx.y * kTile + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  float before_sum = 0.0f;
  float after_sum = 0.0f;
  for (int offset = 0; offset <= 2 * radius; ++offset) {
    const int i = (threadIdx.y + offset) * kTile + threadIdx.x;
    before_sum += tile[i];
    after_sum += tile[tile_size + i];
  }
  before_out[y * width + x] = before_sum / (2 * radius + 1);
  after_out[y * width + x] = after_sum / (2 * radius + 1);
}

extern "C" __global__ void DetectHotspots(
    const float* before, const float* after, const float* drift,
    float* change, unsigned char* mask, int width, int height,
    float min_rise, float min_temperature) {
  const int x = blockIdx.x * kTile + threadIdx.x;
  const int y = blockIdx.y * kTile + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const int i = y * width + x;
  const float rise = after[i] - before[i] - drift[0];
  change[i] = rise;
  mask[i] = rise >= min_rise && after[i] >= min_temperature;
}
