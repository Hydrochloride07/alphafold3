// Minimal same-stream CUDA Event timing around two dependent launches.
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kElements = 1 << 20;
constexpr int kThreads = 256;
constexpr int kWarmups = 3;
constexpr int kRounds = 3;

void Check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

__global__ void WriteIndices(int* values) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  values[index] = index;
}

__global__ void AddOne(int* values) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  values[index] += 1;
}

void Launch(int* values, cudaStream_t stream) {
  WriteIndices<<<kElements / kThreads, kThreads, 0, stream>>>(values);
  Check(cudaGetLastError(), "WriteIndices launch");
  AddOne<<<kElements / kThreads, kThreads, 0, stream>>>(values);
  Check(cudaGetLastError(), "AddOne launch");
}

}  // namespace

int main() {
  try {
    Check(cudaSetDevice(0), "select device");
    cudaDeviceProp device{};
    Check(cudaGetDeviceProperties(&device, 0), "get device properties");
    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    int* device_values = nullptr;
    constexpr std::size_t kBytes = kElements * sizeof(int);
    Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    Check(cudaEventCreate(&start), "create start event");
    Check(cudaEventCreate(&stop), "create stop event");
    Check(cudaMalloc(&device_values, kBytes), "allocate device output");

    for (int i = 0; i < kWarmups; ++i) Launch(device_values, stream);
    Check(cudaStreamSynchronize(stream), "finish warmup");

    std::array<float, kRounds> samples{};
    std::vector<int> host_values(kElements);
    for (float& milliseconds : samples) {
      Check(cudaEventRecord(start, stream), "record start");
      Launch(device_values, stream);
      Check(cudaEventRecord(stop, stream), "record stop");
      Check(cudaEventSynchronize(stop), "wait for stop");
      Check(cudaEventElapsedTime(&milliseconds, start, stop), "read elapsed time");
      if (!std::isfinite(milliseconds) || milliseconds <= 0) {
        throw std::runtime_error("CUDA Events returned an invalid duration");
      }
      Check(cudaMemcpy(host_values.data(), device_values, kBytes, cudaMemcpyDeviceToHost),
            "read result");
      for (int i = 0; i < kElements; ++i) {
        if (host_values[i] != i + 1) throw std::runtime_error("unexpected kernel output");
      }
    }

    Check(cudaFree(device_values), "free device output");
    Check(cudaEventDestroy(stop), "destroy stop event");
    Check(cudaEventDestroy(start), "destroy start event");
    Check(cudaStreamDestroy(stream), "destroy stream");

    const int capability = device.major * 10 + device.minor;
    std::cout << std::setprecision(9)
              << "{\"passed\":true,\"compute_capability\":" << capability
              << ",\"rounds\":[1,2,3],\"elements\":" << kElements
              << ",\"gpu_stream_elapsed_ms\":[" << samples[0] << ',' << samples[1] << ','
              << samples[2] << "]}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
