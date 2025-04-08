/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/service/gpu/transforms/collectives/collective_ops_utils.h"

#include <gtest/gtest.h>
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {
namespace {

TEST(IsMultiHostTopologyTest, SingleHostSingleDevice) {
  HloModuleConfig config;
  config.set_num_partitions(1);
  config.set_replica_count(1);
  se::DeviceDescription device_description;

  device_description.set_gpu_compute_capability(
      se::CudaComputeCapability::Ampere());
  EXPECT_FALSE(IsMultiHostTopology(config, device_description));

  device_description.set_gpu_compute_capability(
      se::CudaComputeCapability::Hopper());
  EXPECT_FALSE(IsMultiHostTopology(config, device_description));
}

TEST(IsMultiHostTopologyTest, SingleHostMultiDevices) {
  HloModuleConfig config;
  se::DeviceDescription device_description;

  device_description.set_gpu_compute_capability(
      se::CudaComputeCapability::Ampere());
  config.set_num_partitions(16);
  config.set_replica_count(1);
  EXPECT_FALSE(IsMultiHostTopology(config, device_description));
  config.set_num_partitions(1);
  config.set_replica_count(16);
  EXPECT_FALSE(IsMultiHostTopology(config, device_description));

  device_description.set_gpu_compute_capability(
      se::CudaComputeCapability::Hopper());
  config.set_num_partitions(8);
  config.set_replica_count(1);
  EXPECT_FALSE(IsMultiHostTopology(config, device_description));
  config.set_num_partitions(1);
  config.set_replica_count(8);
  EXPECT_FALSE(IsMultiHostTopology(config, device_description));
}

TEST(IsMultiHostTopologyTest, MultiHosts) {
  HloModuleConfig config;
  se::DeviceDescription device_description;

  device_description.set_gpu_compute_capability(
      se::CudaComputeCapability::Ampere());
  config.set_num_partitions(32);
  config.set_replica_count(1);
  EXPECT_TRUE(IsMultiHostTopology(config, device_description));
  config.set_num_partitions(1);
  config.set_replica_count(32);
  EXPECT_TRUE(IsMultiHostTopology(config, device_description));

  device_description.set_gpu_compute_capability(
      se::CudaComputeCapability::Hopper());
  config.set_num_partitions(16);
  config.set_replica_count(1);
  EXPECT_TRUE(IsMultiHostTopology(config, device_description));
  config.set_num_partitions(1);
  config.set_replica_count(16);
  EXPECT_TRUE(IsMultiHostTopology(config, device_description));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
