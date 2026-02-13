#include <cmath>
#include <random>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>

using namespace tt;
using namespace tt::tt_metal;

int main() {
    // Single-device mesh (1x1)
    std::shared_ptr<distributed::MeshDevice> mesh_device =
        distributed::MeshDevice::create_unit_mesh(0);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();

    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range =
        distributed::MeshCoordinateRange(mesh_device->shape());

    Program program = CreateProgram();
    constexpr tt::tt_metal::CoreCoord core = {0, 0};

    // Tile dimensions: 32x32 bfloat16 values = 2048 bytes
    constexpr uint32_t n_elements_per_tile =
        tt::constants::TILE_WIDTH * tt::constants::TILE_WIDTH;
    constexpr uint32_t single_tile_size = sizeof(bfloat16) * n_elements_per_tile;

    // --- DRAM buffers for inputs and output ---
    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = single_tile_size,
        .buffer_type = tt_metal::BufferType::DRAM,
    };
    distributed::ReplicatedBufferConfig distributed_buffer_config{
        .size = single_tile_size,
    };
    auto src0_dram_buffer =
        distributed::MeshBuffer::create(distributed_buffer_config, dram_config, mesh_device.get());
    auto src1_dram_buffer =
        distributed::MeshBuffer::create(distributed_buffer_config, dram_config, mesh_device.get());
    auto dst_dram_buffer =
        distributed::MeshBuffer::create(distributed_buffer_config, dram_config, mesh_device.get());

    // --- Circular buffers in L1 (SRAM) ---
    constexpr uint32_t num_tiles = 1;
    auto make_cb_config = [&](CBIndex cb_index) {
        return CircularBufferConfig(
                   num_tiles * single_tile_size, {{cb_index, DataFormat::Float16_b}})
            .set_page_size(cb_index, single_tile_size);
    };
    tt_metal::CreateCircularBuffer(program, core, make_cb_config(CBIndex::c_0));
    tt_metal::CreateCircularBuffer(program, core, make_cb_config(CBIndex::c_1));
    tt_metal::CreateCircularBuffer(program, core, make_cb_config(CBIndex::c_16));

    // --- Kernels ---
    // Reader: moves two tiles from DRAM into circular buffers c_0 and c_1
    KernelHandle reader_kernel = CreateKernel(
        program,
        "kernels/dataflow/reader_binary.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::RISCV_1_default,
        });

    // Writer: moves one tile from circular buffer c_16 back to DRAM
    KernelHandle writer_kernel = CreateKernel(
        program,
        "kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
        });

    // Compute: adds tiles from c_0 and c_1, writes result to c_16
    KernelHandle compute_kernel = CreateKernel(
        program,
        "kernels/compute/add_tiles.cpp",
        core,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
        });

    // --- Prepare input data ---
    std::vector<bfloat16> src0_vec(n_elements_per_tile);
    std::vector<bfloat16> src1_vec(n_elements_per_tile);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist0(0.0f, 10.0f);
    std::uniform_real_distribution<float> dist1(0.0f, 10.0f);
    for (size_t i = 0; i < n_elements_per_tile; ++i) {
        src0_vec[i] = bfloat16(dist0(rng));
        src1_vec[i] = bfloat16(dist1(rng));
    }

    // --- Upload inputs to device DRAM ---
    EnqueueWriteMeshBuffer(cq, src0_dram_buffer, src0_vec, false);
    EnqueueWriteMeshBuffer(cq, src1_dram_buffer, src1_vec, false);

    // --- Set kernel runtime arguments ---
    SetRuntimeArgs(
        program,
        reader_kernel,
        core,
        {(uint32_t)src0_dram_buffer->address(), (uint32_t)src1_dram_buffer->address()});
    SetRuntimeArgs(program, compute_kernel, core, {});
    SetRuntimeArgs(
        program, writer_kernel, core, {(uint32_t)dst_dram_buffer->address()});

    // --- Execute ---
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    // --- Read back results ---
    std::vector<bfloat16> result_vec;
    distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_dram_buffer, true);

    // --- Validate against CPU reference ---
    float max_abs_error = 0.0f;
    bool pass = true;
    for (size_t i = 0; i < n_elements_per_tile; ++i) {
        float expected = static_cast<float>(src0_vec[i]) + static_cast<float>(src1_vec[i]);
        float actual = static_cast<float>(result_vec[i]);
        float abs_error = std::abs(expected - actual);
        max_abs_error = std::max(max_abs_error, abs_error);
        if (abs_error > 1e-1f) {
            fmt::print(
                stderr,
                "MISMATCH at index {}: expected {}, got {}, error {}\n",
                i,
                expected,
                actual,
                abs_error);
            pass = false;
        }
    }

    fmt::print("Max absolute error: {}\n", max_abs_error);
    if (pass) {
        fmt::print("PASS: All {} elements match within tolerance.\n", n_elements_per_tile);
    } else {
        fmt::print("FAIL: Result mismatch detected.\n");
    }

    mesh_device->close();
    return pass ? 0 : 1;
}
