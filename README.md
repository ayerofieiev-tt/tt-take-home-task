# TT-Metal Take-Home: Single-Core Tile Addition

A standalone C++ project that links against tt-metal and runs a single-core element-wise addition kernel on the ttsim simulator (no hardware required).

## What It Does

Adds two 32x32 bfloat16 tiles element-wise on a single Tensix core:

```
DRAM src0 ──> Reader (RISC-V_1) ──> CB c_0 ──┐
                                               ├──> Compute (add_tiles) ──> CB c_16 ──> Writer (RISC-V_0) ──> DRAM dst
DRAM src1 ──> Reader (RISC-V_1) ──> CB c_1 ──┘
```

Three kernels cooperate on core (0,0):
- **Reader** (`kernels/dataflow/reader_binary.cpp`): Reads two tiles from DRAM into circular buffers c_0 and c_1.
- **Compute** (`kernels/compute/add_tiles.cpp`): Adds tiles from c_0 + c_1, outputs to c_16.
- **Writer** (`kernels/dataflow/writer_unary.cpp`): Writes the result tile from c_16 back to DRAM.

The host program validates results against a CPU reference with bfloat16-appropriate tolerance.

## tt-metal Commit

Pinned to commit `a4bcdc7c27` (submodule in `tt-metal/`).

## Environment Setup

Requires Linux x86_64 (Ubuntu 22.04). On macOS, use UTM/QEMU to run an Ubuntu VM.

### UTM/QEMU VM Setup (macOS)

1. Download [Ubuntu 22.04 Server cloud image (amd64)](https://cloud-images.ubuntu.com/jammy/current/)
2. In UTM: **New VM** > **Emulate** > **Linux** > select image
   - Allocate 8+ GB RAM, 4+ CPU cores, 60+ GB disk
   - Use `-cpu max` for QEMU (required for AVX2 support)
3. Configure networking (port forwarding: host 2222 -> guest 22)

### Install Dependencies (in VM)

```bash
# Add LLVM repo for clang-20
wget https://apt.llvm.org/llvm.sh && chmod +x llvm.sh && sudo ./llvm.sh 20

# Install build dependencies
sudo apt update && sudo apt install -y git ninja-build \
  clang-20 lld-20 libstdc++-12-dev \
  libhwloc-dev libnuma-dev libboost-dev libtbb-dev \
  libcapstone-dev pkg-config python3-dev python3-pip python3-venv wget curl

# Install cmake >= 3.24 (Ubuntu 22.04 ships 3.22)
pip3 install cmake --upgrade
export PATH=~/.local/bin:$PATH
```

## Build

```bash
# Clone with submodule
git clone <repo-url> tt_take_home_task
cd tt_take_home_task
git submodule update --init --recursive

# Build tt-metal (takes a while)
cd tt-metal
./build_metal.sh --without-python-bindings
cd ..

# Build this project
cmake -B build \
  -DCMAKE_C_COMPILER=clang-20 \
  -DCMAKE_CXX_COMPILER=clang++-20 \
  -DCMAKE_CXX_STANDARD=20 \
  -DTT-Metalium_DIR=$(pwd)/tt-metal/build_Release/lib/cmake/tt-metalium \
  -DCMAKE_PREFIX_PATH=$(pwd)/tt-metal/build_Release
cmake --build build -j$(nproc)
```

## Simulator Setup (ttsim)

Download the prebuilt ttsim simulator binary from [ttsim releases](https://github.com/tenstorrent/ttsim/releases):

```bash
mkdir -p sim

# Download libttsim for Wormhole_B0
wget -O sim/libttsim.so \
  https://github.com/tenstorrent/ttsim/releases/download/v1.3.4/libttsim_wh.so

# Copy the SOC descriptor (must be named exactly soc_descriptor.yaml)
cp tt-metal/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml sim/soc_descriptor.yaml
```

## Run

```bash
# Set up runtime environment
export LD_LIBRARY_PATH=$(pwd)/tt-metal/build_Release/lib:$LD_LIBRARY_PATH
export TT_METAL_RUNTIME_ROOT=$(pwd)/tt-metal/build_Release/libexec/tt-metalium
export TT_METAL_SIMULATOR_HOME=$(pwd)/sim
export TT_METAL_SIMULATOR=$(pwd)/sim/libttsim.so
export TT_METAL_SLOW_DISPATCH_MODE=1

# Run from project root (kernels are resolved relative to cwd)
./build/tt_add_tiles
```

### Expected Output

```
Max absolute error: 0.0625
PASS: All 1024 elements match within tolerance.
```

## Design Decisions

- **Single core, single tile**: Simplest starting point to validate the full pipeline (host dispatch, data movement, compute, validation).
- **bfloat16 / Float16_b**: Native Tensix data type. Validation uses tolerance of 0.1 to account for limited mantissa precision.
- **Fixed seed RNG**: Deterministic test data for reproducible results (seed = 42).
- **Kernel path resolution**: Kernels are found via current working directory — run the binary from the project root.

## Known Limitations

- Processes only a single 32x32 tile (1024 elements).
- Uses one core — no multi-core parallelism yet.
- No double-buffering (only 1 tile per circular buffer).
