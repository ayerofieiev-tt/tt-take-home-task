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

Requires Linux x86_64 (Ubuntu 22.04). On macOS, use QEMU to emulate x86_64.

### QEMU VM Setup (macOS Apple Silicon)

tt-metal requires x86_64 Linux. On macOS with Apple Silicon, we use QEMU to emulate an x86_64 Ubuntu VM with cloud-init for automated provisioning.

#### 1. Install QEMU

```bash
brew install qemu
```

#### 2. Download Ubuntu 22.04 cloud image

```bash
mkdir -p vm && cd vm
wget https://cloud-images.ubuntu.com/jammy/current/jammy-server-cloudimg-amd64.img
# Rename for convenience
mv jammy-server-cloudimg-amd64.img ubuntu-22.04-server-cloudimg-amd64.img
# Resize disk to 80GB (default cloud image is ~2GB)
qemu-img resize ubuntu-22.04-server-cloudimg-amd64.img 80G
```

#### 3. Create cloud-init files

Create `vm/meta-data`:
```yaml
instance-id: tt-metal-vm
local-hostname: tt-metal-vm
```

Create `vm/user-data`:
```yaml
#cloud-config
hostname: tt-metal-vm
manage_etc_hosts: true

users:
  - name: user
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    lock_passwd: false
    plain_text_passwd: user
    ssh_authorized_keys:
      - <your-ssh-public-key>

ssh_pwauth: true

growpart:
  mode: auto
  devices: ['/']

package_update: true
packages:
  - openssh-server

runcmd:
  - systemctl enable ssh
  - systemctl start ssh
```

#### 4. Create cloud-init seed ISO

```bash
cd vm
# On macOS:
hdiutil makehybrid -o seed.iso -hfs -joliet -iso -default-volume-name cidata \
  <(mktemp -d) || \
# Alternative using mkisofs/genisoimage (install via brew):
mkisofs -output seed.iso -volid cidata -joliet -rock user-data meta-data
```

Or more reliably:
```bash
# Create a temp dir with the cloud-init files
mkdir -p /tmp/cidata
cp user-data meta-data /tmp/cidata/
hdiutil makehybrid -o seed.iso -joliet -iso -default-volume-name cidata /tmp/cidata/
```

#### 5. Launch the VM

```bash
cd vm
qemu-system-x86_64 \
  -machine q35 \
  -cpu max \
  -smp 4 \
  -m 8G \
  -drive file=ubuntu-22.04-server-cloudimg-amd64.img,format=qcow2,if=virtio \
  -drive file=seed.iso,format=raw,if=virtio \
  -netdev user,id=net0,hostfwd=tcp::2222-:22 \
  -device virtio-net-pci,netdev=net0 \
  -display none \
  -serial null \
  -daemonize \
  -pidfile qemu.pid
```

Key flags:
- **`-cpu max`**: Exposes all CPU features including AVX2 (required — tt-metal is compiled with `-march=x86-64-v3`)
- **`-smp 4 -m 8G`**: 4 CPU cores, 8GB RAM (minimum for building tt-metal)
- **`hostfwd=tcp::2222-:22`**: Forward host port 2222 to guest SSH port 22
- **`-daemonize`**: Run in background, PID saved to `qemu.pid`

#### 6. SSH into the VM

```bash
# Wait ~60s for first boot + cloud-init to complete
ssh -p 2222 user@localhost
# Or with key:
ssh -i ~/.ssh/your_key -p 2222 user@localhost
```

> **Performance note**: QEMU x86_64 emulation on ARM is ~10-20x slower than native. Building tt-metal takes several hours. Building our project takes seconds.

### Install Dependencies (in VM)

```bash
# Add LLVM repo for clang-20 (tt-metal HEAD requires clang-20)
wget https://apt.llvm.org/llvm.sh && chmod +x llvm.sh && sudo ./llvm.sh 20

# Install build dependencies
sudo apt update && sudo apt install -y git ninja-build \
  clang-20 lld-20 libstdc++-12-dev \
  libhwloc-dev libnuma-dev libboost-dev libtbb-dev \
  libcapstone-dev pkg-config python3-dev python3-pip python3-venv wget curl

# Install cmake >= 3.24 (Ubuntu 22.04 ships 3.22, tt-metal needs 3.24+)
pip3 install cmake --upgrade
export PATH=~/.local/bin:$PATH
```

## Build

```bash
# Clone with submodule
git clone <repo-url> tt_take_home_task
cd tt_take_home_task
git submodule update --init --recursive

# Build tt-metal (takes a long time under QEMU emulation)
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

**Why clang-20?** tt-metal HEAD uses the `x86_64-linux-clang-20-libstdcpp` toolchain. GCC 11 (Ubuntu 22.04 default) fails to compile tt-metal's `reflect` library headers.

**Why `-DTT-Metalium_DIR`?** The cmake package config is installed to `build_Release/lib/cmake/tt-metalium/`, and `find_package` needs to be pointed there explicitly.

## Simulator Setup (ttsim)

The [ttsim](https://github.com/tenstorrent/ttsim) simulator allows running tt-metal programs without Tenstorrent hardware. It provides a `libttsim.so` shared library that emulates a Wormhole or Blackhole chip.

### How it works

tt-metal checks the `TT_METAL_SIMULATOR` environment variable at startup. If set to a path ending in `.so`, it:
1. Loads `libttsim.so` as a simulation backend
2. Looks for `soc_descriptor.yaml` in the **same directory** as the `.so` file
3. Creates a `SimulationChip` instead of connecting to real PCIe hardware

### Setup

Download the prebuilt ttsim binary from [ttsim releases](https://github.com/tenstorrent/ttsim/releases):

```bash
mkdir -p sim

# Download libttsim for Wormhole_B0 (162KB prebuilt binary)
wget -O sim/libttsim.so \
  https://github.com/tenstorrent/ttsim/releases/download/v1.3.4/libttsim_wh.so

# Copy the SOC descriptor — must be named exactly "soc_descriptor.yaml"
cp tt-metal/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml sim/soc_descriptor.yaml
```

### Key environment variables

| Variable | Purpose | Example |
|----------|---------|---------|
| `TT_METAL_SIMULATOR` | Path to `libttsim.so` — enables simulator mode | `$(pwd)/sim/libttsim.so` |
| `TT_METAL_SIMULATOR_HOME` | Directory containing simulator files | `$(pwd)/sim` |
| `TT_METAL_SLOW_DISPATCH_MODE` | Use slow dispatch (required for simulator) | `1` |
| `TT_METAL_RUNTIME_ROOT` | tt-metal runtime files (firmware, headers) | `$(pwd)/tt-metal/build_Release/libexec/tt-metalium` |
| `LD_LIBRARY_PATH` | Must include `libtt_metal.so` | `$(pwd)/tt-metal/build_Release/lib` |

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
