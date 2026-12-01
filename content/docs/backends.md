---
title: "Backend"
lead: "Understand backend engines, PJRT pluggable plugins, and execution environments."
weight: 20
---

## Overview

GoMLX is a Machine Learning focused API, that "lowers" computations into a standard portable internal GO API defined in `compute.Backend`.

If you are simply using GoMLX, you don't really need to worry about the backend API, you just need to know that you can select, based
on where you want to execute your models (CUDA, CPU, using pure Go). Simply create a backend at program startup with `compute.New()` and
reuse it throughout the application lifetime.

---
## Configuring the Execution Environment

Most programs will simply use `compute.New()` to create a backend in a program, or `testutil.BuildTestBackend()` for tests.
Both default to the "best" backend available (out of the linked in backends).

You can configure which backend to use and specify options in two ways: programmatically using the
`compute.NewWithConfig(config)` function or setting the environment variable 
**`GOMLX_BACKEND`**, which will be used by `compute.New()`.

Example `config` (or `GOMLX_BACKEND`) values:

  * `go`: Forces the pure Go backend.
  * `cuda`: Uses the pure Go direct CUDA backend (`github.com/gomlx/compute-cuda`, experimental — no CGO, native dynamic shapes, included automatically by `backends/default` on Linux and Windows; select a GPU with e.g. `cuda:device=1`).
  * `xla`: Uses the XLA backend. It will attempt to use one of TPU, CUDA (Nvidia GPU), or CPU in that order.
    You can also specify which XLA plugin to use explicitly: E.g.: `xla:cpu`, `xla:cuda`.
  * `mps`: Uses the Apple Silicon GPU backend via Metal Performance Shaders Graph (`MPSGraph`) on macOS (included automatically by `backends/default` on Darwin).
  * `mlx`: Uses the Apple Silicon GPU backend via Apple's [MLX](https://github.com/ml-explore/mlx) (`mlx::core`) on macOS (included automatically by `backends/default` on Darwin; requires `brew install mlx`). You can also specify `mlx:dynamic` for native dynamic shapes without recompilation.
  * `onnx`: Uses the ONNX Runtime backend (included by `backends/default` when built with `-tags=onnx`, or by importing `github.com/gomlx/compute-onnx`).
    You can also specify which accelerator to use explicitly: E.g.: `onnx:cpu`, `onnx:cuda`, `onnx:migraphx`.

See below for specific backend configurations.


## Supported Backends

---

### 1. The XLA Backend (`"xla"`)
This is the default and highest-performance backend. It calls XLA (the compiler powering JAX, TensorFlow, and PyTorch/XLA) to compile graphs to optimized machine code.

* **Pros**: Incredibly fast, supports GPU (CUDA) and TPU execution, performs operator fusion and memory optimizations automatically.
* **Cons**: Relies on CGO (which requires C/C++ dependencies) and currently only supports static shapes (compilation is tied to fixed input dimensions).

The `xla` plugin expects a config string in the format `xla:<plugin>[,<option>=<value>]...`. Where `<plugin>` can be set to "cpu", "cuda" or "tpu" or 
the path for the PJRT plugin (see below) to use. The following options are supported:


Configuration options:

- **`tf32`** (boolean, default=true): controls whether to use TF32 for DotGeneral operations that are using float32
  (it can be faster in modern GPUs). It's enabled by default.
- **`shared_buffer`** (boolean, default=true): controls whether to use shared buffers for the device buffer
  (where device=CPU). It's enabled by default if the plugin is called "cpu".
- **`preallocate`** (boolean, default=false): whether the CUDA PJRT preallocates a large portion of the memory.
- **`memory_fraction`** (float, default=0.75): how much memory to preallocate, if preallocate=true. CUDA only.
- **`allocator`** (string, default="default"): which allocator to use. For CUDA the available ones are "default"
  (== "bfc"), "bfc" ("best-fit for coalescing", avoids framementation), "cuda_async" (dynamic, no preallocation),
  "platform" (slow, good for debugging), "vmm". CUDA only.
- **`visible_devices`** (list of integers, e.g., "0;1;2"): list IDs of the devices made visible to the backend.
- **`use_tfrt_gpu_client`** (boolean, default=false): uses the "TFRT" dispatcher for GPU.

Example:

* **`GOMLX_BACKEND=xla:cuda,preallocate=true`**: Use XLA CUDA, and preallocate 75% (the default) for faster memory management for this session.

The PJRT plugins also read the `XLA_FLAGS` environment variable for additional lower-level configurations. Set `XLA_FLAGS=--help` and 
it will return an error with the messages.

#### XLA's Pluggable PJRT Plugin Architecture

XLA uses a "plugin" model, where it defines a standard C API called **PJRT** ("Pretty much Just another RunTime") 
and a language (_StableHLO_) to express the computation and there are plugins (sometimes closed source) that implement
them.  

If you are only using GoMLX, you don't need to know this, but if you are curious, this is how it looks:

```mermaid
graph TD
    GoMLX["GoMLX App"] --> ComputeAPI["compute.Backend Interface"]
    ComputeAPI --> XLA["xla Backend (CGO)"]
    XLA --> PJRTLoader["PJRT Dynamic Linker"]
    PJRTLoader -->|Load plugin.so| CPU["CPU PJRT Plugin"]
    PJRTLoader -->|Load plugin.so| CUDA["CUDA (Nvidia) PJRT Plugin"]
    PJRTLoader -->|Load plugin.so| TPU["TPU (Google Cloud) PJRT Plugin"]
```

PJRT plugins are dynamically loaded libraries (`.so` on Linux, `.dylib` on macOS, `.dll` on Windows). There is typically one plugin per target hardware accelerator.

#### PJRT Auto-Installation
To simplify the developer experience, GoMLX includes an auto-installer. At startup, the `xla` package checks if a compatible PJRT plugin is installed. If not, it downloads and caches the required binaries locally in:
* **Linux**: `~/.local/lib/go-xla/`
* **macOS**: `~/Library/Application Support/go-xla/`
* **Windows**: `~\AppData\Local\go-xla\`

#### Disabling Auto-Installation
For offline deployment or custom production builds (like Docker images), auto-installation can be disabled:
* **Via Environment Variable**: Set `GOMLX_NO_AUTO_INSTALL=1`.
* **Programmatically**: Call `xla.EnableAutoInstall(false)` before initializing the backend.

---

### 2. The Go Backend (`"go"`)
A pure Go implementation of the compute API. It does not use CGO or C++ libraries.

* **Pros**: 100% portable. It compiles easily to WebAssembly (WASM) and runs in the browser, making it possible to deploy models on client-side web apps. Also supports dynamic shapes.
* **Cons**: Slower than GPU/TPU accelerators or XLA for heavy model training.
* **Performance Enhancements**:
  * **SIMD & Hardware Matrix Acceleration (AMD64 & ARM64)**: When built with `GOEXPERIMENT=simd` (Go 1.27+), utilizes Go's `simd` and `simd/archsimd` packages alongside handwritten assembly microkernels for:
    * **AMD64**: `AVX2` and `AVX-512` (including `AVX-512 VNNI`) microkernels for `DotGeneral`, `FusedDense`, `FusedQuantizedDense`, `FusedScaledDotProductAttention` (`SDPA`), `FusedLayerNorm`, `FusedSoftmax`, reductions, and activations.
    * **ARM64 (`darwin/arm64` & `linux/arm64`)**: `NEON` (`FEAT_ASIMD`) and Scalable Matrix Extension (`FEAT_SME`, e.g., on Apple M4/M5/M6) assembly microkernels across `DotGeneral`/`FusedDense` (`Float32`, `Float16`, `BFloat16`, `Float64`), `FusedScaledDotProductAttention`, reductions, trailing-axis binary broadcasts, `Where`, and hardware `Float16`/`BFloat16` conversions—with asymmetric CPU cluster probing and hybrid SME + NEON co-execution across Super, Performance, and Efficiency cores (reaching up to **2.51 TFlops/s** on Apple M6).
  * **Hierarchical 3-Level Parallel Scheduler**: Prioritizes `Inter-Call` > `Intra-Op` > `Inter-Op` parallelism using persistent workers, deadlock-free work-helping, dynamic graph execution, and Guided Self-Scheduling (GSS).
  * **Fused Operations & Constant Weight Caching**: Implements fused attention, layer normalization, softmax, dense/activation operations, and one-time GEMM constant weight panel pre-packing with automatic raw buffer eviction to minimize memory allocations and bandwidth.
  * **Quantization**: Supports quantized operations (`FusedQuantizedDense`, `FusedQuantizedDenseVJP`, `QuantizedEmbeddingLookup`) across all 12 GGML/GGUF block formats (`Q4_0`–`Q8_0`, `IQ4_NL`, `Q2_K`–`Q8_K`), `QuantLinear` (`Int8`, `Uint8`, `Int4`, `Uint4`, `Int2`, `Uint2`), and `QuantNF4` for faster inference and QLoRA backpropagation on smaller memory footprints.

Configuration options (via `GOMLX_BACKEND="go:<option1>,<option2>=<value>"`):

* **`parallelism=<N>`**: Sets the maximum number of worker goroutines in the intra-op scheduler pool **and** throttles concurrent `Executable.Execute()` calls to at most `N` (when `N > 0`; `parallelism=1` disables intra-op multi-threading; `parallelism=0` disables parallelism; `parallelism=-1` is unlimited).
  * **Default**: Uses **physical CPU cores** (`min(PhysicalCores(), runtime.GOMAXPROCS(0))`) when **AVX-512** is active (since 512-bit AVX-512 kernels saturate each physical core's FMA/VNNI/BF16 units and private L1/L2 caches with a single thread), and **`runtime.GOMAXPROCS(0)`** otherwise (AVX2, ARM64, or non-SIMD builds).
  * **Note on heterogeneous and high-core-count CPUs**: Modern CPUs are very heterogeneous — with asymmetric Performance/Efficiency core clusters (e.g., Intel hybrid P+E cores where P-cores have Hyper-Threading and E-cores do not, or Apple Silicon Super/Performance/Efficiency clusters), SMT/Hyper-Threading, multi-CCD/V-Cache L3 layouts, and varying SIMD widths — so the automatic default will not always be optimal for every CPU and workload.
  * **High-core-count server CPUs (AMD EPYC / Intel Xeon, 64–192+ cores)**: While high core counts scale well for **inter-call** concurrency (many simultaneous `Execute()` calls), single-stream **intra-op / inter-op** parallelism often hits diminishing returns or slows down beyond ~32–64 cores due to cross-CCD/cross-socket synchronization overhead, NUMA memory latency, and per-socket DDR5 bandwidth saturation. On very large EPYC/Xeon machines, use `intra_call_parallelism=<N>` (see below) to cap per-call fan-out while keeping full inter-call concurrency, lower `parallelism=<N>` for single-stream inference, or pin one process per NUMA node (e.g., via `numactl`). For performance-critical deployments, benchmark a few explicit values.
* **`intra_call_parallelism=<N>`**: Optional upper bound on the number of workers (intra-op + inter-op) used within any *single* `Executable.Execute()` call, without reducing the inter-call concurrency cap set by `parallelism` (defaults to `0`, meaning the same limit as `parallelism`). This is expected to be useful on high-core-count AMD EPYC and Intel Xeon servers (e.g., `GOMLX_BACKEND="go:parallelism=192,intra_call_parallelism=32"`): up to 192 concurrent requests can still run simultaneously across all physical cores, while each individual call avoids fanning out across 100+ cores and paying cross-CCD/NUMA synchronization overhead.
* **`num_executors=<N>`**: Sets the maximum number of concurrent graph-node executor goroutines launched during parallel graph execution (defaults to `8`, capped at the effective `parallelism`).
* **`ops_sequential`** / **`ops_parallel`**: Forces independent graph operations to execute sequentially or in parallel where possible (by default, runs dynamically: parallel when a single execution is live, sequential when multiple concurrent calls are active).
* **`dependency_order`** / **`creation_order`**: Selects the topological node scheduling strategy for sequential execution:
  * `dependency_order` *(default)*: Critical-path topological order (schedules nodes with the longest dependency path to an output first, breaking ties by creation order).
  * `creation_order`: Executes nodes in monotonically increasing creation order.
* **`quantized_cache=<always|balanced|never>`** *(default `balanced`)*: Controls constant weight and supporting-tensor (`scale`, `zero_point`, `bias`) caching for `FusedQuantizedDense` (accepts aliases `true`/`1` or bare `quantized_cache` for `always`, and `false`/`none`/`0` for `never`):
  * **`balanced`** *(default)*: Decides once per constant at compile time, caching a tensor only when its cached representation is **`<= 4 MiB`** and its net extra memory (`cached - freed_raw`) is **`<= 2×`** its raw size. This automatically caches 4-bit to 8-bit Mode B (`quantized_matmul=true`) weights in small/medium L3-resident models (such as MiniLM / BGE embedders) as well as small `Float16`/`BFloat16` scales and biases—improving throughput and reducing pooled scratch duplication under concurrent inference—while leaving large LLM layers (`> 4 MiB`), ultra-low-bit (`Q2_K`/`Q3_K`), and Mode A (`float32` panels) uncached to preserve low RAM and DRAM bandwidth.
  * **`always`** (or `true`, `1`, or bare `quantized_cache`): Caches every eligible constant quantized weight (both Mode B K4 panels and Mode A `float32` GEMM panels) and supporting constant tensor regardless of size or expansion ratio. Donated raw buffers are freed once cached; non-donated constants are still cached and shared across graphs while keeping the caller's raw buffer intact.
  * **`never`** (or `none`, `false`, `0`): Disables quantized constant caching completely; all quantized weights and supporting tensors are unpacked or converted on the fly in bounded pooled chunks (`<= 2–4 MiB`).
  * See [`GoBackendMemoryUsage.md`](https://github.com/gomlx/compute/blob/main/docs/GoBackendMemoryUsage.md) for a full breakdown of Go backend memory management, expansion ratios, and caching behavior.
* **`constant_arena[=<true|false>]`** *(default `true`)*: Allocates pre-packed/cached constant weight panels into 2 MiB-aligned off-heap `mmap` chunks advised with `MADV_HUGEPAGE` on Linux, reference-counted per compiled `Builder`/`Executable` so chunks are immediately unmapped back to the OS once all referencing executables (or the backend) are finalized. Also configurable via `GOMLX_GO_CONSTANT_ARENA`.
* **`no_ops`**: Debugging and benchmarking option that allocates output buffers and runs full graph scheduling without executing kernel math, useful for measuring pure framework and scheduler overhead.

*(Tip: Passing an unknown option such as `GOMLX_BACKEND="go:help"` returns an error listing all valid configuration options.)*

It also accepts the following environment variables for fine-grained tuning:

* **`GOMLX_GO_SIMD_AVX512`**: Set to `0` or `false` to disable AVX-512 SIMD implementations (enabled by default when supported by the CPU).
* **`GOMLX_GO_SIMD_AVX512_BF16`**: Set to `0` or `false` to disable native `AVX512_BF16` (`VDPBF16PS`) `BFloat16` matmul kernels and fall back to AVX-512 FP32-unpack kernels (enabled by default when supported by the CPU).
* **`GOMLX_GO_CONSTANT_ARENA`**: Set to `0` or `false` to disable the off-heap `MADV_HUGEPAGE` constant arena (enabled by default).
* **`GOMLX_GO_SIMD_AVX2`**: Set to `0` or `false` to disable AVX2 SIMD implementations (enabled by default when supported by the CPU).
* **`GOMLX_GO_SIMD_NEON`**: Set to `0` or `false` to disable ARM64 NEON (`FEAT_ASIMD`) SIMD implementations (enabled by default when supported by the CPU).
* **`GOMLX_GO_SIMD_SVE`**: Set to `0` or `false` to disable ARM64 SVE SIMD implementations (enabled by default when supported by the CPU).
* **`GOMLX_GO_SIMD_SME`**: Set to `0` or `false` to disable ARM64 Scalable Matrix Extension (`FEAT_SME`) implementations (enabled by default when supported by the CPU).
* **`GOMLX_GO_AVX512_ASM`**, **`GOMLX_GO_AVX2_ASM`**, **`GOMLX_GO_NEON_ASM`**: Set to `0` or `false` to disable handwritten assembly GEMM microkernels and fall back to Go SIMD kernels.
* **`GOMLX_GO_AVX512_KC`**, **`GOMLX_GO_AVX512_MC`**, **`GOMLX_GO_AVX512_NC`** (and corresponding **`GOMLX_GO_AVX2_*`**, **`GOMLX_GO_NEON_*`**, **`GOMLX_GO_NOSIMD_*`**): Override cache blocking parameters (`KC`, `MC`, `NC`) for matrix multiplication.
* **`GOMLX_GO_DOT_MATMUL`**: Set to `0` or `false` to disable the tiled `matmul` implementation in `DotGeneral` (enabled by default).
* **`GOMLX_GO_FUSION`**: Set to `0` or `false` to disable fused operations (enabled by default).
* **`GOMLX_OP_PROFILE`**: Enables per-operator timing summaries in the Go backend. Set to `1` (or `true`) to print a per-op wall/CPU time breakdown every `5` timed runs (after `1` warm-up run), or set to `<N>` (`N > 1`) to print every `N` runs (combine with `GOMLX_BACKEND="go:ops_sequential"` for isolated per-op wall and CPU times).

It's relatively easy to add specialized fused operations, or SIMD versions for specific CPUs. Open an issue in the GoMLX repo, or reach out to us in
our Slack channel for questions.

---

### 3. Darwin (Mac) Backends: `"mps"` and `"mlx"` (`go-darwinml`)
The [`github.com/gomlx/go-darwinml`](https://github.com/gomlx/go-darwinml) repository provides two Apple Silicon GPU backends for macOS (`darwin` with CGO enabled), both included automatically when importing `github.com/gomlx/gomlx/backends/default` on Darwin:

1. **`"mps"` (`github.com/gomlx/go-darwinml/compute/mps`)**: Uses Apple's system **Metal** and **Metal Performance Shaders Graph (`MPSGraph`)** frameworks (no external libraries required).
2. **`"mlx"` (`github.com/gomlx/go-darwinml/compute/mlx`)**: Uses Apple's **[MLX](https://github.com/ml-explore/mlx)** (`mlx::core`) C++ framework (requires `brew install mlx`).

#### 3.1 The `"mps"` Backend (Metal Performance Shaders Graph)
Executes GoMLX computation graphs on Apple Silicon GPUs using macOS's built-in `MPSGraph` framework.

* **Importing**: Automatically included on macOS (`darwin`) when importing `github.com/gomlx/gomlx/backends/default` (requires CGO enabled). You can exclude it at build time with `-tags=nomps`, or import it directly via `import _ "github.com/gomlx/go-darwinml/compute/mps"`.
* **Selection & Configuration Options**: Set `GOMLX_BACKEND=mps` or call `compute.NewWithConfig("mps")` (no additional configuration options).
* **Environment Variables**: None specific to `"mps"` (note: when benchmarking against the `"go"` backend on Apple M4/M5/M6, Apple `SME` in the `"go"` backend is controlled by `GOMLX_GO_SIMD_SME=0`).
* **Architecture & Features**:
  * **Zero-Copy Unified Memory Shared Buffers**: Allocates tensors directly as Metal `MTLBuffer`s (`MTLResourceStorageModeShared`), allowing CPU and GPU to read and write the same physical memory pages without staging copies, with automatic resource cleanup via Go's `runtime.AddCleanup`.
  * **Ping-Pong Buffer Pooling**: Works around `MPSGraph`'s lack of in-place input/output buffer aliasing by pooling donated input `MTLBuffer`s across consecutive executions (with cross-executable stealing to avoid memory duplication on multi-task or multi-shape models).
  * **Fused Operations**: Native support for `FusedSoftmax`, `FusedGelu`, `FusedLayerNorm`, `FusedDense`, `FusedScaledDotProductAttention` (`SDPA`), `FusedAttentionQKVProjection`, and `FusedActivation`.
* **Limitations**:
  * Requires macOS (`darwin`) with CGO enabled and an Apple Silicon GPU.
  * **Unsupported DTypes**: Does not support `Float64`, `Complex64`, `Complex128`, or sub-byte integer types (a hardware/Metal limitation on Apple GPUs).
  * **Unsupported Operations**: Complex & FFT operations (`Complex`, `Real`, `Imag`, `Conj`, `FFT`), bit-level/bitwise-reduction operations (`Bitcast`, `BitCount`, `Clz`, `ReduceBitwiseAnd/Or/Xor`, `ReduceLogicalXor`), `SelectAndScatterSum/Min`, dynamic-shape operations, multi-device collective operations, `OptimizationBarrier`/`SchedulingBarrier`, and quantized fused ops (`FusedQuantizedDense`, `QuantizedEmbeddingLookup`). Operations with GoMLX decompositions (like `CumSum` and `CumMax`) fall back automatically.

#### 3.2 The `"mlx"` Backend (Apple MLX)
Executes GoMLX computation graphs on Apple Silicon GPUs using Apple's [MLX](https://github.com/ml-explore/mlx) framework (`mlx::core`).

* **Prerequisites**: Requires MLX installed on macOS:
  ```bash
  brew install mlx
  ```
  *(See the [MLX installation guide](https://ml-explore.github.io/mlx/build/html/install.html) for alternative installation methods. Building Go programs succeeds even if `mlx` is not installed, and `libmlx.dylib` is loaded dynamically at runtime when the `"mlx"` backend is selected.)*
* **Importing**: Automatically included on macOS (`darwin`) when importing `github.com/gomlx/gomlx/backends/default` (requires CGO enabled). You can exclude it at build time with `-tags=nomlx`, or import it directly via `import _ "github.com/gomlx/go-darwinml/compute/mlx"`.
* **Selection & Configuration Options** (via `GOMLX_BACKEND="mlx[:<options>]"` or `compute.NewWithConfig(...)`):
  * **`mlx`** *(default)*: **Compiled static-shape mode** (`DynamicShapesNone`). Compiles the recorded op tape with `mlx::core::compile(tape_fn, /*shapeless=*/false)` for automatic kernel fusion, and materializes outputs as row-major contiguous arrays (`eager_contiguous`).
  * **`mlx:dynamic`**: **Native dynamic-shape mode** (`DynamicShapesNative`, `DynamicAxes: true`). Replays the lazy MLX op tape directly on runtime input arrays without `mlx::core::compile`, supporting variable batch sizes and sequence lengths (`shapes.DynamicDim`) with zero recompilation overhead.
  * **`mlx:dynamic,lazy_contiguous`**: In dynamic mode, skips materializing row-major contiguity on view outputs (`Transpose`, `BroadcastInDim`, `Slice`) at the end of `Execute()`, deferring `mlx::core::contiguous` until the buffer is accessed on the CPU via `Buffer.Data()` or `Buffer.ToFlatData()`.
* **Environment Variables**:
  * **`MLX_LIBRARY_PATH`**: Optional explicit path to `libmlx.dylib` (if installed in a non-standard location outside `/opt/homebrew/lib/libmlx.dylib` or `/usr/local/lib/libmlx.dylib`).
* **Architecture & Features**:
  * **Zero-Copy Unified Memory Shared Buffers (`mlx::core::array`)**: Allocates unified-memory buffers directly from `mlx::core::allocator::malloc`, exposing shared CPU/GPU pointers as typed Go slices with atomic handle management and `runtime.AddCleanup`.
  * **Native In-Place Buffer Donation**: Releases external `mlx::core::array` references for donated inputs (`donate[i] == true`) before `mlx::core::eval(outputs)` so `use_count() == 1`, enabling MLX's native in-place buffer reuse (`move_shared_buffer`) with only a single copy of model variables in memory.
  * **Broad Operation & DType Coverage**: Supports `Complex64`, `Bitcast`, `BitCount`, `Clz`, bitwise reductions (`ReduceBitwiseAnd/Or/Xor`, `ReduceLogicalXor`), cumulative ops (`CumSum`, `CumProd`, `CumMax`, `CumMin`), 1D/2D/3D `ConvGeneral`, general N-D `ReduceWindow` and `SelectAndScatterMax/Min` (via `mlx::core::as_strided`), `BatchNormForInference/Training/Gradient`, `Call` (via tape inlining), pattern-matched `Sort`, and fused ops (`FusedSoftmax`, `FusedLayerNorm` via `mlx::core::fast::layer_norm`, `FusedActivation`, `FusedDense`, `FusedAttentionQKVProjection`, and `FusedScaledDotProductAttention`).
* **Limitations**:
  * **Unsupported DTypes**: Does not support `Float64`, `Complex128`, or sub-byte integer types (`Int2`, `Int4`, `Uint2`, `Uint4`) on Apple Silicon Metal GPUs.
  * **Unsupported Operations**: Data-dependent control flow (`If` and `While`; `Call` is supported via tape inlining and `Sort` is supported for standard ascending/descending comparators), `SelectAndScatterSum`, `FFT`, multi-device collective operations (`AllReduce`), and quantized fused ops (`FusedQuantizedDense`, `QuantizedEmbeddingLookup`).

> **Performance Note (`"go"` vs `"mps"` / `"mlx"`)**: With the addition of ARM64 `NEON` and Apple `SME` (`FEAT_SME`) SIMD assembly microkernels and the 3-level parallel scheduler in the **`"go"`** backend, the **`"go"` backend is often faster than `"mps"` and `"mlx"`** on Apple Silicon Macs—particularly on small-to-medium models or workloads where Metal command-buffer dispatch and graph compilation overhead dominate (you can test `"go"` with or without SME via `GOMLX_GO_SIMD_SME=0`). We recommend benchmarking `GOMLX_BACKEND=go` (with `GOEXPERIMENT=simd`), `GOMLX_BACKEND=mlx`, and `GOMLX_BACKEND=mps` for your specific model.


---

### 4. The ONNX Runtime Backend (`"onnx"`)
Uses [ONNX Runtime](https://onnxruntime.ai/) (ORT) to execute GoMLX computation graphs on Linux and Windows (amd64). Implemented in package [`github.com/gomlx/compute-onnx`](https://github.com/gomlx/compute-onnx).

* **Pros**: Interoperability with the ONNX ecosystem, ability to execute ONNX models, and support for exporting trained GoMLX models to the standard `.onnx` file format.
* **Cons**: Requires CGO/C++ dependencies for ONNX Runtime. Currently supports Linux/amd64 and Windows/amd64.
* **Importing**: Included in `github.com/gomlx/gomlx/backends/default` when building with `-tags=onnx`. Alternatively, import `github.com/gomlx/compute-onnx` directly.

Configuration options (via `GOMLX_BACKEND=onnx:<options>`):

- **`cpu`**: Forces CPU execution.
- **`cuda`** (or **`gpu`**): Forces CUDA GPU execution via the ONNX Runtime CUDA Execution Provider.
- **`migraphx`** (or **`rocm`**, **`amd`**) *(Experimental)*: Forces AMD GPU execution via the ONNX Runtime MIGraphX Execution Provider.
  Requires ROCm and MIGraphX to be installed (`sudo apt install migraphx migraphx-dev half`). If no ORT library with the
  MIGraphX provider is found, one is automatically installed from [AMD's manylinux wheels](https://repo.radeon.com/rocm/manylinux/)
  matching the local ROCm version — it can also be installed manually with
  `go run github.com/gomlx/compute-onnx/cmd/onnxruntime_installer -migraphx`.
  *Notes / Limitations*:
  - Only `float32`, `int32`, and `int64` graphs are supported.
  - Models with scalar (0-dimensional) inputs fail (upstream issue).
  - Buffers are currently transferred back to CPU (host), which makes training slower.
- **`migraphx_cache_dir=<path>`**: Directory where the MIGraphX compiled-program (`.mxr`) for each model is cached, skipping expensive graph compilation on subsequent runs. Can also be set via `GOMLX_MIGRAPHX_CACHE_DIR`.
- **`<path/to/libonnxruntime.so>`**: Explicit path to the ONNX Runtime shared library binary (`.so`, `.dylib`, or `.dll`), bypassing `ONNXRUNTIME_SHARED_LIBRARY_PATH`.
- **`log=<level>`**: Sets internal logging severity level (0=Error, 1=Warning, 2=Info, 3=Verbose).
- **`intra_op_num_threads=<int>`**: Number of threads to parallelize execution within an operator (default: 0 = all CPU cores). When running multiple concurrent goroutines/workers, set this to `1` to avoid thread oversubscription.
- **`inter_op_num_threads=<int>`**: Number of threads to parallelize execution across independent operators (only effective with `execution_mode=parallel`).
- **`execution_mode=<parallel|sequential>`**: Controls whether independent operators execute sequentially or in parallel. Can also be specified as standalone `parallel` or `sequential`.
- **`cpu_mem_arena=<bool>`**: Enables/disables ONNX Runtime's CPU memory arena allocator (default: true). Disabling (`cpu_mem_arena=false` or `no_cpu_mem_arena`) avoids allocator lock contention across parallel workers.
- **`mem_pattern=<bool>`**: Enables/disables memory pattern optimization (default: true; sequential mode only).
- **`graph_optimization_level=<0|1|2|3|99>`** (or `disable_all`, `basic`, `extended`, `all`): Controls the graph optimization level applied by ONNX Runtime.
- **`session_clones=<int>`**: Maximum number of concurrent ONNX Runtime session clones pooled per compiled Executable (default: `8` on CPU, `1` on GPU). Clones are allocated on-demand as concurrent goroutines execute, eliminating lock contention while avoiding memory overhead for single-threaded usage.
- **Default (empty)**: Auto-detects if an NVIDIA GPU is available and defaults to CUDA if present, then checks for a discrete AMD GPU (ROCm/MIGraphX), otherwise falling back to CPU.

Examples:
- `GOMLX_BACKEND="onnx:cuda,log=2"`
- `GOMLX_BACKEND=onnx:migraphx`
- `GOMLX_BACKEND="onnx:cpu,intra_op_num_threads=1,inter_op_num_threads=1,cpu_mem_arena=false,execution_mode=parallel"`
- `GOMLX_BACKEND="onnx:/path/to/libonnxruntime.so"`

#### ONNX Runtime Auto-Installation
The ONNX Runtime backend includes an auto-installer. At startup, if the ONNX Runtime shared library (`libonnxruntime.so` on Linux, `libonnxruntime.dylib` on macOS, `onnxruntime.dll` on Windows) is not found, it automatically downloads and extracts the official ONNX Runtime binaries locally into:
* **Linux**: `~/.local/lib/onnxruntime/` (or `~/.local/lib/onnxruntime-migraphx/` for MIGraphX)
* **macOS**: `~/Library/Application Support/onnxruntime/`
* **Windows**: `~\AppData\Local\onnxruntime\`

#### Custom Library Path & Disabling Auto-Installation
* **Custom Library Path**: Specify an explicit shared library location by passing a path in the configuration string (e.g. `GOMLX_BACKEND=onnx:/path/to/libonnxruntime.so`, which bypasses `ONNXRUNTIME_SHARED_LIBRARY_PATH`), or by setting the `ONNXRUNTIME_SHARED_LIBRARY_PATH` environment variable.
* **Disabling Auto-Installation**: Set environment variable `GOMLX_NO_AUTO_INSTALL=1` or call `onnxbackend.EnableAutoInstall(false)` programmatically before initializing the backend to prevent automatic downloads (ideal for offline environments or production Docker builds).
* **Standalone Installer Utility**: You can pre-install libraries using the CLI tool in `github.com/gomlx/compute-onnx/cmd/onnxruntime_installer` (pass `-migraphx` to install the ROCm/MIGraphX build).

#### AMD ROCm / MIGraphX Environment Variables *(Experimental)*
The MIGraphX execution provider relies on a local ROCm installation:
* **`ROCM_PATH`**: Directory where ROCm is installed (defaults to `/opt/rocm`). Used to locate `rocminfo` and HIP/MIGraphX libraries when auto-detecting AMD GPUs and ROCm versions.
* **`GOMLX_MIGRAPHX_CACHE_DIR`**: Directory where MIGraphX compiled programs (`.mxr`) are cached, skipping expensive graph compilation on subsequent runs. Equivalent to the `migraphx_cache_dir` configuration key (e.g. `GOMLX_BACKEND=onnx:migraphx,migraphx_cache_dir=/tmp/mxr`); an empty value disables caching.

#### Debugging & Saving Models on Compilation Failure
* **Save Model on Failure**: If graph compilation or session creation fails, set environment variable `GOMLX_ONNX_SAVE_ON_FAILURE=/path/to/failed_model.onnx`. When set, the backend will write the serialized ONNX model protobuf to that file path for inspection and print a `klog` notification.

#### Exporting / Saving Models to `.onnx` Format

With the `onnx` backend enabled, you can save trained GoMLX models to standard `.onnx` files. These files can then be loaded and executed with ONNX Runtime in GoMLX or deployed in other languages and inference engines.

* **Package**: [`github.com/gomlx/gomlx/ml/model/onnx`](https://pkg.go.dev/github.com/gomlx/gomlx/ml/model/onnx) (protected by build tag `//go:build onnx`).
* **Key Functions**:
  * `onnx.SaveToFile(backend, exec, filePath, inputShapes, inputNames, outputNames)`: Exports the computation graph and model parameters to an `.onnx` file.
  * `onnx.Save(backend, exec, writer, inputShapes, inputNames, outputNames)`: Exports the ONNX model to an `io.Writer`.
  * `onnx.LoadFromFile(backend, filePath)` / `onnx.Load(backend, reader)`: Loads an `.onnx` model into an executable for inference within GoMLX.
  * `onnx.IsONNX(backend)`: Returns `true` if the provided `compute.Backend` is an ONNX backend instance (`*onnxbackend.Backend`).
* **Dynamic Axes**: Supports dynamic input dimensions (such as variable batch sizes) using `exec.WithDynamicAxes(...)` and `shapes.MakeDynamic(...)`.
* **Example**: See the [`save_onnx.go`](https://github.com/gomlx/gomlx/blob/main/examples/adult/demo/save_onnx.go) demo in the UCI-Adult example (build with `-tags=onnx`).

#### WebAssembly / Browser Execution (ONNX Runtime Web)

The `onnx` backend also supports compiling to WebAssembly (`GOOS=js GOARCH=wasm`) and executing inside web browsers via [ONNX Runtime Web](https://github.com/gomlx/compute-onnx/blob/main/docs/ort-web.md).

* **Supported Execution Providers**:
  * **`webgpu`** (or `gpu`): Hardware-accelerated GPU shader execution via WebGPU (best for large vision/transformer models and parallel batches).
  * **`wasm`** (or `cpu`): High-speed CPU WebAssembly execution using SIMD instructions (best latency for small models and single-sample loops).
  * **`webnn`**: Hardware NPU/GPU acceleration via the experimental Web Neural Network API in Chromium.
* **Auto-Detection**: Automatically detects WebGPU hardware availability at startup and defaults to `webgpu` if present, otherwise falling back to `wasm` CPU.
* **Zero-Config Script Loading**: If `ort.min.js` is not embedded in the page, the backend automatically injects it from the official CDN at runtime.

#### Inspecting & Visualizing `.onnx` Files

* **CLI Printer (`onnx_printer`)**: To inspect the contents, shapes, initializers, and operations of a `.onnx` model file directly in the terminal, use the `onnx_printer` utility in `github.com/gomlx/compute-onnx/cmd/onnx_printer`:
  ```bash
  go run github.com/gomlx/compute-onnx/cmd/onnx_printer path/to/model.onnx
  ```
  It formats tensor shapes using GoMLX `shapes.Shape` (including dynamic dimension names), prints operations on a single line per op, and truncates large constant tensors (use `-max_items` or `-n` to control element limit).
* **Graphical Visualization**: For interactive graphical diagram visualization of ONNX computation graphs, open your `.onnx` model file using [Netron](https://netron.app/).


---

### 5. The Pure-Go CUDA Backend (`"cuda"`) *(Experimental)*
A **Pure-Go (`CGO_ENABLED=0`) direct CUDA backend** implemented in [`github.com/gomlx/compute-cuda`](https://github.com/gomlx/compute-cuda). It dynamically loads NVIDIA's Driver API (`libcuda.so.1` / `nvcuda.dll`) and cuBLAS (`libcublas.so.*` / `cublas64_*.dll`) at runtime and launches precompiled embedded PTX kernels (`compute_75`) directly on NVIDIA GPUs—requiring no CGo and no build-time CUDA Toolkit (`nvcc`).

* **Pros**:
  * **Zero CGo & zero build-time CUDA dependencies**: Compiles cleanly with `CGO_ENABLED=0`.
  * **Native dynamic shapes (`DynamicShapesNative`)**: Executes variable batch sizes and sequence lengths with zero JIT recompilation stalls (especially beneficial for embeddings, variable-length inference, and GGUF models).
  * **Full fused & quantized GPU kernels**: Native CUDA implementations of `FusedActivation` (all 12 activations incl. `SwiGLU`), `FusedSoftmax`, `FusedLayerNorm`/`RMSNorm` & VJP (with compile-time pre-/post-norm residual-add fusion), `FusedRoPE` (128-bit split-half & general/partial/interleaved), `FusedDense`/VJP (with `cuBLASLt` bias/ReLU/GELU epilogues & sibling `Q+K+V`/`gate+up` fusion), `FusedAttentionQKVProjection`, hybrid cuBLAS batched-GEMM MHA/GQA/MQA & online-softmax `FusedScaledDotProductAttention`, `FusedTopK`, `QuantizedGather`, and `FusedQuantizedDense`/VJP across `QuantLinear`, `QuantNF4`, and all 12 GGML/GGUF block formats (`Q4_0`–`Q8_0`, `IQ4_NL`, `Q2_K`–`Q8_K`, with BF16/TF32 Tensor Core + `cuBLASLt` prefill for `M >= 16` and hardware `__dp4a` MMVQ decode for `M < 16`).
  * **Broad GPU compatibility**: Embedded `compute_75` PTX supports Turing (`sm_75`, e.g., RTX 2080 Ti) through Blackwell (`sm_120`, e.g., RTX 5090), using native `BFloat16`/`Float16` Tensor Cores on Ampere+ (`cc >= 80`) and transparent software `BFloat16` adaptation on pre-Ampere GPUs (`cc < 80`).
  * **CUDA Graph capture/replay, multi-stream lanes & stream-ordered VRAM**: Automatically captures and replays graphs using a per-lane grow-only shared VRAM arena (including dynamic shapes and zero-copy in-place donated KV caches via `cuGraphExecUpdate_v2`), bounded multi-stream execution lanes (`streams=2` default), CUDA 11.2+ `cuMemAllocAsync`/`cuMemFreeAsync`, ref-counted zero-copy views (`Reshape`, `Bitcast`, `Identity`, contiguous `Transpose`/`BroadcastInDim`/`Slice`), and in-place donated-buffer reuse.
* **Cons / Limitations**:
  * Freshly made and experimental; does not perform whole-graph JIT kernel fusion like XLA (relies on cuBLAS/cuBLASLt, compile-time pattern fusion passes, CUDA Graphs, and GoMLX `FusedOps`).
  * `FFT` is not yet implemented (`compute.ErrNotImplemented`), and `HasSharedBuffers()` is `false` (discrete GPU VRAM).
* **Importing**: Automatically included on Linux (`amd64`/`arm64`) and Windows (`amd64`) when importing `github.com/gomlx/gomlx/backends/default`. Exclude it at build time with `-tags=nocuda` (saves ~4.5 MiB of embedded PTX kernels if unused), or import it directly via `import _ "github.com/gomlx/compute-cuda"`.

#### Configuration Options (`GOMLX_BACKEND="cuda[:<options>]"`)

Comma- or semicolon-separated options:

* **`device=<N>`**: CUDA device ordinal to target (default: `0`).
* **`tf32`** / **`tf32=<bool>`** / **`notf32`**: Enable or disable TF32 Tensor Core math for FP32 GEMMs and BF16 Tensor Core prefill for low-bit (`<= 6-bit`) GGML weights on Ampere+ GPUs (`cc >= 80`) (default: `true`). Use `notf32` or `tf32=false` for strict IEEE FP32 GEMMs.
* **`streams=<1..8>`**: Number of bounded concurrent execution lanes (dedicated CUDA streams + cuBLAS/cuBLASLt handles + 32 MiB workspaces, default: `2`). Single-threaded callers reuse lane `0` for CUDA Graph cache locality while concurrent callers overlap across lanes.
* **`graph`** / **`graph=<bool>`** / **`nograph`**: Enable or disable automatic CUDA Graph capture and replay backed by a per-lane shared VRAM arena (default: `true`). Use `nograph` or `graph=false` to force eager stream dispatch (automatically bypassed when `GOMLX_OP_PROFILE` is active or when a graph contains host-sync ops like `NonZero`, `Sort`, `If`, `While`, or `FusedTopK`).
* **`cudnn`** / **`cudnn=<bool>`** / **`nocudnn`**: Enable or disable optional NVIDIA cuDNN (`libcudnn.so.9`/`.8` or `cudnn64_9.dll`, if installed) for accelerating large 2D NHWC convolutions (`im2col` >= 20 MiB) (default: `true`). Smaller convolutions use built-in direct/`im2col` + `cuBLASLt` kernels, and the backend transparently falls back to built-in kernels when cuDNN is absent. Use `nocudnn` or `cudnn=false` to disable cuDNN explicitly.

Examples:
* `GOMLX_BACKEND=cuda`
* `GOMLX_BACKEND=cuda:device=1`
* `GOMLX_BACKEND=cuda:notf32`
* `GOMLX_BACKEND=cuda:nograph`
* `GOMLX_BACKEND="cuda:device=0,streams=4,notf32"`

#### Runtime Requirements & Environment Variables

Requires an NVIDIA GPU (`sm_75` / Turing or newer) with a compatible NVIDIA driver (`libcuda.so.1` / `nvcuda.dll`) and cuBLAS (`libcublas.so.13`/`.12`/`.11`/`.so` or `cublas64_*.dll`; `libcublasLt` is loaded optionally for fused bias/activation GEMM epilogues, and `libcudnn.so.9`/`.8` is loaded optionally for large 2D NHWC convolutions).

Library discovery searches in order and reports every checked variable and directory if a library is missing:
* **`GOMLX_CUDA_LIB_DIR`**: Explicit directory override list (searched first, before OS dynamic linker paths).
* **`LD_LIBRARY_PATH`** (Linux) / **`PATH`** (Windows) and OS dynamic linker cache (`/etc/ld.so.cache`, `System32`).
* **`CUDA_PATH`**, **`CUDA_HOME`**, **`CUDA_ROOT`** (and **`CUDNN_PATH`**, **`CONDA_PREFIX`**, **`VIRTUAL_ENV`** for cuBLAS/cuBLASLt/cuDNN).
* Standard system and versioned CUDA Toolkit directories (e.g., `/usr/local/cuda/lib64`, `/usr/local/cuda-*/lib64` newest-first, `/usr/lib/wsl/lib` on WSL2, `/usr/lib/x86_64-linux-gnu`).
* **`CUDA_VISIBLE_DEVICES`**: Respected by the NVIDIA driver to restrict visible GPU ordinals (included in device-not-found / out-of-range error messages).

Diagnostics & profiling environment variables:
* **`GOMLX_OP_PROFILE`**: Opt-in per-op CUDA event profiler (`"1"`, `"true"`, or `<N>` to print a per-op GPU timing summary every `N` executions; disables CUDA Graph capture while active).
* **`GOMLX_CUDA_GRAPH_DEBUG`**: When set to any non-empty value (e.g., `1`), logs CUDA Graph capture/update/eligibility diagnostics to stderr.

---

## Devices and `DeviceNum`

A backend can be connected to multiple accelerator devices (for instance, a machine with multiple GPUs or a TPU pod). To address specific devices within a backend, GoMLX uses the `compute.DeviceNum` type (which is an integer wrapper).

* **Single-Device Default**: If you are not using multiple accelerators, you can always simply default this device number to `0`.
* **Addressing Devices**: For multi-device setups, device numbers range from `0` to `backend.NumDevices() - 1`. You specify this number when allocating buffers on specific devices (e.g., in `tensors.FromShapeForBackend`), performing distributed computations, or pinning executions.

There is support for distributed execution, including distributed datasets and distributed training, see packages `compute/distributed`, `gomlx/core/tensors/dtensor` along with the standard packages to train models.

---

## Backend Compliance Testing

**For anyone wanting to develop a new backend.**

To ensure different backend engines behave identically and yield mathematically correct results, GoMLX includes a compliance test suite in `support/backendtest`.

If you write a custom backend, you can run all compliance checks by referencing this package in your test file:

```go
package mybackend_test

import (
    "testing"
    "github.com/gomlx/compute/support/backendtest"
)

func TestCompliance(t *testing.T) {
    // Run all official compliance tests against your backend
    backendtest.RunAll(t, myBackend)
}
```
Compliance tests automatically check backend capabilities. Any tests that require operations your backend does not yet implement are gracefully skipped.
