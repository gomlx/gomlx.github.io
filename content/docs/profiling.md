---
title: "Profiling"
lead: "Measure per-operation latency, GPU/CPU timelines in Perfetto, and source-attributed Go CPU flame graphs across GoMLX backends."
weight: 48
---

{{< lightbox src="/img/profiling.png" alt="Perfetto UI timeline of a GoMLX training step on the Go backend showing GoMLX Host spans, Execute: Trainer#1, Main Executor and parallel Executor tracks, and annotated Slice op metadata" width="2776" height="1572" priority="high" caption="Example Perfetto timeline captured with `-profile=ops -profile_serve`, showing `GoMLX Host` spans (`dataset.NextBatch`, `Trainer.TrainStep`), `Execute: Trainer#1`, `Main Executor` and parallel `Executor 2..16` tracks, and per-op scope/shape metadata. Click to view full screen." >}}

{{< callout type="note" >}}
**Experimental API:** The profiling APIs (`compute.Builder` annotations, `github.com/gomlx/compute/profile`, `graph.WithAnnotations`, and `commandline.CreateProfileFlags`) are currently **experimental** and may evolve as we gather real-world feedback.
{{< /callout >}}

## Overview

GoMLX provides a zero-external-dependency profiling architecture split into **two collection types** (how execution is measured) and **three output formats** (how results are inspected):

### Collection Types

1. **Type A — Deterministic Per-Operation Timing & Timeline (`CollectOps` / `CollectTimeline`, CLI `-profile=ops` or `-profile=intra_op`)**
   - Wraps each executed backend operation with a fast stopwatch (user-space monotonic clock on the `"go"` backend, ~40 ns/op; GPU stream `cuEventRecord` / `cuEventElapsedTime` on `"cuda"`, automatically bypassing CUDA Graph replay while profiling and resuming it on `Stop()`).
   - Ideal for profiling **a single execution or training step** after warm-up (even sub-millisecond steps) across both CPU and GPU backends.
   - Captures exact op call counts, self wall time (excluding double-counted control-flow closure children), worker CPU time, output tensor bytes, live temporary memory curves, and chronological timelines.

2. **Type B — Go 100 Hz CPU Sampling with Annotation Stack Rewriting (`CollectGoCPU`, CLI `-profile=cpu`)**
   - Runs Go's built-in `runtime/pprof` CPU sampler while the `"go"` backend propagates pre-allocated per-node `"gomlx_id"` goroutine labels across its persistent worker pool (`scheduler.Scheduler`).
   - On `Stop()`, `compute/profile` resolves every sample's `"gomlx_id"` back to its GoMLX model scope and Go `file:line`, strips worker-pool boilerplate, and splices the GoMLX hierarchy **directly above the sampled Go and SIMD assembly (AVX2/AVX-512/NEON/SME) kernel frames**.
   - Ideal for multi-second CPU training or inference runs when optimizing kernels, memory layouts, or host-side Go overhead.

### Output Formats

- **`pprof` Flame Graphs & Source View (`.pb.gz`)**: Produced by `report.OpsPProf()` and `report.GoCPUPProf()`. Open interactively with `go tool pprof -http=:8080 <file.pb.gz>`. Supports re-grouping the exact same run by model scope (`ScopesThenSource`, `ScopesOnly`) or by Go source code line (`SourceThenScopes`, `SourceOnly`).
- **Perfetto / Chrome Trace Timeline (`.json.gz`)**: Produced by `report.ChromeTrace()`. Shows chronological execution spans, parallel branch tracks, optional intra-op worker chunks (`TimelineIntraOp`), step markers, live temporary memory (bytes), and active worker concurrency in [ui.perfetto.dev](https://ui.perfetto.dev/).
- **Markdown Summary Table**: Produced by `report.Summary()` for immediate CLI / SSH inspection, grouped by `GroupByScope`, `GroupBySource`, or `GroupByOpType`.

---

## Standard CLI Flags (`ui/commandline`)

The fastest way to profile a GoMLX training program or benchmark is via `commandline.CreateProfileFlags()`.

### Available Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-profile` | `""` | Collection mode: `""` (off), `"ops"` (Type A: 1 step after warm-up; automatically forces `train_steps = global_step + warmup + steps`), `"intra_op"` (same + intra-op worker chunk spans), `"cpu"` (Type B: Go CPU sampling during normal training), or `"all"` (both). |
| `-profile_output` | `""` | Output file path or base prefix (defaults to `"gomlx_profile"` when `-profile` is enabled). |
| `-profile_format` | `"auto"` | Comma-separated output formats: `"auto"`, `"summary"`, `"pprof"`, `"trace"` (aliases: `"perfetto"`, `"chrome"`). |
| `-profile_view` | `"scopes_source"` | Report organization: `"scopes_source"` (scopes $\to$ `file:line`), `"source_scopes"` (`file:line` $\to$ scopes), `"scopes"` (scopes only), `"source"` (source code lines only), or `"ops"` (flat by backend `OpType`). |
| `-profile_warmup` | `1` | Warm-up steps/executions skipped before recording begins. |
| `-profile_steps` | `0` | Steps/executions to record (`0` = mode default: `1` for `"ops"`/`"intra_op"`, unlimited for `"cpu"`/`"all"`). |
| `-profile_serve` | `false` | Starts a local stdlib HTTP launcher (`http://127.0.0.1:9001/`, zero external dependencies) that opens `https://ui.perfetto.dev/` and transfers the generated trace via Perfetto's `postMessage` API (no CORS or Private Network Access setup required). |

### Quick CLI Examples

```bash
# 1. Deterministic 1-step op & Perfetto timeline profile on MNIST (runs 1 warm-up + 1 profiled step):
go run ./examples/mnist/demo -report=false -profile=ops -profile_output=/tmp/mnist_ops

# 2. Same on the pure-Go CUDA backend (automatically records per-op GPU stream events):
GOMLX_BACKEND=cuda go run ./examples/mnist/demo -report=false -profile=ops -profile_output=/tmp/mnist_cuda

# 3. Serve the Perfetto trace locally with a one-click https://ui.perfetto.dev/ link:
go run ./examples/adult/demo -profile=ops -profile_serve

# 4. Go 100 Hz CPU sampling organized by Go source code lines during normal training:
go run ./examples/adult/demo -set="train_steps=2000;plots=false" \
    -profile=cpu -profile_view=source -profile_output=/tmp/adult_cpu

# Inspect any generated .pb.gz file with Go's built-in pprof web UI (Flame Graph, Top, Source view):
go tool pprof -http=:8080 /tmp/adult_cpu_cpu.pb.gz
```

### Exposing the Standard Flags in Your Program

#### Training Loop (`train.Loop`)

```go
func main() {
    store := createModelStore()
    settings := commandline.CreateSettingsFlag(store, "")
    profFlags := commandline.CreateProfileFlags()
    flag.Parse()

    paramsSet, err := commandline.ParseSettings(store, *settings)
    if err != nil {
        log.Fatal(err)
    }
    // Enables build-time annotations and, in -profile=ops/intra_op mode,
    // adjusts train_steps to global_step + warmup + profile_steps.
    if err := profFlags.ApplyToStore(store); err != nil {
        log.Fatal(err)
    }

    // ... build backend, trainer, loop ...
    if err := profFlags.AttachToLoop(loop, backend); err != nil {
        log.Fatal(err)
    }
    // ... run loop ...
}
```

#### Inference / Benchmark Program (No `train.Loop`)

```go
func main() {
    profFlags := commandline.CreateProfileFlags()
    flag.Parse()
    if err := profFlags.Setup(); err != nil {
        log.Fatal(err)
    }

    backend := compute.MustNew()
    profSession, err := profFlags.Start(backend)
    if err != nil {
        log.Fatal(err)
    }
    defer func() {
        if err := profSession.Finish(); err != nil {
            log.Fatal(err)
        }
    }()

    // ... compile & run inference ...
}
```

---

## Programmatic API (`github.com/gomlx/compute/profile`)

### Annotations Are Disabled by Default

To ensure zero memory and build-time overhead in production, GoMLX does **not** record scope/source annotations unless enabled **before** graph compilation (warm-up):

- Per-executor: `exec.WithAnnotations(true)` (on `*graph.Exec` or `*model.Exec`)
- Per-graph: `g.WithAnnotations(true)`
- Process-wide: `graph.SetDefaultAnnotations(true)` or environment variable `GOMLX_ANNOTATIONS=1`

By default (`RequireAnnotations(true)`), `profile.New(backend).Start()` fails fast with instructions if compiled executables lack annotations. Pass `.RequireAnnotations(false)` when profiling raw unannotated backend ops.

### Adding Custom Scopes

GoMLX automatically instruments `train.Trainer` (`train_step/{forward,loss,optimizer,metrics}`), `autodiff.Gradient` (`vjp/<forward_scope>` with tag `phase=vjp`), `ml/layers` (`Dense`, `Convolution`, `Embedding`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `MultiHeadAttention`), `ml/zoo/transformer`, `onnx-gomlx`, and `go-huggingface/models`.

To add custom logical scopes in your own model code (zero allocations when annotations are disabled):

```go
func MyBlock(scope *model.Scope, x *graph.Node) *graph.Node {
    g := x.Graph()
    defer g.PushAnnotationScope("my_block", map[string]string{"stage": "encoder"})()
    // ... build ops ...
    return x
}
```

### Fluent `Profiler` & Multi-View Export Example

```go
exec.WithAnnotations(true)
for range 3 {
    _ = exec.MustExec(input) // Warmup (0 runtime profiling overhead)
}

prof := profile.New(backend).
    CollectOps(true).
    CollectTimeline(profile.TimelineOps).
    MaxExecutions(1)
if err := prof.Start(); err != nil {
    log.Fatal(err)
}
_ = exec.MustExec(input)

report, err := prof.Stop()
if err != nil {
    log.Fatal(err)
}

fmt.Println(report.Summary().GroupBy(profile.GroupByScope).String())
_ = report.OpsPProf().Hierarchy(profile.ScopesThenSource).Save("/tmp/ops_by_scope.pb.gz")
_ = report.OpsPProf().Hierarchy(profile.SourceOnly).Save("/tmp/ops_by_source.pb.gz")
_ = report.ChromeTrace().Save("/tmp/timeline.json.gz")
```

---

## Backend Support Matrix

Inspect `backend.Capabilities().Profiling` at runtime to query supported features:

| Backend | Builder Annotations | Runtime Toggle | Per-Op Timers (`OpsPProf` / `Summary`) | Timeline (`ChromeTrace` / Perfetto) | Go CPU Stack Rewrite (`GoCPUPProf`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`go`** | Yes (survives CSE, fusion, specialization) | Yes | Yes (ns wall + worker CPU sum) | Yes (`Executions`, `Ops`, `IntraOp`, memory & concurrency counters) | Yes (worker label propagation) |
| **`cuda`** | Yes (survives fusion clusters) | Yes (auto-bypasses CUDA Graph replay while active) | Yes (per-op GPU stream `cuEventElapsedTime`) | Yes (GPU stream event timeline) | No (GPU kernels) |
| **`xla`** | Yes (emits MLIR `loc("...")` in StableHLO) | Yes | Execution-level spans | Execution-level spans + temp device memory | No |
| **`onnx`** | Yes (tags `onnx.NodeProto.Name`) | Yes | Execution-level spans | Execution-level spans | No |
| **`mps` / `mlx`** | Yes | Yes | Execution-level spans | Execution-level spans | No |
