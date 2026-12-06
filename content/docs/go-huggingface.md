---
weight: 60
title: "go-huggingface"
---

# **go-huggingface**: Download, Tokenize, and Import HuggingFace Models

The [**go-huggingface**](https://github.com/gomlx/go-huggingface) library provides simple, clean APIs in Go to interact with the [HuggingFace Hub](https://huggingface.co). It includes packages for **downloading** files (`hub`), **tokenizing** text (`tokenizers`), **streaming datasets** (`datasets`), and **importing model weights** directly into GoMLX graphs (`models/transformer`).

{{< callout type="note" >}}
**No GoMLX Dependency for Core Features**: Packages like `hub`, `tokenizers`, and `datasets` are fully self-contained and **do not depend on GoMLX**. You can use them to download files, tokenize sentences, or stream Parquet datasets in any standard Go project.
{{< /callout >}}

---

## 1. Downloading from HuggingFace Hub (`hub`)

**Package**: `github.com/gomlx/go-huggingface/hub`

The `hub` package provides information from any model or dataset repository on the Hub and downloads files. It shares the same cache directory format as the official HuggingFace Python client, so if you already downloaded a model via Python, Go will reuse the same cached files (avoiding duplicate downloads).

### Usage Example
```go
import (
	"fmt"
	"os"

	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/go-huggingface/hub"
)

func main() {
	hfAuthToken := os.Getenv("HF_TOKEN") // Optional token for private or gated models
	repo := hub.New("google/gemma-2-2b-it").WithAuth(hfAuthToken)

	// Iterate over files in the repository
	for fileInfo, err := range repo.IterFileInfos() {
		if err != nil {
			panic(err)
		}
		fmt.Printf("File: %s (Size: %s)\n", fileInfo.Name, humanize.Bytes(fileInfo.Size))
	}

	// Download a specific file to the cache
	localPath, err := repo.DownloadFile("config.json")
	if err != nil {
		panic(err)
	}
	fmt.Printf("Downloaded config.json to: %s\n", localPath)
}
```

---

## 2. Text Tokenizers (`tokenizers`)

**Package**: `github.com/gomlx/go-huggingface/tokenizers`

The `tokenizers` package provides a generic `Tokenizer` interface and multiple implementations:
1. **SentencePiece (Go-native)**: A pure Go tokenizer implementation used by Gemma and Gemma-2 models.
2. **Rust bindings (`github.com/daulet/tokenizers`)**: Integrates with the high-performance Rust tokenizer library to support WordPiece, BPE, and other tokenizers.

### Example: Tokenizing Gemma Text
```go
import (
	"fmt"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/tokenizers"
)

func main() {
	repo := hub.New("google/gemma-2-2b-it")
	tokenizer, err := tokenizers.New(repo)
	if err != nil {
		panic(err)
	}

	sentence := "The book is on the table."
	tokens := tokenizer.Encode(sentence)
	fmt.Printf("Tokens: %v\n", tokens) // Output: [651 2870 603 611 573 3037 235265]
}
```

### Sentence Bucketizing (`tokenizers/bucket`)
When processing batches of text for deep learning, padding sentences to the maximum length of the batch wastes memory and compute. The `tokenizers/bucket` package bucketizes sentences of similar lengths together (using strategies like Power-of-2, Power-of-X, or Two-Bits), dynamically padding only what is necessary:

```go
import "github.com/gomlx/go-huggingface/tokenizers/bucket"

// Create a bucketizer that batches sentences targeting ~8k tokens per bucket
bkt := bucket.New(tokenizer).
	ByTwoBitBucketBudget(8*1024, 16).
	WithMaxParallelization(-1)

// Write sentences to bucketsInputChan; read batched, padded buckets from bucketsOutputChan
go bkt.Run(bucketsInputChan, bucketsOutputChan)
```

---

## 3. Streaming Datasets (`datasets`)

**Package**: `github.com/gomlx/go-huggingface/datasets`

The `datasets` package downloads and streams Parquet-based HuggingFace datasets efficiently. It contains command-line helper tools to fetch and process datasets:

* **`dataset_download`**: Downloads, lists, or deletes split dataset files.
  ```bash
  go run github.com/gomlx/go-huggingface/cmd/dataset_download microsoft/ms_marco
  ```
* **`generate_dataset_structs`**: Generates Go structs matching the Parquet schema.
  ```bash
  go run github.com/gomlx/go-huggingface/cmd/generate_dataset_structs -dataset HuggingFaceFW/fineweb
  ```

### Example: Streaming Parquet Records
Using the generated struct, you can stream records page-by-page. Files are downloaded on-demand in the background, minimizing memory overhead:

```go
import "github.com/gomlx/go-huggingface/datasets"

type FinewebRecord struct {
	Text          string  `parquet:"text"`
	ID            string  `parquet:"id"`
	LanguageScore float64 `parquet:"language_score"`
}

func main() {
	ds := datasets.New("HuggingFaceFW/fineweb")
	
	// Stream records lazily
	for record, err := range datasets.IterParquetFromDataset[FinewebRecord](ds, "sample-10BT", "train") {
		if err != nil {
			panic(err)
		}
		fmt.Printf("ID: %s, Score: %.3f\n", record.ID, record.LanguageScore)
	}
}
```

---

## 4. Importing Transformer Models in GoMLX (`models/transformer`)

**Package**: `github.com/gomlx/go-huggingface/models/transformer`

> [!WARNING]
> **EXPERIMENTAL**: This feature is currently in development and works primarily for Gemma and BERT-based models.

The `models/transformer` package parses HuggingFace JSON configurations and safetensors weight files, mapping the model parameters directly into a GoMLX `model.Store`. It can then build the JIT-compiled attention graph for execution:

```go
import (
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/gomlx/ml/model"
)

func main() {
	repo := hub.New("tencent/KaLM-Embedding-Gemma3-12B-2511")
	hfModel, err := transformer.LoadModel(repo)
	if err != nil {
		panic(err)
	}

	// Load model weights into the GoMLX store
	store := model.NewStore()
	err = hfModel.LoadStore(backend, store)

	// Build the computation graph
	exec, err := model.NewExec1(backend, store, func(scope *model.Scope, tokens *graph.Node) *graph.Node {
		// Sentence embedding graph
		return hfModel.SentenceEmbeddingGraph(scope, tokens, nil)
	})
}
```

---

## 5. Examples & Benchmarks Catalog

The repository includes reusable dataset/model examples under `examples/` (part of the root `go-huggingface` module) and end-to-end benchmark CLIs in a separate [`benchmarks/`](https://github.com/gomlx/go-huggingface/tree/main/benchmarks) Go sub-module (so benchmarks can also link `onnx-gomlx` without adding transitive ONNX dependencies to `go-huggingface`):

* [**`benchmarks/embed`**](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/embed):
  CLI benchmark over Microsoft's MS MARCO passage ranking dataset measuring embedding throughput (passages/s and tokens/s) and peak memory across GoMLX backends for SafeTensors, GGUF, and ONNX models.
* [**`benchmarks/generate`**](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/generate):
  CLI benchmark and reference implementation for autoregressive LLM text generation over Databricks Dolly 15K (supporting SafeTensors and GGUF models, TTFT/decode metrics, side-by-side Ollama comparisons, and teacher-forced benchmarking).
* [**`BAAI-bge-small-en-v1.5`**](https://github.com/gomlx/go-huggingface/tree/main/examples/BAAI-bge-small-en-v1.5):
  Demonstrates how to run a BERT-based small, high-performance sentence embedder model (English v1.5) to perform similarity scoring between query and document vectors in GoMLX.
* [**Databricks Dolly 15K Dataset**](https://github.com/gomlx/go-huggingface/tree/main/examples/dolly):
  Provides a pre-generated Go struct schema (`dolly.Record`) for streaming the ~15,000 instruction-following records from Databricks Dolly 15K (used by [`benchmarks/generate`](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/generate)).
* [**`gemma4-e4bit`**](https://github.com/gomlx/go-huggingface/tree/main/examples/gemma4-e4bit):
  Demonstrates how to execute text generation using Google's quantized Gemma-4-E4B-it (4-bit) model, employing a key-value (KV) cache for fast autoregressive generation.
* [**`kalmgemma3`**](https://github.com/gomlx/go-huggingface/tree/main/examples/kalmgemma3):
  Shows how to load and execute Tencent's KaLM-Embedding-Gemma3-12B-2511 Sentence Encoder for dense vector sentence representation and similarity calculations.
* [**`msmarco`**](https://github.com/gomlx/go-huggingface/tree/main/examples/msmarco):
  Loads and iterates over Microsoft's MS MARCO passage ranking dataset (used by [`benchmarks/embed`](https://github.com/gomlx/go-huggingface/tree/main/benchmarks/embed)).

---

## 6. Tested Models (`modeltests`)

The following models are included in the maintained end-to-end test suite under [**`modeltests/`**](https://github.com/gomlx/go-huggingface/tree/main/modeltests) (see [`docs/ModelTests.md`](https://github.com/gomlx/go-huggingface/blob/main/docs/ModelTests.md)). Each model is continuously verified against independent reference runtimes (PyTorch/HuggingFace `transformers` and `llama.cpp` via `yzma`) for tokenization parity, weight loading, embeddings or prefill logits accuracy, KV-cache parity, and teacher-forced autoregressive generation across GoMLX backends:

| Model Repository | Format | Task | Tested Variants |
| :--- | :--- | :--- | :--- |
| [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | SafeTensors | Text Generation (Hybrid Gated DeltaNet + GQA) | Default (BF16) |
| [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | GGUF | Text Generation | `Q4_0` |
| [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) | SafeTensors | Text Generation (Gated) | Default (BF16) |
| [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) | SafeTensors | Sentence Embedding (BERT) | Default (FP32) |
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | SafeTensors | Sentence Embedding (BERT) | Default (FP32) |
| [`ChristianAzinn/bge-base-en-v1.5-gguf`](https://huggingface.co/ChristianAzinn/bge-base-en-v1.5-gguf) | GGUF | Sentence Embedding (BERT) | `Q4_0` |
| [`second-state/All-MiniLM-L6-v2-Embedding-GGUF`](https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF) | GGUF | Sentence Embedding (BERT) | All 13 quantizations (`Q2_K`, `Q3_K_S`/`M`/`L`, `Q4_0`, `Q4_K_S`/`M`, `Q5_0`, `Q5_K_S`/`M`, `Q6_K`, `Q8_0`, `F16`) |
| [`tencent/KaLM-Embedding-Gemma3-12B-2511`](https://huggingface.co/tencent/KaLM-Embedding-Gemma3-12B-2511) | SafeTensors | Sentence Embedding (Gemma 3) | Default (BF16) |
| [`mistralai/Timestral-28M`](https://huggingface.co/mistralai/Timestral-28M) & [`mistralai/Timestral-123M`](https://huggingface.co/mistralai/Timestral-123M) | SafeTensors | Time-Series Forecasting (`models/timestral`) | `28m`, `123m` (FP32) |

{{< callout type="tip" >}}
Many other model sizes and variants sharing the same architectures (for example `google/gemma-4-E2B-it` or other GGUF quantizations such as `:Q4_K_M`) also work out of the box. You can run the maintained model tests locally in the `go-huggingface` repository with:

```bash
go test -v -p=1 ./modeltests -modeltests -max_tier=small
```

See the [LLM Text Generation guide](/docs/llm-text-generation/) for a step-by-step tutorial on running generative LLMs with GoMLX and `go-huggingface`.
{{< /callout >}}
