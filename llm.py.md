采用多重继承

**BeamSearchOfflineMixin**：支持 beam search 的离线生成。

**PoolingOfflineMixin**：支持 pooling 类任务（如 embedding、分类）。

**OfflineInferenceMixin**：实现了 _run_completion、_run_chat、_run_engine 等公共离线推理逻辑。

```python
class LLM(BeamSearchOfflineMixin, PoolingOfflineMixin, OfflineInferenceMixin):
    def __init__(self, model: str, ...):
        self,
        model: str,
        *,
        runner: RunnerOption = "auto",
        convert: ConvertOption = "auto",
        tokenizer: str | None = None,
        tokenizer_mode: TokenizerMode | str = "auto",
        skip_tokenizer_init: bool = False,
        trust_remote_code: bool = False,
        allowed_local_media_path: str = "",
        allowed_media_domains: list[str] | None = None,
        tensor_parallel_size: int = 1,
        dtype: ModelDType = "auto",
        quantization: QuantizationMethods | None = None,
        revision: str | None = None,
        tokenizer_revision: str | None = None,
        chat_template: Path | str | None = None,
        seed: int = 0,
        gpu_memory_utilization: float = 0.92,
        cpu_offload_gb: float = 0,
        offload_group_size: int = 0,
        offload_num_in_group: int = 1,
        offload_prefetch_step: int = 1,
        offload_params: set[str] | None = None,
        enforce_eager: bool = False,
        enable_return_routed_experts: bool = False,
        disable_custom_all_reduce: bool = False,
        hf_token: bool | str | None = None,
        hf_overrides: HfOverrides | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        pooler_config: PoolerConfig | None = None,
        structured_outputs_config: dict[str, Any]
        | StructuredOutputsConfig
        | None = None,
        profiler_config: dict[str, Any] | ProfilerConfig | None = None,
        attention_config: dict[str, Any] | AttentionConfig | None = None,
        kv_cache_memory_bytes: int | None = None,
        compilation_config: int | dict[str, Any] | CompilationConfig | None = None,
        quantization_config: dict[str, Any] | QuantizationConfigArgs | None = None,
        logits_processors: list[str | type[LogitsProcessor]] | None = None,
        spec_method: str | None = None,
        spec_model: str | None = None,
        spec_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
```

---

### 表格1：必填 / 最常用参数

| 参数 | 说明 | 典型使用 |
|------|------|----------|
| `model` (必填) | 模型 ID（HuggingFace 路径）或本地路径 | `model="meta-llama/Llama-2-7b-chat-hf"` |
| `tensor_parallel_size` | 张量并行度，即使用多少块 GPU 切分模型权重 | 单卡=1，多卡=2,4,8。单卡够用时无需改动 |
| `gpu_memory_utilization` | GPU 显存使用率（0~1），vLLM 会预分配该比例显存用于 KV Cache | 默认 0.92，显存紧张可调低至 0.8~0.85 |
| `dtype` | 模型权重的数据类型 | `"auto"`（默认，自动半精度）、`"float16"`、`"bfloat16"`。有时需要强制 `"float32"` 保精度 |
| `quantization` | 量化方法，减少显存占用 | `"awq"`, `"gptq"`, `"squeezellm"`, `"fp8"` 等。如果模型已量化，通常会自动识别 |
| `max_model_len` | **（通过 kwargs 传入）** 最大序列长度（输入+输出 tokens）。vLLM 默认从模型 config 读取，但可能需要手动限制以节省显存 | `max_model_len=4096` |
| `trust_remote_code` | 是否信任并执行模型仓库中的自定义代码 | 使用非官方或自定义模型时设为 `True` |
| `enforce_eager` | 是否禁用 CUDA graph 加速（默认 `False`）。开启 eager 模式会降低性能，但便于调试或避免某些算子问题 | 遇到奇怪错误时可设为 `True` 临时绕过 |

---

### 表格2：次要参数

| 参数 | 说明 | 何时使用 |
|------|------|----------|
| `tokenizer` | 显式指定 tokenizer 路径（默认与 `model` 相同） | 模型与 tokenizer 分开存储时 |
| `tokenizer_mode` | tokenizer 模式：`"auto"` 或 `"slow"` | 遇到 tokenizer 速度问题或兼容性错误时用 `"slow"` |
| `revision` / `tokenizer_revision` | 指定模型或 tokenizer 的 git 版本（分支、tag、commit hash） | 需要使用特定模型版本时 |
| `seed` | 随机种子（默认 0） | 需要可复现的生成结果 |
| `cpu_offload_gb` | 将一部分 KV Cache 或权重 offload 到 CPU 内存（单位 GB） | 显存极度不足时，但会显著降低速度 |
| `disable_custom_all_reduce` | 禁用自定义的 all-reduce 实现 | 多卡通信出现 hang 或兼容性问题时 |
| `chat_template` | 自定义聊天模板文件路径或字符串 | 使用非标准对话格式时需要 |
| `hf_token` | HuggingFace 认证 token | 下载需要登录的 gated model |
| `compilation_config` / `spec_*` | 编译优化或推测解码（speculative decoding）相关 | 高级性能调优时使用 |

---

### 表格3：通过 kwargs 传递的其他重要参数

| 参数（通过 kwargs） | 作用 | 示例 |
|---------------------|------|-------|
| `max_model_len` | 限制最大序列长度（输入+输出总长度） | `max_model_len=2048` |
| `block_size` | PagedAttention 的 block 大小（默认 16） | 极少需要改 |
| `enable_prefix_caching` | 是否启用自动前缀缓存（vLLM 0.3.3+） | `enable_prefix_caching=True` |
| `swap_space` | （已废弃，但仍有人用）CPU 交换空间大小（GB） | 不再建议使用 |

---

```python

    def generate(
        self,
        prompts: PromptType | Sequence[PromptType],
        sampling_params: SamplingParams | Sequence[SamplingParams] | None = None,
        *,
        use_tqdm: bool | Callable[..., tqdm] = True,
        lora_request: Sequence[LoRARequest] | LoRARequest | None = None,
        priority: list[int] | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
    ) -> list[RequestOutput]:
```

---

### `generate` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| `prompts` | 输入提示，支持单个提示或批量提示序列（详见 `PromptType`）。 | 批量推理时，将所有 prompt 放入一个列表以自动批处理。 |
| `sampling_params` | 生成文本时的采样参数。若为 `None` 则使用默认参数。若为单个值则应用于所有 prompt；若为列表则长度需与 `prompts` 一致并逐个配对。 | `SamplingParams(temperature=0.8, top_p=0.95)` |
| `use_tqdm` | 是否显示进度条。若为 `True`，显示 tqdm 进度条；若为可调用对象（如 `functools.partial(tqdm, leave=False)`）则用于创建进度条；若为 `False` 则不显示。 | `use_tqdm=True`（默认） |
| `lora_request` | 若使用 LoRA 适配器，传入对应的 LoRA 请求对象。支持单个或列表。 | `lora_request=LoRARequest("lora_name", 1, "/path/to/lora")` |
| `priority` | 请求的优先级（整数列表）。仅在启用优先级调度策略时有效。若提供，列表长度需与 `prompts` 一致，按索引对应每个 prompt 的优先级。 | `priority=[1, 2, 1]`（高数值表示高优先级，具体取决于调度策略实现） |
| `tokenization_kwargs` | 覆盖 `tokenizer.encode` 的额外关键字参数。 | 例如：`{"add_special_tokens": False}` |
| `mm_processor_kwargs` | 覆盖多模态处理器（`processor.__call__`）的额外关键字参数。 | 用于多模态模型（如 LLaVA），可传 `{"num_crops": 4}` 等 |
| **返回值** | 返回一个 `list[RequestOutput]` 对象列表，顺序与输入 prompts 一致，每个对象包含生成的完成文本。 | 可通过 `output.outputs[0].text` 获取生成结果 |

---

```python

    def chat(
        self,
        messages: list[ChatCompletionMessageParam]
        | Sequence[list[ChatCompletionMessageParam]],
        sampling_params: SamplingParams | Sequence[SamplingParams] | None = None,
        use_tqdm: bool | Callable[..., tqdm] = True,
        lora_request: Sequence[LoRARequest] | LoRARequest | None = None,
        chat_template: str | None = None,
        chat_template_content_format: ChatTemplateContentFormatOption = "auto",
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
    ) -> list[RequestOutput]:
```
---

### 1. `chat` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| `messages` | 对话消息列表，支持单条或多条对话。每条对话是一个 `{role, content}` 字典列表，可包含多模态内容。 | `messages=[{"role":"user","content":"Hello"}]` |
| `sampling_params` | 生成文本的采样参数。若为 `None` 则使用默认参数；单个值应用于所有消息；列表则与消息逐个配对。 | `SamplingParams(temperature=0.7)` |
| `use_tqdm` | 是否显示进度条。`True` 显示；可调用对象用于自定义创建；`False` 不显示。 | 默认 `True` |
| `lora_request` | 使用的 LoRA 适配器请求。支持单个或列表。 | `lora_request=LoRARequest(...)` |
| `chat_template` | 自定义对话模板。若不指定则使用模型的默认模板。 | `chat_template="{% for message in messages %}..."` |
| `chat_template_content_format` | 消息内容渲染格式：`"string"` 或 `"openai"`（类似 OpenAI schema 的列表形式）。 | 默认 `"auto"` |
| `add_generation_prompt` | 是否在每条消息后添加生成提示模板（如 `"Assistant:"`）。 | 默认 `True` |
| `continue_final_message` | 是否继续最后一条消息（而非开始新回复）。不可与 `add_generation_prompt=True` 同时使用。 | 默认 `False` |
| `tools` | 可供模型调用的工具列表，每个工具为字典描述（类似 OpenAI function calling）。 | `[{"type":"function","function":{...}}]` |
| `chat_template_kwargs` | 传递给聊天模板的额外关键字参数。 | 例如：`{"add_special_tokens": False}` |
| `tokenization_kwargs` | 覆盖 `tokenizer.encode` 的参数。 | 同 `generate` 方法 |
| `mm_processor_kwargs` | 覆盖多模态处理器 `__call__` 的参数。 | 例如：`{"num_crops": 4}` |
| **返回值** | `list[RequestOutput]`，顺序与输入 `messages` 一致，每个对象包含生成的回复。 | 通过 `output.outputs[0].text` 获取 |

---
```python

    def sleep(self, level: int = 1, mode: PauseMode = "abort"):
        """
        Put the engine to sleep. The engine should not process any requests.
        The caller should guarantee that no requests are being processed
        during the sleep period, before `wake_up` is called.

        Args:
            level: The sleep level.
                - Level 0: Pause scheduling but continue accepting requests.
                           Requests are queued but not processed.
                - Level 1: Offload model weights to CPU, discard KV cache.
                           The content of kv cache is forgotten. Good for
                           sleeping and waking up the engine to run the same
                           model again. Please make sure there's enough CPU
                           memory to store the model weights.
                - Level 2: Discard all GPU memory (weights + KV cache).
                           Good for sleeping and waking up the engine to run
                           a different model or update the model, where
                           previous model weights are not needed. It reduces
                           CPU memory pressure.
            mode: How to handle any existing requests, can be "abort", "wait",
                or "keep".
        """
        self.llm_engine.sleep(level=level, mode=mode)

    def wake_up(self, tags: list[str] | None = None):
        """
        Wake up the engine from sleep mode. See the [sleep][vllm.LLM.sleep]
        method for more details.

        Args:
            tags: An optional list of tags to reallocate the engine memory
                for specific memory allocations. Values must be in
                `("weights", "kv_cache", "scheduling")`. If None, all memory
                is reallocated. wake_up should be called with all tags
                (or None) before the engine is used again.
                Use tags=["scheduling"] to resume from level 0 sleep.
        """
        self.llm_engine.wake_up(tags)
```
### 2. `sleep` / `wake_up` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| **`sleep(level, mode)`** |  |  |
| `level` | 睡眠级别：<br>- `0`：暂停调度但继续接收请求，请求排队不处理。<br>- `1`：将模型权重 offload 到 CPU，丢弃 KV cache。恢复后可用于同一模型。<br>- `2`：释放全部 GPU 内存（权重+KV cache），适合切换不同模型。 | `level=1` |
| `mode` | 处理现有请求的方式：`"abort"`（终止）、`"wait"`（等待完成）、`"keep"`（保持，不推荐）。 | `mode="abort"` |
| **`wake_up(tags)`** |  |  |
| `tags` | 指定重新分配的内存类型：`"weights"`、`"kv_cache"`、`"scheduling"`。若为 `None` 则全部重新分配。从级别 0 恢复时使用 `tags=["scheduling"]`。 | `tags=None`（全部恢复） |

---
```python

    def start_profile(self, profile_prefix: str | None = None) -> None:
        """Start profiling with optional custom trace prefix.

        Args:
            profile_prefix: Optional prefix for the trace file names. If provided,
                           trace files will be named as "<prefix>_dp<X>_pp<Y>_tp<Z>".
                           If not provided, default naming will be used.
        """
        self.llm_engine.start_profile(profile_prefix)

    def stop_profile(self) -> None:
        self.llm_engine.stop_profile()
```
### 3. `start_profile` / `stop_profile` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| **`start_profile(profile_prefix)`** | 开始性能分析（如 PyTorch profiler）。 |  |
| `profile_prefix` | 可选前缀，用于生成 trace 文件名：`"<prefix>_dp<X>_pp<Y>_tp<Z>"`。不提供则使用默认命名。 | `profile_prefix="my_model"` |
| **`stop_profile()`** | 停止性能分析并保存 trace 文件。 | 无参数 |

---
```python

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return self.llm_engine.reset_prefix_cache(
            reset_running_requests, reset_connector
```
### 4. `reset_prefix_cache` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| `reset_running_requests` | 是否同时重置正在运行的请求的 prefix cache。 | 默认 `False` |
| `reset_connector` | 是否重置 connector 的缓存（用于分布式 KV cache 传输）。 | 默认 `False` |
| **返回值** | `bool`，表示是否成功重置。 | 通常用于手动清空前缀缓存以释放内存或重新启用前缀匹配。 |

---

---
```python

    def collective_rpc(
        self,
        method: str | Callable[..., _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[_R]:
```
### 5. `collective_rpc` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| `method` | 要执行的 worker 方法名称，或一个可调用对象（会被序列化发送到所有 worker 执行）。若为可调用对象，需额外接受一个 `self` 参数（即 worker 对象自身）。 | `method="some_worker_method"` 或 `method=lambda self, x: self.model.xxx(x)` |
| `timeout` | 最长等待时间（秒），超时则抛出 `TimeoutError`。`None` 表示无限等待。 | `timeout=30.0` |
| `args` | 传递给 worker 方法的位置参数。 | `args=(param1, param2)` |
| `kwargs` | 传递给 worker 方法的关键字参数。 | `kwargs={"verbose": True}` |
| **返回值** | `list[_R]`，每个 worker 的执行结果列表（顺序与 worker 索引一致）。 | 可用于分布式控制或收集各 worker 状态 |

> **注意**：建议仅用于传递控制消息，数据传输应通过独立的数据平面进行。

---
```python

    def apply_model(self, func: Callable[[nn.Module], _R]) -> list[_R]:
        """
        Run a function directly on the model inside each worker,
        returning the result for each of them.

        !!! warning
            To reduce the overhead of data transfer, avoid returning large
            arrays or tensors from this method. If you must return them,
            make sure you move them to CPU first to avoid taking up additional
            VRAM!
        """
        return self.llm_engine.apply_model(func)
```
### 6. `apply_model` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| `func` | 直接在每个 worker 的模型（`nn.Module`）上执行的函数。该函数接收模型对象作为参数，返回任意类型的结果。 | `lambda model: model.config.num_layers` |
| **返回值** | `list[_R]`，每个 worker 上 `func` 的返回值列表。 | ⚠️ 避免返回大数组或张量，如需返回请先移到 CPU，以免额外占用显存。 |

---
```python

    def get_tokenizer(self) -> TokenizerLike:
        return self.llm_engine.get_tokenizer()
```
### 7. `get_tokenizer` 方法参数说明

| 参数 | 说明 | 典型使用 / 备注 |
|------|------|------------------|
| （无参数） | 返回当前 LLM 实例使用的 tokenizer 对象。 | `tokenizer = llm.get_tokenizer()` |
| **返回值** | `TokenizerLike`，即 tokenizer 实例（如 HuggingFace tokenizer）。 | 可用于手动编码/解码文本。 |

---

