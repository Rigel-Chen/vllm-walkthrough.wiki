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

### 表格2：次常用但值得了解的参数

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