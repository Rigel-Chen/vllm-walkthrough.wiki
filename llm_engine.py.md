# `LLMEngine` 类 Wiki 介绍（分模块版）
> **说明**：vLLM 核心推理引擎，负责请求接收、调度、推理执行和结果输出。为向后兼容保留的顶层接口，核心逻辑委托给 `EngineCore` 执行。

---

## 一、初始化与核心属性
```python
class LLMEngine:
    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        aggregate_engine_logging: bool = False,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        multiprocess_mode: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.observability_config = vllm_config.observability_config
        
        if self.observability_config.otlp_traces_endpoint:
            init_tracer("vllm.llm_engine", self.observability_config.otlp_traces_endpoint)

        self.log_stats = log_stats
        self.dp_group = self._init_dp_group(vllm_config.parallel_config, multiprocess_mode)
        self.should_execute_dummy_batch = False

        self.renderer = renderer_from_config(self.vllm_config)
        self.input_processor = InputProcessor(self.vllm_config, self.renderer)
        self.output_processor = OutputProcessor(
            self.renderer.tokenizer,
            log_stats=self.log_stats,
            stream_interval=self.vllm_config.scheduler_config.stream_interval,
            tracing_enabled=self.observability_config.otlp_traces_endpoint is not None,
        )

        self.engine_core = EngineCoreClient.make_client(
            multiprocess_mode=multiprocess_mode,
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=self.log_stats,
        )

        self.logger_manager = StatLoggerManager(...) if self.log_stats else None
        self.reset_mm_cache()
```

### 类属性说明
| 属性 | 类型 | 说明 |
|------|------|------|
| `vllm_config` | `VllmConfig` | 完整的 vLLM 配置对象，包含模型、调度、并行等所有配置 |
| `model_config` | `ModelConfig` | 模型配置，包含模型类型、参数、tokenizer 信息等 |
| `observability_config` | `ObservabilityConfig` | 可观测性配置，包含链路追踪、指标收集等 |
| `log_stats` | `bool` | 是否启用统计日志记录 |
| `dp_group` | `ProcessGroup` \| `None` | 数据并行进程组，仅在数据并行模式下存在 |
| `should_execute_dummy_batch` | `bool` | 是否需要执行空批次（数据并行同步用） |
| `renderer` | `Renderer` | 输入渲染器，负责将原始 prompt 转换为模型输入 |
| `input_processor` | `InputProcessor` | 输入处理器，将用户输入转换为 `EngineCoreRequest` |
| `output_processor` | `OutputProcessor` | 输出处理器，将 `EngineCoreOutput` 转换为用户可读的结果 |
| `engine_core` | `EngineCoreClient` | 引擎核心客户端，实际执行推理调度的组件 |
| `logger_manager` | `StatLoggerManager` \| `None` | 统计日志管理器，仅在 `log_stats=True` 时存在 |

---

## 二、工厂方法（实例创建）
```python
    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        disable_log_stats: bool = False,
    ) -> "LLMEngine":
        return cls(
            vllm_config=vllm_config,
            executor_class=Executor.get_class(vllm_config),
            log_stats=(not disable_log_stats),
            usage_context=usage_context,
            stat_loggers=stat_loggers,
            multiprocess_mode=envs.VLLM_ENABLE_V1_MULTIPROCESSING,
        )

    @classmethod
    def from_engine_args(
        cls,
        engine_args: EngineArgs,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        enable_multiprocessing: bool = False,
    ) -> "LLMEngine":
        vllm_config = engine_args.create_engine_config(usage_context)
        executor_class = Executor.get_class(vllm_config)
        
        if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
            enable_multiprocessing = True

        return cls(
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=not engine_args.disable_log_stats,
            usage_context=usage_context,
            stat_loggers=stat_loggers,
            multiprocess_mode=enable_multiprocessing,
        )
```

### 方法功能说明
| 方法名 | 功能 | 适用场景 |
|--------|------|----------|
| `from_vllm_config(vllm_config, ...)` | 从已构造的 `VllmConfig` 对象创建引擎 | 编程式配置引擎，适合自定义配置场景 |
| `from_engine_args(engine_args, ...)` | 从命令行参数对象 `EngineArgs` 创建引擎 | 兼容命令行启动方式，快速部署 |

---

## 三、请求生命周期管理
```python
    def get_num_unfinished_requests(self) -> int:
        return self.output_processor.get_num_unfinished_requests()

    def has_unfinished_requests(self) -> bool:
        has_unfinished = self.output_processor.has_unfinished_requests()
        if self.dp_group is None:
            return has_unfinished or self.engine_core.dp_engines_running()
        return self.has_unfinished_requests_dp(has_unfinished)

    def abort_request(self, request_ids: list[str], internal: bool = False) -> None:
        request_ids = self.output_processor.abort_requests(request_ids, internal)
        self.engine_core.abort_requests(request_ids)

    def add_request(
        self,
        request_id: str,
        prompt: EngineCoreRequest | PromptType | EngineInput,
        params: SamplingParams | PoolingParams,
        arrival_time: float | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        prompt_text: str | None = None,
    ) -> str:
        if not isinstance(request_id, str):
            raise TypeError(f"request_id must be a string, got {type(request_id)}")

        if isinstance(prompt, EngineCoreRequest):
            request = prompt
        else:
            request = self.input_processor.process_inputs(
                request_id, prompt, params,
                supported_tasks=self.get_supported_tasks(),
                arrival_time=arrival_time,
                lora_request=lora_request,
                tokenization_kwargs=tokenization_kwargs,
                trace_headers=trace_headers,
                priority=priority,
            )

        self.input_processor.assign_request_id(request)
        req_id = request.request_id
        params = request.params
        n = params.n if isinstance(params, SamplingParams) else 1

        if n == 1:
            self.output_processor.add_request(request, prompt_text, None, 0)
            self.engine_core.add_request(request)
            return req_id

        # 处理 n>1 的情况（生成多个结果）
        parent_req = ParentRequest(request)
        for idx in range(n):
            request_id, child_params = parent_req.get_child_info(idx)
            child_request = request if idx == n - 1 else copy(request)
            child_request.request_id = request_id
            child_request.sampling_params = child_params
            
            self.output_processor.add_request(child_request, prompt_text, parent_req, idx)
            self.engine_core.add_request(child_request)

        return req_id
```

### 方法功能说明
| 方法名 | 功能 | 返回值 / 备注 |
|--------|------|---------------|
| `get_num_unfinished_requests()` | 获取当前未完成的请求总数 | `int` |
| `has_unfinished_requests()` | 判断是否有未完成的请求 | `bool`，数据并行模式下会聚合所有节点状态 |
| `abort_request(request_ids, internal=False)` | 中止指定 ID 的请求 | 无；`internal=True` 表示内部中止，不触发用户回调 |
| `add_request(...)` | 添加一个新的推理请求 | `str`：实际使用的请求 ID（可能与输入不同） |

### `add_request` 核心参数说明
| 参数名 | 类型 | 说明 |
|--------|------|------|
| `request_id` | `str` | 请求唯一标识 |
| `prompt` | `EngineCoreRequest` \| `PromptType` \| `EngineInput` | 输入内容，支持字符串、token 列表、多模态输入等 |
| `params` | `SamplingParams` \| `PoolingParams` | 采样参数或池化参数，决定推理行为 |
| `lora_request` | `LoRARequest` \| `None` | LoRA 适配器请求，用于动态加载 LoRA |
| `priority` | `int` | 请求优先级，数值越小优先级越高 |

---

## 四、核心推理步骤
```python
    def step(self) -> list[RequestOutput | PoolingRequestOutput]:
        if self.should_execute_dummy_batch:
            self.should_execute_dummy_batch = False
            self.engine_core.execute_dummy_batch()
            return []

        # 1. 从 EngineCore 获取推理输出
        outputs = self.engine_core.get_output()

        # 2. 处理输出，转换为用户可读格式
        iteration_stats = IterationStats() if self.log_stats else None
        processed_outputs = self.output_processor.process_outputs(
            outputs.outputs,
            engine_core_timestamp=outputs.timestamp,
            iteration_stats=iteration_stats,
        )
        self.output_processor.update_scheduler_stats(outputs.scheduler_stats)

        # 3. 中止因停止字符串触发完成的请求
        self.engine_core.abort_requests(processed_outputs.reqs_to_abort)

        # 4. 记录统计信息
        if self.logger_manager and outputs.scheduler_stats and len(outputs.outputs) > 0:
            self.logger_manager.record(
                scheduler_stats=outputs.scheduler_stats,
                iteration_stats=iteration_stats,
                mm_cache_stats=self.renderer.stat_mm_cache(),
            )
            self.do_log_stats_with_interval()

        return processed_outputs.request_outputs
```

### 方法功能说明
| 方法名 | 功能 | 返回值 |
|--------|------|--------|
| `step()` | 执行一次推理步骤，处理一个批次的请求 | `list[RequestOutput \| PoolingRequestOutput]`：本次步骤完成的请求结果 |

### 执行流程说明
1. **空批次处理**：数据并行同步时执行空批次，保证所有节点步调一致
2. **获取输出**：从 `EngineCore` 拉取本次推理的原始输出
3. **输出处理**：将原始输出转换为用户可读格式，包含 detokenization、停止条件判断等
4. **请求中止**：自动中止因遇到停止字符串而完成的请求
5. **统计记录**：记录调度和推理性能指标，按间隔输出日志

---

## 五、缓存与资源管理
```python
    def reset_mm_cache(self):
        self.renderer.clear_mm_cache()
        self.engine_core.reset_mm_cache()

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        return self.engine_core.reset_prefix_cache(reset_running_requests, reset_connector)

    def reset_encoder_cache(self) -> None:
        self.engine_core.reset_encoder_cache()

    def sleep(self, level: int = 1, mode: PauseMode = "abort"):
        if level >= 1:
            self.renderer.clear_mm_cache()
        self.engine_core.sleep(level, mode)
        if self.logger_manager:
            self.logger_manager.record_sleep_state(1, level)

    def wake_up(self, tags: list[str] | None = None):
        self.engine_core.wake_up(tags)
        if self.logger_manager:
            self.logger_manager.record_sleep_state(0, 0)

    def is_sleeping(self) -> bool:
        return self.engine_core.is_sleeping()
```

### 方法功能说明
| 方法名 | 功能 | 返回值 / 备注 |
|--------|------|---------------|
| `reset_mm_cache()` | 清空多模态缓存（如图像特征缓存） | 无 |
| `reset_prefix_cache(reset_running_requests=False, reset_connector=False)` | 重置 KV 前缀缓存 | `bool`：是否重置成功；用于模型权重更新后 |
| `reset_encoder_cache()` | 重置编码器缓存（仅编码器-解码器模型有效） | 无 |
| `sleep(level=1, mode="abort")` | 让引擎进入休眠状态，释放资源 | 无；`level` 控制释放程度，`mode` 控制未完成请求处理方式 |
| `wake_up(tags=None)` | 唤醒休眠的引擎 | 无 |
| `is_sleeping()` | 判断引擎是否处于休眠状态 | `bool` |

---

## 六、LoRA 适配器管理
```python
    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.engine_core.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.engine_core.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.engine_core.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.engine_core.pin_lora(lora_id)
```

### 方法功能说明
| 方法名 | 功能 | 返回值 / 备注 |
|--------|------|---------------|
| `add_lora(lora_request)` | 加载一个新的 LoRA 适配器 | `bool`：是否加载成功 |
| `remove_lora(lora_id)` | 卸载指定 ID 的 LoRA 适配器 | `bool`：是否卸载成功 |
| `list_loras()` | 列出所有已加载的 LoRA 适配器 ID | `set[int]` |
| `pin_lora(lora_id)` | 固定指定 LoRA 适配器，防止被自动驱逐 | `bool`：是否固定成功 |

---

## 七、工具与调试方法
```python
    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        if not hasattr(self, "_supported_tasks"):
            self._supported_tasks = self.engine_core.get_supported_tasks()
        return self._supported_tasks

    def start_profile(self, profile_prefix: str | None = None):
        self.engine_core.profile(True, profile_prefix)

    def stop_profile(self):
        self.engine_core.profile(False)

    def get_metrics(self) -> list[Metric]:
        assert self.log_stats, "Stat logging disabled"
        return get_metrics_snapshot()

    @property
    def tokenizer(self) -> TokenizerLike | None:
        return self.renderer.tokenizer

    def get_tokenizer(self) -> TokenizerLike:
        return self.renderer.get_tokenizer()

    def do_log_stats(self) -> None:
        if self.logger_manager:
            self.logger_manager.log()

    def collective_rpc(
        self,
        method: str | Callable[[WorkerBase], _R],
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ) -> list[_R]:
        return self.engine_core.collective_rpc(method, timeout, args, kwargs)

    def apply_model(self, func: Callable[[nn.Module], _R]) -> list[_R]:
        return self.collective_rpc("apply_model", args=(func,))
```

### 方法功能说明
| 方法名 | 功能 | 返回值 / 备注 |
|--------|------|---------------|
| `get_supported_tasks()` | 获取模型支持的任务类型 | `tuple[SupportedTask, ...]`，如文本生成、池化等 |
| `start_profile(profile_prefix=None)` | 启动性能分析 | 无；`profile_prefix` 指定性能文件前缀 |
| `stop_profile()` | 停止性能分析 | 无 |
| `get_metrics()` | 获取当前指标快照 | `list[Metric]`；需启用 `log_stats` |
| `tokenizer` (property) | 获取 tokenizer 实例 | `TokenizerLike` \| `None` |
| `get_tokenizer()` | 获取 tokenizer 实例（确保非空） | `TokenizerLike` |
| `do_log_stats()` | 立即输出统计日志 | 无 |
| `collective_rpc(method, timeout=None, args=(), kwargs=None)` | 在所有 worker 上执行远程调用 | `list[_R]`：每个 worker 的返回结果 |
| `apply_model(func)` | 在所有 worker 的模型上执行函数 | `list[_R]`：每个 worker 的返回结果 |

---

## 核心设计要点
1. **分层架构**：顶层 `LLMEngine` 提供稳定接口，核心逻辑委托给 `EngineCore`，便于版本迭代和向后兼容
2. **输入输出分离**：通过 `InputProcessor` 和 `OutputProcessor` 隔离用户输入输出与核心推理逻辑
3. **多进程支持**：支持单进程和多进程模式，多进程模式下 `EngineCore` 运行在独立进程中
4. **数据并行支持**：内置数据并行逻辑，自动处理多节点同步
5. **可观测性**：集成链路追踪、指标收集和统计日志，便于监控和调试
6. **动态资源管理**：支持休眠/唤醒、缓存重置、LoRA 动态加载卸载，优化资源利用率
