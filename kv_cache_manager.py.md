```python
class KVCacheBlocks:
    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances."""
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
    ) -> tuple[list[int], ...] | None:
        """
        Converts the KVCacheBlocks instance to block_ids.

        Returns:
            tuple[list[int], ...]: A tuple of lists where:
                - the outer tuple corresponds to KV cache groups
                - each inner list contains the block_ids of the blocks in that
                  group
        """
        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        return tuple([blk.block_id for blk in group] for group in self.blocks)

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        # Skip padding blocks.
        return [
            [
                block.block_id
                for block in group
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def new_empty(self) -> "KVCacheBlocks":
        """
        Creates a new KVCacheBlocks instance with no blocks.
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))
```
---

### `KVCacheBlocks` 类方法功能说明

| 方法名 | 功能 | 返回值 / 备注 |
|--------|----------|----------------|
| `__add__(other)` | 将两个 `KVCacheBlocks` 实例的 block 列表按组拼接，返回新的 `KVCacheBlocks` 对象。 | 新实例，其 `blocks` 为每组对应拼接后的结果。 |
| `get_block_ids(allow_none=False)` | 将 `KVCacheBlocks` 转换为 block_id 元组。外元组对应 KV cache 组，内列表包含该组所有 block 的 ID。若 `allow_none=True` 且所有组均为空，则返回 `None`。 | `tuple[list[int], ...]` 或 `None`。 |
| `get_unhashed_block_ids()` | 获取**未哈希**的 block 的 ID 列表（仅支持单个 KV cache 组）。 | `list[int]`，其中每个 ID 对应的 block 的 `block_hash` 为 `None`。 |
| `get_unhashed_block_ids_all_groups()` | 获取所有组中未哈希的 block 的 ID 列表（二维列表，跳过 padding 空块）。 | `list[list[int]]`，外层按组索引，内层为未哈希且非空块的 ID。 |
| `new_empty()` | 创建一个不含任何 block 的空 `KVCacheBlocks` 实例（每组都为空元组）。 | `KVCacheBlocks`，结构与原实例组数相同，但每组均为空。 |

---

### 类属性说明

| 属性 | 类型 | 说明 |
|------|------|------|
| `blocks` | `tuple[Sequence[KVCacheBlock], ...]` | 核心数据结构。`blocks[i][j]` 表示第 `i` 个 KV cache 组中的第 `j` 个 token block。每个元素为 `KVCacheBlock` 对象（或空元组）。 |

---

# `KVCacheManager` 类功能说明

## 一、初始化与核心属性
```python
class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        hash_block_size: int,
        max_num_batched_tokens: int | None = None,
        enable_caching: bool = True,
        use_eagle: bool = False,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ) -> None:
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max_model_len

        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None
        self.coordinator = get_kv_cache_coordinator(...)
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        self.kv_cache_config = kv_cache_config
        self.kv_cache_event_metadata = tuple(...)
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )
```

### 类属性说明
| 属性 | 类型 | 说明 |
|------|------|------|
| `max_model_len` | `int` | 模型支持的最大序列长度 |
| `enable_caching` | `bool` | 全局前缀缓存开关 |
| `use_eagle` | `bool` | 是否启用 Eagle 推测解码 |
| `log_stats` | `bool` | 是否记录前缀缓存统计指标 |
| `metrics_collector` | `KVCacheMetricsCollector` \| `None` | 外部指标收集器，用于监控系统集成 |
| `prefix_cache_stats` | `PrefixCacheStats` \| `None` | 前缀缓存运行时统计，仅 `log_stats=True` 时有效 |
| `coordinator` | `KVCacheCoordinator` | 核心协调器，所有缓存操作的实际执行者 |
| `num_kv_cache_groups` | `int` | KV 缓存组数量，对应模型不同层的缓存配置 |
| `block_pool` | `BlockPool` | 物理块池，管理所有 GPU 内存中的 KV 块 |
| `kv_cache_config` | `KVCacheConfig` | 完整的 KV 缓存配置对象 |
| `kv_cache_event_metadata` | `tuple[tuple[str, int], ...]` | 每个缓存组的元数据（类型+滑动窗口大小），用于事件注解 |
| `empty_kv_cache_blocks` | `KVCacheBlocks` | 预构造的空缓存实例，全局复用避免 GC 开销 |

---

## 二、缓存状态查询与统计
```python
    @property
    def usage(self) -> float:
        return self.block_pool.get_usage()

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0

        max_cache_hit_length = request.num_tokens - 1
        computed_blocks, num_hits = self.coordinator.find_longest_cache_hit(
            request.block_hashes, max_cache_hit_length
        )

        if self.log_stats:
            self.prefix_cache_stats.record(...)

        return self.create_kv_cache_blocks(computed_blocks), num_hits
```

### 方法功能说明
| 方法名 | 功能 | 返回值 / 备注 |
|--------|------|---------------|
| `usage` (property) | 获取当前 KV 缓存整体使用率 | `float`，范围 0.0（完全空闲）~ 1.0（完全占满） |
| `make_prefix_cache_stats()` | 获取并重置前缀缓存统计信息 | `PrefixCacheStats` 包含命中数、命中率等；日志关闭时返回 `None` |
| `get_computed_blocks(request)` | 查找请求的最长前缀缓存命中 | 返回 `(缓存块实例, 命中token数)`；无命中时返回 `(空实例, 0)` |

---

## 三、核心：缓存槽位分配
```python
    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
    ) -> KVCacheBlocks | None:
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(...)

        new_computed_block_list = (
            new_computed_blocks.blocks if new_computed_blocks 
            else self.empty_kv_cache_blocks.blocks
        )

        num_local_computed = request.num_computed_tokens + num_new_computed_tokens
        total_computed = min(num_local_computed + num_external_computed_tokens, self.max_model_len)

        if full_sequence_must_fit:
            if self.coordinator.get_num_blocks_to_allocate(...) > self.block_pool.get_num_free_blocks():
                return None

        num_tokens_need_slot = min(
            total_computed + num_new_tokens + num_lookahead_tokens,
            self.max_model_len
        )

        self.coordinator.remove_skipped_blocks(request.request_id, total_computed)

        if self.coordinator.get_num_blocks_to_allocate(...) > self.block_pool.get_num_free_blocks():
            return None

        if new_computed_block_list or num_external_computed_tokens > 0:
            self.coordinator.allocate_new_computed_blocks(...)

        new_blocks = self.coordinator.allocate_new_blocks(...)

        if not self.enable_caching or delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        num_tokens_to_cache = min(total_computed + num_new_tokens, request.num_tokens)
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        return self.create_kv_cache_blocks(new_blocks)
```

### 方法参数与返回值说明
| 参数名 | 类型 | 说明 |
|--------|------|------|
| `request` | `Request` | 待分配缓存的请求对象 |
| `num_new_tokens` | `int` | 需要计算的新 token 数量 |
| `num_new_computed_tokens` | `int` | 本次前缀缓存命中的 token 数量 |
| `new_computed_blocks` | `KVCacheBlocks` \| `None` | 本次命中的缓存块实例 |
| `num_lookahead_tokens` | `int` | 推测解码需要预分配的 token 数量 |
| `num_external_computed_tokens` | `int` | 外部连接器缓存的 token 数量 |
| `delay_cache_blocks` | `bool` | 是否延迟缓存（用于分布式 KV 传输场景） |
| `num_encoder_tokens` | `int` | 编码器-解码器模型中编码器的 token 数量 |
| `full_sequence_must_fit` | `bool` | 准入控制开关：仅当完整序列能放入缓存时才分配 |

| 返回值 | 说明 |
|--------|------|
| `KVCacheBlocks` | 新分配的缓存块实例 |
| `None` | 缓存空间不足，分配失败 |

---

## 四、块获取与创建
```python
    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        return self.get_blocks(request_id).get_block_ids()

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks
```

### 方法功能说明
| 方法名 | 功能 | 返回值 |
|--------|------|--------|
| `get_blocks(request_id)` | 获取指定请求的完整 KV 缓存块 | `KVCacheBlocks` 实例 |
| `get_block_ids(request_id)` | 获取指定请求的缓存块 ID 元组 | 格式同 `KVCacheBlocks.get_block_ids()` |
| `create_kv_cache_blocks(blocks)` | 安全创建 KVCacheBlocks 实例 | 空输入返回全局复用的 `empty_kv_cache_blocks` |

---

## 五、块释放与维护
```python
    def free(self, request: Request) -> None:
        self.coordinator.free(request.request_id)

    def remove_skipped_blocks(
        self, request_id: str, total_computed_tokens: int
    ) -> None:
        self.coordinator.remove_skipped_blocks(request_id, total_computed_tokens)

    def evict_blocks(self, block_ids: set[int]) -> None:
        self.block_pool.evict_blocks(block_ids)

    def new_step_starts(self) -> None:
        self.coordinator.new_step_starts()
```

### 方法功能说明
| 方法名 | 功能 | 备注 |
|--------|------|------|
| `free(request)` | 释放请求占用的所有缓存块 | 按逆序释放，优先回收尾部块 |
| `remove_skipped_blocks(request_id, total_computed_tokens)` | 移除不再需要的块（如滑动窗口外的块） | 分配前调用可增加可用空间 |
| `evict_blocks(block_ids)` | 强制驱逐前缀缓存中的指定块 | 用于手动管理缓存内容 |
| `new_step_starts()` | 新推理步骤开始时的钩子函数 | 执行协调器的步骤初始化逻辑 |

---

## 六、前缀缓存管理
```python
    def reset_prefix_cache(self) -> bool:
        if not self.block_pool.reset_prefix_cache():
            return False
        if self.log_stats:
            self.prefix_cache_stats.reset = True
        return True

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)
```

### 方法功能说明
| 方法名 | 功能 | 返回值 / 备注 |
|--------|------|---------------|
| `reset_prefix_cache()` | 完全清空前缀缓存 | `bool`：是否重置成功；用于权重更新后或基准测试 |
| `get_num_common_prefix_blocks(running_request_id)` | 计算所有运行中请求共享的公共前缀块数 | `list[int]`，每个元素对应一个缓存组的公共块数 |
| `cache_blocks(request, num_computed_tokens)` | 将请求的已计算块加入前缀缓存 | 仅在 `enable_caching=True` 时生效 |

---

## 七、事件与工具方法
```python
    def take_events(self) -> list[KVCacheEvent]:
        events = self.block_pool.take_events()
        for event in events:
            if isinstance(event, BlockStored) and event.group_idx is not None:
                kind, sw = self.kv_cache_event_metadata[event.group_idx]
                event.kv_cache_spec_kind = kind
                event.kv_cache_spec_sliding_window = sw
        return events

    def take_new_block_ids(self) -> list[int]:
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            ids.extend(mgr.take_new_block_ids())
        return ids
```

### 方法功能说明
| 方法名 | 功能 | 返回值 |
|--------|------|--------|
| `take_events()` | 获取并清空块池中的所有 KV 缓存事件 | `list[KVCacheEvent]`，事件已添加缓存组元数据 |
| `take_new_block_ids()` | 获取并清空需要清零的新分配块 ID 列表 | `list[int]`，用于 GPU 内存初始化 |

---

## 核心设计要点
1. **分层架构**：对外提供简洁接口，核心逻辑委托给 `KVCacheCoordinator` 和 `BlockPool`
2. **性能优先**：全局复用空缓存实例，避免频繁对象创建的 GC 开销
3. **内存高效**：自动回收滑动窗口外的块，支持强制驱逐和完整重置
4. **可观测性**：内置统计指标和事件系统，便于监控和调试
5. **扩展性**：支持多缓存组、推测解码、分布式 KV 传输等高级特性

