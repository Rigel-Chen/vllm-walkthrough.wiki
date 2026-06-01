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

