# 迁移 TIVE 和 ICONS 的选样进度

### 从 GitHub 在新机器上恢复

在迁移分支的仓库根目录运行以下命令。选择一个专门存放选样进度的目录，恢复时先退出正在写该目录的 worker。脚本使用 Python 3.11 及以上版本。原始训练数据和 Qwen 基座另行提供，启动命令见仓库首页。

```bash
git lfs pull --include='checkpoints/**'
STATE=/scratch/my-user/tive-icons-state
python3 scripts/migrate_selection_state.py restore --state-root "$STATE"
```

默认恢复 TIVE 和 ICONS 两种方法，分别写入 `$STATE/tive` 和 `$STATE/icons`。只需要单个方法时可以按目录只取对应的权重和进度：

```bash
git lfs pull --include='checkpoints/icons/**'
python3 scripts/migrate_selection_state.py restore --state-root "$STATE" --methods icons
```

每份压缩包都是独立 gzip tar。恢复脚本按照分支快照清单校验文件名、大小、SHA-256、完整性，然后逐文件原子落盘。重复运行会核验已恢复的文件，保留目标机后来算出的额外特征块。所有请求的方法都成功后，`$STATE/selection-snapshot.json` 记录本机已恢复的内容。可运行 `python3 scripts/migrate_selection_state.py verify --state-root "$STATE"` 再次校验。

以下命令用于从仍在运行的 TH4090 原实验取得**更新的进度**，或者在两台机器之间直接传输。原机任务可继续运行。

### 在 TH4090 固定一个时间点

在迁移分支的仓库根目录运行。脚本使用 Python 3.11 及以上版本。下例仅对两种方法的进度和必要元数据计算 SHA-256，在 `$INDEX` 写入快照清单。

```bash
SRC=/storage/zjs
INDEX=/tmp/tive-icons-state.json
python3 scripts/migrate_selection_state.py freeze --source-root "$SRC" --manifest "$INDEX"
```

默认输入位于 `$SRC/tive_autodl` 和 `$SRC/icons_autodl`。脚本在每种方法开始时读取对应的提交计数，按当时的计划和块数列出文件。原控制器已验证并提交的 `000000.npz` 等块才会进入快照，即使目录里已出现下一块也会等到下次导出。可以用 `--methods tive` 或 `--methods icons` 单独导出。此命令针对两份原实验的特征计算阶段。

| 随快照传输 | 对应内容 |
| --- | --- |
| 两种方法 | warm adapter 及完成记录、模型文件校验值、实验配置、目录索引、冻结样本顺序、已完成的特征块 |
| ICONS 附加工件 | 匹配后的候选池、参考样本及分组、参考特征和均值、公开数据行映射 |
| 可选共享输入 | `--include-data` 增加源机的 Vinci Arrow、修复分片、Janus Parquet 与行级审计索引。 `--include-model` 增加锁定版本的 Qwen 基座 |

来自源机器的原始数据约 140 GiB，Qwen 基座约 16.34 GiB。两种方法共享这份输入。目标机已有匹配版本时可用默认的仅状态快照，并通过运行入口指定数据和模型路径。默认白名单不包含原始输入、`native/` 缓存、临时上传、控制日志或 SSH 配置。

### 直接传输与校验

下面的例子将数据传到 SSH 配置中名为 `new-gpu` 的机器。将目标路径换成可写位置。两端需要 rsync，目标机还需要 Python 3.11 及以上版本。目标机的训练进程应等本次传输验证成功后再启动。

```bash
DEST=/scratch/my-user/tive-icons-state
python3 scripts/migrate_selection_state.py transfer \
  --source-root "$SRC" --manifest "$INDEX" --host new-gpu --dest "$DEST"
```

目标目录含 `tive/`、`icons/` 和 `selection-snapshot.json`。可选原数据放在 `data/`，基座放在 `model/`。省略 `--host new-gpu` 可在源机的本地目录生成同样的快照。成功写入的目标文件将被保留，中断时可从同一清单重试。传输程序逐文件检查目标的大小和 SHA-256，全部通过后再发布目标清单。已有目标文件如与指定清单不同，会报告具体路径。可换用空的目标目录，或先将该文件移出以便重传。

在目标机的 Git 仓库根目录随时可以复核：

```bash
python3 scripts/migrate_selection_state.py verify --state-root "$DEST"
```

### 增量跟进原训练的进度

在源机重新冻结，使用上次清单复用源文件属性一致的 SHA-256。新出现的完整特征块会加入新清单。如果上次使用了 `--include-data` 或 `--include-model`，重新生成完整清单时也加上相同选项。将验证通过的快照作为下一步 GPU 计算的起点。

```bash
NEXT=/tmp/tive-icons-state-later.json
python3 scripts/migrate_selection_state.py freeze \
  --source-root "$SRC" --reuse "$INDEX" --manifest "$NEXT"
python3 scripts/migrate_selection_state.py transfer \
  --source-root "$SRC" --manifest "$NEXT" --host new-gpu --dest "$DEST"
```
