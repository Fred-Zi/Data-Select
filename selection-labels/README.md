# 已筛选样本标签

每行表示该样本在对应实验中的入选标签为 1。需要 0/1 全表时，请在该实验冻结的候选池内按样本坐标左连接，并将未匹配项标为 0。池外样本记为 NA。比较两个方法的选样交集时，使用 **数据集仓库、版本、公开分片、从 0 开始的行号** 四项匹配；各实验的 record_key 编码规则有差异。

| 目录 | 标签文件 | 如何定位原样本 |
|---|---|---|
| main/ | VinciCoder 的 Visible-Focus Top、Bottom 和 Random 10%；JanusCode 的 Random 10% | 数据集见 metadata.json，public_shard 和 public_row_0 为公开坐标，另有历史实验 ID |
| prism/ | JanusCode、VinciCoder 的 PRISM 10%、20%、30%、40%，各一份 | source、shard、row_index；selection_rank 从 1 开始 |
| baselines/ | DataTailor、Self-Filter、COINCIDE 各一份；ScalSelect 按数据源拆成两份 | source、shard、row_index；janus 与 vinci 的仓库及 revision 在该目录 metadata.json 中 |

TSV 文件均用 gzip 压缩，第一行是列名。各子目录的 metadata.json 记录数据版本、数量、原始清单标识及校验值。SHA256SUMS 覆盖本包内的清单、说明和元数据。在解压后的 selection-labels 目录执行以下命令即可校验并查看 DataTailor 的前几行。

```sh
sha256sum -c SHA256SUMS
gzip -dc baselines/datatailor.tsv.gz | head -n 4
```
