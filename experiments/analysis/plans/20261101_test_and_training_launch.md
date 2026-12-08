> 已被用户更正：训练均为10%子集，全量训练安排撤回。当前执行以[更正记录](/storage/zjs/res/selection_v2/reports/10pct_training_correction_20261101.md)为准。

# 独立测试与真实训练启动记录

2026-11-01T00:20:46+08:00

## 已生效的资源设置

用户明确将磁盘余量从100GiB改为20GiB。实际后台调度器已重启并报告20GiB门；最多6张空闲RTX4090，不共享其他繁忙任务GPU，不删除其他任务文件。训练运行时额外检查保存checkpoint所需余量。

本次快照：空闲312.1GiB，忙碌GPU 8/8，本项目GPU活动任务0。已入队不等于GPU已开始计算，卡空闲后自动调度。

## 层级独立test

原dev阶段已完成1536条生成及评测，1条8192-token截断使原冻结作业失败。原记录保留。新v3方案在任何test输出前记录dev阶段修订：截断在所有指标上计0、保留固定分母，不再阻止启动test；测试确认分离的原判定仍额外要求零截断，因此不把失败视为通过。

没有修改贪心生成、8192上限、模型、prompt或干预方式；没有只重跑不利样本。原1536条dev评测逐条保留，截断按统一规则归零。test96组成对场景、8模板簇，baseline/L6/L8/L9/L18/L30共6臂、1152次生成；M固定18，D由dev选为9。全图CLIP/TreeBLEU/文字/颜色/位置等指标来自同一输出，沿用模板簇统计及多重检验。

这是dev阶段修订后冻结的实验，不称原方案零修改执行；可控合成结果不能替代自然Janus/Vinci样本验证。

[dev修订及证据](/storage/zjs/res/selection_v2/layers/template_disjoint_v3/dev_amendment.json)

[冻结测试方案](/storage/zjs/res/selection_v2/layers/template_disjoint_v3/frozen_test_protocol.json)

## 真实Full-Data LoRA参考训练

Janus使用冻结train中的701110条，Vinci使用1328840条；两来源独立从同一Qwen3-VL-8B-Instruct重置，seed42，2epochs，LoRA r16/alpha32/dropout0.05，32K完整上下文、只监督最后assistant回答、有效batch16、bf16、fused linear CE、LR1e-4、cosine、warmup0.03、AdamW beta2=0.95。保存optimizer/scheduler/RNG完整状态，最多保留2个本任务checkpoint。

直接按冻结ID读取原始Parquet/Arrow，RAM缓存受限，不额外复制图片。19条真实train记录（含各task/modality及最长记录）通过实际Swift编码检查，完整长度/监督边界/图片网格符合冻结审计；CLI参数检查通过。运行中编码或OOM失败会终止并记录，不能跳过或替换样本。

[训练数据读取验收](/storage/zjs/data/manifests/training_launch_20261101/native_loader_validation.json)

[Janus全量训练清单](/storage/zjs/data/manifests/training_launch_20261101/janus_full.json)

[Vinci全量训练清单](/storage/zjs/data/manifests/training_launch_20261101/vinci_full.json)

全量参考不使用Focus区域得分，因此其启动不依赖人工区域标注；并未把人工验收门改为true，也没有伪造独立标注。Focus/PRISM/ScalSelect等10%方法的全量评分、支持分支和最终选样ID尚未完成，不把本次全量参考冒充10%筛选训练。

## 后台任务

CPU准备300、dev修订冻结301已成功。310_train_full_reference_{janus,vinci}和320_layer_v3_test_*共8个GPU作业已入队；330评测与340统计按依赖自动接续。后台监控保留失败日志；当前环境没有主动发送聊天通知的接口。
