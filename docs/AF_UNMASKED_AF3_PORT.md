# AF_unmasked 移植到 AlphaFold 3

实验工作树为 `/home/ikarus/hpc/folding/af3-assembly-templates`，分支为
`exp/af3-assembly-templates`。AF3 基线固定在
`8fc14fc2d3032396a8473f19761455b120073f52`，参考的本地 AF_unmasked 补丁快照为
`0bab9d1`。实验通过独立适配器接入现有 AF3 launcher，复用基线权重和推理入口。

## 模板几何如何进入模型

AF3 模板嵌入原先只允许同链残基对读取模板几何。对于来自同一个实验装配或同一次受体预测的模板，
各受体链的坐标共享参考系，可以构成有意义的跨链伪 Cβ 距离及骨架局部方向。
移植为指定的装配槽开放登记的受体链对，保留基线的模板原子和骨架有效性检查。
缺失坐标继续由原有掩码处理。可变伙伴和背景组分不进入模板坐标，
模型后续仍可更新这些链与受体之间的 pair 表示。

CDK4 试验的输入链 A 是 Cyclin D1，B 是 CDK4，C 是 p27 或 p21。
链内和跨链对照使用相同的受体坐标、链映射、槽顺序和 MSA。跨链策略只为
配准的装配槽开放 A–B 和 B–A。独立单链槽仍采用链内掩码。

## 代码路径与数据流

1. [prepare_af3_assembly_templates.py](../scripts/prepare_af3_assembly_templates.py)
   从指定装配导出受体单链 mmCIF，保留父装配的坐标系，写入链映射、残基映射和模板摘要。
2. [assembly_templates.py](../src/alphafold3/model/assembly_templates.py) 读取
   `af3.assembly_template_policy/v1`。策略列出固定链、可变链、槽来源、
   `templates_by_chain`、`query_to_template` 和授权链对。策略校验与推理输入中的链身份分别核对。
3. 特征准备先按实际链拷贝计算链局部模板行，再散射到完整 token 轴并按槽合成装配行。
   独立链缓存避免相同序列的不同拷贝复用坐标，保留 AF3 的 entity 标识和 MSA 语义。
4. [assembly_template_masks.py](../src/alphafold3/model/assembly_template_masks.py)
   为每槽构造二维掩码。模板扫描将各槽的掩码与相应模板行一起交给嵌入代码。
   模板平均、Haiku 模块名及参数形状沿用基线。
5. 本地通过 [run_af3_assembly_adapter.py](../scripts/run_af3_assembly_adapter.py)
   接入现有 launcher 的 `--run-alphafold`。实验参数 `--af_unmask_spec` 放在 launcher 的
   `--` 之后。集群用 [专用适配器](../scripts/run_af3_assembly_cluster_adapter.py)
   从隔离目录加载固定基线和经校验的部署快照，在 absl 注册表中注册参数，并在进入基线
   `main` 前安装策略。无模板基线直接使用基线入口。

工作树中的模型源码和部署快照有独立路径。变更后应核对部署清单中实际引用的文件及哈希，
并重新执行部署预检。[策略格式](AF3_ASSEMBLY_TEMPLATE_POLICY.md) ·
[集群打包与预检](AF3_ASSEMBLY_CLUSTER_DEPLOYMENT.md)

## 复核与实验状态

CPU 验证对模板坐标张量施加刚体变换。单独移动一条受体链时，链内特征变化约
`1.6e-6`，跨链特征出现明显变化。共同移动整个装配时，变化约 `1.6e-6`。
测试还检查了跨槽隔离和未嵌入前的对照张量一致性。另有原生运行时导入预检，
以及真实受体 donor 的 mmCIF 导出与坐标一致性校验。
[CPU 验证记录](AF3_ASSEMBLY_TEMPLATE_TEST_REPORT.md)

数据和作业记录位于 `/home/ikarus/hpc/folding/data/af3_assembly_templates`。
`run/cdk4-server-msa` 包含计划、SQLite 台账、模型和分数。`manifest` 包含集群摘要和输入来源。
正式无模板基线都使用种子 1、5 个 diffusion 样本、10 次 recycle 和 768-token 桶。
6P8E、6P8H 的端到端时间分别为 121.787 和 121.302 秒，首位模型的伙伴界面平均 DockQ
分别为 0.7899 和 0.8375。所有 10 个样本均已有 DockQ 2.1.3 评分。

6P8E 链内重试编号为 `c2ffc087-10db-46ee-a9dc-9f66e8b3947d`。
最后一次确认时它已启动，终态需通过项目 MCP 查询。GPU 上的链内与跨链配对、
共享受体预测、其他 donor、混合槽位及低 recycle 消融仍待验收。
本次文档提交未重查集群。实验输入、预测归档及原生运行时仍保存在工作区，
复现部署所需的路径和步骤见集群打包文档。
