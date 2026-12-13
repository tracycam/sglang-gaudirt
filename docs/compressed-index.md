# 压缩注意力的索引与平台边界

## 执行契约

单个请求的逻辑位置、缓存槽位和候选块内列号是三个不同坐标。若先对完整序列打分再筛块，每个消费层都会读全部索引 K。若按物理槽位排序，分页重排会改变输出顺序。

[压缩后端](../sglang_gaudirt/compressed_attention.py) 在发布层从请求页表读 int32 槽位，压缩率 1 和 2 分别使用原位置和隔列读取后右移一位。按块筛选后发布槽位、有效性掩码和逻辑位置。同批、同压缩率的消费层只读这些槽位，保留发布顺序用于分数并列时的选择，再按逻辑位置重排选中项。有效项不足时以 -1 补齐。128K 时 2048 个 8-token 块最多覆盖 16384 个位置，128 维 BF16 K 的有效读取从每消费层每请求 32 MiB 降到至多 4 MiB。索引池中每项的字节数必须与 BF16 存储一致。

上游解码元数据构造读取 max_kv_len。修改旧版捕获字段不能改变页表宽度。只有捕获解码图时才在创建页表的位置应用容量限制，普通执行保持完整容量。[图准入](../sglang_gaudirt/graph_runner.py) 统一使用调度器给出的主机长度或可靠上界。不能证明容纳请求时拒绝回放。部分覆盖的压缩后端请求调度器提供长度镜像。默认图长 2048，可在捕获前设置 SGLANG_GAUDI_GRAPH_KV_BUCKET_LEN。测试的 128K 子图单独捕获，不代表默认服务图命中。

## 上游接口

本次验证使用 SGLang `01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271`、GaudiRT `244225b`、torch-gaudirt `e252953`。上游已根据 OOT 平台注册 PrivateUse1、读取 Triton 能力和选择图后端。重复注册会访问已删除的符号。应使用平台声明和统一的模型配置。分页索引仍需要 SGLANG_FP8_PAGED_MQA_LOGITS_TORCH，否则元数据构造会导入 DeepGEMM。路由只接受完整 logits、非分组、静态偏置且无专家重映射或融合共享槽。额外路由输入不能被丢弃。填充行应输出 -1 和零权重。

该快照能完成真实配置解析和平台初始化，但未完成 V4.1 服务接入。上游 attention_registry.py 的 create_dsv4_backend 在非 HIP/NPU 分支直接选择 CUDA 后端，kv_cache_configurator.py 的 _build_dsv4_kv_pool 直接选择内置池，模型内部 get_mhc_ops 不读取插件实现。EngramConfig 的 CPU 放置只决定表的位置，layers/engram.py 的 _HostTable 仍直接调用 cudaHostRegister。需要支持对应平台扩展点的 SGLang 才能经由服务使用这些实现。不要把当前配置作为可部署整模版本。

## 核验

[设备回归](../tests/test_decode_index.py) 使用真实 BF16 索引池，覆盖动态长度回放、发布与消费、填充行、路由缩放和页表范围。Gaudi2 单卡测试 16 项通过。128K 单请求用检查点第 20 和 24 层权重、embedding 构造输入并预计算投影。在相同新运行时上，旧插件打分路径和新实现的发布加消费图按 ABBA 回放，分别为 11.698、1.310、1.310、11.697 ms。两组各 512 个槽位一致。未计入投影、模型其余层、跨卡通信、排队和主机表访问。

仓外 weighted2.log 的 SHA256 为 `2458b544672c83a23dcffb7a34a81c73a2d21beb7139174da0bbe45ca67bd2df`。插件回归 ptests.log 的 SHA256 为 `3c85ec40a1eb4d8482641b6ea9e041aa0bb0ccd542b12e972b2390a922afdc71`。
