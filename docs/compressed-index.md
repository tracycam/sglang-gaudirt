# 压缩注意力的索引与平台边界

## 执行契约

单个请求的逻辑位置、缓存槽位和候选块内列号是三个不同坐标。若先对完整序列打分再筛块，每个消费层都会读全部索引 K。若按物理槽位排序，分页重排会改变输出顺序。

[压缩后端](../sglang_gaudirt/compressed_attention.py) 在发布层从请求页表读 int32 槽位，压缩率 1 和 2 分别使用原位置和隔列读取后右移一位。按块筛选后发布槽位、有效性掩码和逻辑位置。同批、同压缩率的消费层只读这些槽位，保留发布顺序用于分数并列时的选择，再按逻辑位置重排选中项。有效项不足时以 -1 补齐。128K 时 2048 个 8-token 块最多覆盖 16384 个位置，128 维 BF16 K 的有效读取从每消费层每请求 32 MiB 降到至多 4 MiB。索引池中每项的字节数必须与 BF16 存储一致。

SGLang 1.0.0 的解码元数据使用 MAX_SEQ_LEN_FOR_CAPTURE。设备录图状态不覆盖两轮预热，会造成预热和录图宽度不一致。用 SGLang 的 model_capture_mode 在两轮预热和录图时统一限制页表宽度，普通执行保持完整容量。回归用 8192 容量的池验证普通执行 32 页，预热两次和录图均为 8 页，退出后恢复 32 页。[图准入](../sglang_gaudirt/graph_runner.py) 统一使用调度器给出的主机长度或可靠上界。不能证明容纳请求时拒绝回放。部分覆盖的压缩后端请求调度器提供长度镜像。默认图长 2048，可在捕获前设置 SGLANG_GAUDI_GRAPH_KV_BUCKET_LEN。测试的 128K 子图单独捕获，不代表默认服务图命中。

## 上游接口

插件跟随 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，源码提交为 `168f85b3a1d85935da845cef2dd7fdd777329db1`。该版本的两个索引器构造函数没有 selector 参数。平台通过 support_mamba_cache_extra_buffer 声明快照能力，沿用上游 PrivateUse1 注册、Triton 能力和图后端接口。分页索引需要 SGLANG_FP8_PAGED_MQA_LOGITS_TORCH，否则会尝试构建 DeepGEMM 调度。

标准路由使用 Gaudi 算子并屏蔽填充行。分组、共享槽、自定义策略、动态偏置与专家重映射由 SGLang 的原生路由实现负责，分派发生在发射前。动态偏置要求 sigmoid，ROCm 部分 logits 不在支持范围内。设备回归覆盖带偏置和无偏置的分组路由，其他扩展模式没有逐一验收。

## 部署边界

上游 attention_registry.py 的 create_dsv4_backend 在非 HIP/NPU 分支直接选择 CUDA 后端，kv_cache_configurator.py 的 _build_dsv4_kv_pool 直接选择内置池，模型内部 get_mhc_ops 不读取插件实现。EngramConfig 的 CPU 放置只决定表的位置，layers/engram.py 的 _HostTable 仍直接调用 cudaHostRegister。需要支持对应平台扩展点的 SGLang 才能经由服务使用这些实现。不要把当前配置作为可部署整模版本。

## 核验

[设备回归](../tests/test_decode_index.py) 使用真实 BF16 索引池，覆盖动态长度回放、发布与消费、填充行、路由缩放和页表范围。Gaudi2 单卡验证需要 GAUDI_TEST_MODULE_ID 显式指定空闲设备。128K 单请求用检查点第 20 和 24 层权重、embedding 构造输入并预计算投影。在相同新运行时上对旧插件打分路径和新实现的发布加消费图做 ABBA 回放。两组各 512 个槽位一致。未计入投影、模型其余层、跨卡通信、排队和主机表访问。

在隔离目录安装 PyPI 的 1.0.0 wheel，保留 Gaudi 扩展已有的 PyTorch 2.11.0a0。发布包声明的 PyTorch 2.14.1 组合未验证。18 项通过，含两轮预热和录图同宽、分组路由、padding 及槽位核验。四轮 ABBA 分别为 11.705、1.312、1.312、11.706 ms。

仓外 wheel-abba.log SHA256 为 `9ef95a5c6e3587aed740ad7565d17908d13f980dee49d436bd85113b3f059088`，wheel-plugin.log SHA256 为 `204fb06c5c81743a22d6e284ac9c81baeb188b7b00264b0fd4827fac89615e39`。
