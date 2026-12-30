# 一、verl 当前的推理架构及服务化基础

从 v0.7 开始，verl 移除了传统的 SPMD Rollout 模式，默认采用 Server-based Rollout，支持请求级调度、Continuous Batching，以及 Agent 多轮异步交互。
当前架构图：
![](verl-inference-service-design.assets/1798523801944_image.png)

| **模块** | **当前职责** | **服务化改造方向** |
|---|---|---|
| RayPPOTrainer | RL 训练流程编排 | 不再负责推理实例生命周期 |
| AgentLoopManager | Agent Worker 管理、任务分发 | 对接远端推理资源池 |
| AgentLoopWorker | 多轮交互、轨迹生成 | 保留 Ray 异步调用 |
| LLMServerClient | 推理请求及路由 | 演进为统一推理服务 SDK |
| LLMServerManager | 推理实例及资源池管理 | 独立常驻服务 |
| RolloutReplica | 推理实例抽象 | 保留，支持独立部署 |
| CheckpointEngineManager | 权重同步及通信编排 | 解耦训练与推理资源管理 |
| CheckpointEngine | 权重传输 | 保留 HCCL/NCCL/RDMA 等通道 |

# 二、verl 当前pd分离架构图
根据当前主分支源码，verl 的 vLLM PD 分离实际上已经采用了两级调度。
![](verl-inference-service-design.assets/1798524286033_image.png)
第一级调度：选择 Prefill 实例
源码位置 verl/workers/rollout/llm_server.py

简化后的逻辑如下。

```
server_id, server = await self._acquire_server(
    request_id,
    prompt_ids=prompt_ids,
)

output = await server.generate.remote(
    request_id=request_id,
    prompt_ids=prompt_ids,
    sampling_params=sampling_params,
)
```

其中 _acquire_server() 通过负载均衡器获取目标 Server 的 Ray ActorHandle，然后直接调用目标实例。

当前 LLMServerManager 已经支持通过 router_config_path 或 load_balancer_cls 扩展路由策略。

第二级调度：选择 Decode 实例
源码位置 verl/workers/rollout/vllm_rollout/vllm_async_server.py

目前主要通过以下两个函数实现：
- _select_decode_peer()
- _pd_dispatch()
简化逻辑如下。

```
async def _pd_dispatch(self, ...):

    # 1. 轮询选择 Decode 实例
    decode_peer = self._select_decode_peer()

    # 2. 本地执行 Prefill
    prefill_out = await self.generate(...)

    # 3. 构造 KV Transfer 参数
    decode_kv_params = ...

    # 4. Ray RPC 调用 Decode
    return await decode_peer.generate.remote(
        prompt_ids,
        sampling_params,
        kv_transfer_params=decode_kv_params,
    )
```
当前 _select_decode_peer() 采用的是 Round Robin 策略。
当前方案的问题：
| 问题 | 影响 |
|---|---|
| P、D 分别进行调度 | 缺乏全局联合负载均衡 |
| Decode 使用轮询 | 无法感知不同请求的生成长度和实际负载 |
| Decode 候选实例受 Peer 列表限制 | 无法直接实现全局任意 P/D 配对 |
| 缺乏统一 KV Cache 感知调度 | 难以充分利用多轮 Agent 的前缀缓存 |
| 缺少全局 Token 工作量估计 | 请求数量均衡不代表计算量均衡 |

当前方案的问题
当前vllm-router已经支持 HTTP 和部分gRPC 后端，但从公开路由接口来看，目前还未找到一个可以直接完成 P/D 选址、只返回目标实例、由外部 Ray 自行执行请求的标准 API。

直接接入vllm-router可能引入以下开销。

| 开销 | 原因 |
|---|---|
| 序列化开销 | Token IDs、LogProb 等数据进行 JSON 编解码 |
| 额外数据转发 | 请求和结果经过 Router |
| CPU 开销 | HTTP 协议解析、数据转换 |
| 多模态数据传输 | 图片、视频等大对象可能需要额外编码或复制 |
| RL 专用字段适配 | MoE Routing Replay、训练版本信息需要扩展协议 |
| 多层调度 | verl 和 vLLM Router 可能重复进行调度 |


# 方案一：vLLM Router 只负责选址，Ray 负责实际执行
将 vLLM Router 从完整的 HTTP 反向代理扩展为同时支持独立调度决策的服务。
总体架构：
![](verl-inference-service-design.assets/mermaid-diagram(1).png)

整个系统分为三个通信平面。
通信平面	传输内容	通信方式
调度控制面	请求特征、实例负载、路由结果	HTTP/gRPC
推理数据面	Token IDs、LogProb、多模态、Routing Replay	Ray RPC / ObjectRef
KV 数据面	KV Cache	Mooncake/NIXL/Ascend Connector
HTTP 只需要传递调度所需的元数据。

**需要给 vLLM Router 新增路由接口**
建议在 vLLM Router 中新增以下接口，属于设计方案，当前并非原生 API。
请求接口

```
POST /v1/route
```


```
{
    "request_id": "req_001",
    "session_id": "agent_001",
    "model": "qwen3-30b",
    "prompt_length": 8192,
    "max_tokens": 4096,
    "policy_version": 128,
    "priority": 1
}
```

返回结果

```
{
    "route_id": "route_1024",
    "prefill_id": "prefill_2",
    "decode_id": "decode_5",
    "topology_version": 12,
    "lease_ms": 30000
}
```

改造后的完整时序
![](verl-inference-service-design.assets/mermaid-diagram(2).png)

## 方案二：将 vLLM Router 的 Rust 调度能力嵌入 Ray Actor
如果更加关注极致性能，这个方案值得考虑。

因为 vLLM Router 本身是 Rust 实现，并且已有 Python 与 Rust 的绑定基础。

可以进一步将其调度模块抽取成独立的 Rust Library，通过 PyO3 暴露给 Python，然后直接嵌入 verl 的 LLMServerManager。
![](verl-inference-service-design.assets/mermaid-diagram(3).png)

## 方案三：不修改 vLLM Router，HTTP 传引用，Ray 传数据
核心思想是 HTTP 请求只携带请求标识，大对象通过 Ray Object Store 传递。
![](verl-inference-service-design.assets/mermaid-diagram(4).png)

具体实现过程：
1. AgentLoop 将大对象放入 Ray Object Store。
2. 通过一个 Ray Registry 保存 request_id → ObjectRef 映射，并持有强引用。
3. HTTP 请求携带 request_id 及 Router 必需的兼容字段。
4. vLLM Router 将 HTTP 请求路由到目标 Adapter。
5. Adapter 根据 request_id 获取真实数据，通过 Ray 调用推理实例。
6. 推理结果也可以通过 ObjectRef 返回，由 HTTP 仅传递逻辑结果标识。
注意，需要让 Adapter 完整兼容 Router 的 P/D 请求格式、KV 握手、健康检查及响应协议，不能只发送一个任意格式的 ID 就期望原生 Router 正常运行。
方案存在的问题
- 仍然存在多次 HTTP 请求。
- 需要额外维护 ObjectRef 的生命周期。
- 多了一层 HTTP 到 Ray 的协议转换。
- 缺少真实 Prompt 时，可能影响 Cache Aware 路由。

因此，这个方案适合 vLLM Router 无法修改、同时存在大量多模态数据的场景。


## Dynamo Recipe 的总体架构
![](verl-inference-service-design.assets/mermaid-diagram(5).png)
这个架构有四个关键设计。
- 每个 Rollout Pool 共享一个 Dynamo Frontend。
- 每个节点由一个 Ray Server Actor 管理本节点的推理进程。
- Dynamo 负责实际的推理请求调度和 KV Cache 感知负载均衡。
- verl 继续负责资源分配、训练编排、权重更新及引擎休眠唤醒。
只有资源池的首节点负责启动 Frontend、etcd 和 NATS，其余节点启动推理 Worker，并接入共享的 Dynamo 服务。
Dynamo Frontend 是 Dynamo 推理系统的统一请求入口（API Gateway），负责接收推理请求、请求预处理、Worker 发现、负载均衡、请求分发以及结果后处理。

可以把它理解为：
- vLLM/SGLang：负责真正执行模型计算。
- Dynamo Frontend：负责接收请求、理解请求、选择推理 Worker、组织请求执行。
- Dynamo Router：负责决定请求应该发给哪个 Worker。
- Dynamo Runtime：负责 Dynamo 各个组件之间的通信和运行时管理。
Dynamo 内部还有独立的 Request Plane、Event Plane 和 Response Plane。官方架构中，Frontend 可以把 Tokenized Request 通过内部 Request Plane 发送给 Worker。
![](verl-inference-service-design.assets/1798606009891_image.png)


**verl 负载均衡方案**
![](verl-inference-service-design.assets/mermaid-diagram(6).png)
无论底层有多少个推理 Worker，这个资源池只向 verl 暴露一个逻辑 Replica 和 Server Handle。
在 V1 异步训练模式下，原有的 GlobalRequestLoadBalancer 仍然存在，但对于该资源池，它只需要返回唯一的 Server，实际负载均衡由 Dynamo KV Router 完成。
这样还可以继续复用 verl 的：
- Partial Rollout。
- Abort / Resume。
- FullyAsyncLLMServerClient。
- 模型版本信息聚合。
- AgentLoop 的原有调用接口。

![](verl-inference-service-design.assets/mermaid-diagram(7).png)
保留了 Token-in-Token-out 的语义

总结：
| 问题 | Dynamo 的解决方式 |
|---|---|
| HTTP 是否造成重新分词 | 直接传递 Token IDs，避免文本重新分词 |
| HTTP 是否存在额外通信开销 | 仍然存在协议处理及序列化开销 |
| 是否保留 Ray Actor 管理 | 保留 |
| 是否保留 Ray 到实际 Worker 的直连 | 默认路径没有 |
| 是否通过 HTTP 传输全部 KV Cache | 否，使用专用 KV 传输机制 |
| 是否通过生成接口同步模型权重 | 否，权重独立传输 |

Dynamo Recipe 的 PD 分离方案

![](verl-inference-service-design.assets/mermaid-diagram(8).png)



## verl结合dynamo方案
保留这三层抽象，同时将请求调度和数据传输进一步解耦。
推理请求应该发送给哪个实例，交给 Router。实际请求如何到达对应实例，交给 Ray 通信层。
![](verl-inference-service-design.assets/mermaid-diagram(9).png)

对于verl来说，整体的结构太过于臃肿，需要充分利用vllm-router的能力，同时充分保障ray RPC的高速传输。

![](verl-inference-service-design.assets/verl与vLLMRouter集成架构图.jpg)

时序图：
![](verl-inference-service-design.assets/mermaid-diagram(10).png)

**逐层解析**
1. 训练侧：负责 RL 流程，不再直接管理推理实例
图中有三个核心组件。

**（1）AgentLoopWorker**

负责 Agent 的多轮交互，是推理请求的发起者。

例如一个 Coding Agent 任务：

```
用户任务
   ↓
AgentLoopWorker
   ↓
请求模型生成代码
   ↓
执行代码
   ↓
获取执行结果
   ↓
再次请求模型
   ↓
生成最终轨迹
```
AgentLoopWorker 不需要知道当前请求由哪台机器上的 Prefill 实例处理，也不需要知道 Decode 实例的具体地址。

它只需要调用统一的推理接口。
LLMServerClient

这是训练侧与推理服务之间的核心接口。

它应该承担：
- 请求构造。
- Token IDs 传递。
- Sampling 参数传递。
- LogProb 获取。
- Streaming 接收。
- 请求取消。
- 超时和异常处理。
将其定位为统一推理 SDK，而不是绑定某种具体的通信协议。

例如：

```
await llm_server_client.generate(
    input_ids=input_ids,
    sampling_params=sampling_params,
)
```
底层可以选择 Ray RPC 或 HTTP。

**（3）RayPPOTrainer**

负责 RL 训练主流程：
- Rollout 数据收集。
- Reward 计算。
- Advantage 计算。
- Policy 更新。
- 触发权重同步。
它通过服务控制层申请推理资源，而不是直接创建和管理每个推理 Engine。

**2. 服务控制层：负责推理服务的生命周期**
这是整个架构中最重要的管理层，主要由 Ray Actor 承载。

**（1）LLMServerManager**

可以理解为一个推理服务管理入口。

主要负责：
1. 创建和销毁 RolloutPool。
2. 管理推理实例。
3. 协调 Worker 注册。
4. 获取 Router Endpoint。
5. 管理推理服务状态。
6. 协调 Policy Version 更新。
需要注意：这里的 LLMServerManager 仍然可以复用 verl 现有实现，但如果希望推理资源跨训练 Job 共享，后续还需要将全局服务控制器独立出来。

（2）Worker Registry

负责维护推理实例注册信息。
它相当于服务控制层的实例信息中心。
例如：
| 字段             | 示例            | 用途    |
|------------------|-----------------|---------|
| `worker_id`      | `prefill-001`   | 实例标识 |
| `role`           | `prefill`       | 实例角色 |
| `endpoint`       | `10.0.0.1:8000` | 服务地址 |
| `policy_version` | `10`            | 权重版本 |
| `status`         | `ready`         | 实例状态 |
| `pool_id`        | `pool-a`        | 所属资源池 |

**（3）Policy Version Manager**

负责维护训练策略版本和推理实例版本之间的关系。

它不负责实际传输权重，而是负责版本状态、更新协调和可用性管理。

==**（4）Router Adapter**==

==这是新增的关键模块。==

它的职责是连接 verl 的 Worker Registry 和 vLLM Router：
- 把 Ray Worker 注册信息转换为 Router 能识别的 Worker 信息。
- 将 Worker 的启动、停止、故障状态同步给 Router。
- 配置 Prefill/Decode Worker Pool。
- 获取 Router 的服务地址。
- 适配不同 Router 的接口差异。
注意：它不是另一个 PD Router，而是一个控制面适配器。

**（5）RolloutPool / Replica**

负责推理资源池和具体实例的管理。

一个 Pool 可以包含多个 Prefill 和 Decode Worker。

这样可以支持多个模型、不同并行策略和不同推理资源池。

**3. 调度层：vLLM Router 是整个架构的核心**
这一层是集成 vLLM Router 后最大的变化。
原来需要自己实现：Load Tracker+KV Indexer+PD Router，现在可以将这些能力收敛到 vLLM Router 内部。

**（1）Load Tracker：负载监控**

负责感知各个推理实例的负载：
- 当前请求数量。
- Prefill 队列长度。
- Decode 活跃请求数。
- GPU/NPU 资源使用情况。
- 剩余 KV Cache 容量。
Router 根据负载选择合适的 Worker。

**（2）KV Indexer：KV Cache 状态索引**

负责感知各个 Worker 上已经缓存的 Prefix KV。
当一个新请求包含 Prefix A、B 时，Router 可以优先考虑缓存命中更好的 Worker。
**（3）PD Scheduler：Prefill / Decode 调度**
负责选择：
- 哪个 Prefill Worker 负责计算 Prompt。
- 哪个 Decode Worker 接收 KV Cache。
- Decode Worker 是否有足够的剩余容量。
- 是否可以复用已有的 KV Cache。
vLLM Router 已经支持 PD 模式下的独立 Prefill、Decode 调度策略，以及 KV-aware 调度。

**4. 节点执行层：真正执行推理的地方**
这部分由 Prefill 和 Decode 两种 Server Actor 组成。
Prefill Server Actor

负责管理 Prefill 实例：
- 启动 vLLM Ascend Engine。
- 加载模型权重。
- 接收 Prefill 请求。
- 执行 Prompt 计算。
- 产生 KV Cache。
- 发起 KV Transfer。
Decode Server Actor

负责管理 Decode 实例：
- 启动 Decode Engine。
- 加载模型权重。
- 接收 Decode 请求。
- 接收 Prefill 传输的 KV Cache。
- 执行自回归 Token 生成。
- 返回 Token IDs 和 LogProb。

KV Transfer 可以使用 NIXL、Mooncake 或昇腾适配的 KV Connector