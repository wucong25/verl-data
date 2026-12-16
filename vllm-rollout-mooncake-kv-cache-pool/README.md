- 对象：`bl-1104` @ `7af9c395`，基线 `main` @ `9cd40aac`
- 范围：1 个提交，20 个文件，`+2174 / -74`
- 默认 `kv_cache_pool.enabled=false`。关闭时，手写 `kv_transfer_config` 仍转给 `vllm serve`

## 总体概览

本 PR 为 vLLM rollout 增加可选的 Mooncake KV 缓存池，使同一 Ray job 内的 rollout 副本共享前缀 KV。PD 分离时，P2P Connector 完成单次请求从 prefill 到 decode 的交接；Store Connector 承担跨副本的前缀复用，并支持把 decode 产生的 KV 回写到池中，供后续 prefill 使用。

![image](./89af42dd-aa69-4309-8bd1-9aff837ed927.png)

```mermaid
flowchart TD
  start{"PD 分离"}
  start -->|关闭且池打开| flat["扁平 Store · kv_both<br/>副本共享前缀<br/>GPU MooncakeStoreConnector<br/>NPU AscendStoreConnector"]
  start -->|打开且池关闭| p2p["单个 P2P<br/>GPU NixlConnector 或 MooncakeConnector<br/>Ascend MooncakeConnectorV2"]
  start -->|打开且池打开| multi["MultiConnector"]
  multi --> c0["P2P：本次 prefill 到 decode"]
  multi --> c1["Store：跨副本前缀<br/>GPU MooncakeStoreConnector<br/>NPU AscendStoreConnector<br/>decode 可回写"]
  style flat fill:#fff3b0,stroke:#c4a000
  style multi fill:#fff3b0,stroke:#c4a000
  style c1 fill:#fff3b0,stroke:#c4a000
```

Ascend 上的 PD 传输由 MooncakeConnectorV1 升级为 MooncakeConnectorV2（MooncakeConnectorV1即将日落）。GPU 在不开启缓存池时保持原有 PD 路径。

## 功能修改

### 缓存池配置

`RolloutConfig` 下新增 `KVCachePoolConfig`，默认关闭。池自己组装 `kv_transfer_config`，与手写配置会互相覆盖，所以打开池时直接拒绝。

`verl/workers/config/rollout.py`

```diff
 @dataclass
 class RolloutConfig(BaseConfig):
     disaggregation: DisaggregationConfig = field(default_factory=DisaggregationConfig)
+    kv_cache_pool: KVCachePoolConfig = field(default_factory=KVCachePoolConfig)

     def __post_init__(self):
+        if self.kv_cache_pool.enabled:
+            if self.name != "vllm":
+                raise ValueError(f"rollout.kv_cache_pool.enabled=True requires rollout.name='vllm'; got {self.name!r}.")
+            if not self.enable_prefix_caching:
+                raise ValueError("rollout.kv_cache_pool.enabled=True requires enable_prefix_caching=True.")
+            if self.disaggregation.enabled:
+                if self.disaggregation.transfer_backend != "mooncake":
+                    raise ValueError("rollout.kv_cache_pool.enabled=True requires disaggregation.transfer_backend='mooncake'")
+            else:
+                if self.kv_cache_pool.kv_connector.save_decode_cache:
+                    raise ValueError("kv_cache_pool.kv_connector.save_decode_cache requires rollout.disaggregation.enabled=True")
+            vllm_kwargs = (self.engine_kwargs or {}).get("vllm") or {}
+            if vllm_kwargs.get("kv_transfer_config"):
+                raise ValueError("engine_kwargs.vllm.kv_transfer_config conflicts with kv_cache_pool.enabled=True")
```

新增 `verl/workers/config/kv_cache_pool.py` 定义 `KVCachePoolConfig`。`mooncake_master` 管 master 生命周期，`mooncake_store` 管 JSON，`kv_connector` 管 Store Connector 配置。

```diff
+@dataclass
+class MooncakeMasterConfig(BaseConfig):
+    auto_start: bool = True
+    address: Optional[str] = None
+    port: Optional[int] = None
+    eviction_high_watermark_ratio: Optional[float] = 0.9
+    eviction_ratio: Optional[float] = 0.1
+    default_kv_lease_ttl: Optional[int] = 60000
+    client_ttl: Optional[int] = 120
+    log_output: bool = False
+
+@dataclass
+class MooncakeStoreConfig(BaseConfig):
+    config_path: Optional[str] = None
+    protocol: Optional[str] = None
+    global_segment_size: str = "4GB"
+    local_buffer_size: str = "4GB"
+    device_name: str = ""
+
+@dataclass
+class KVConnectorConfig(BaseConfig):
+    load_async: Optional[bool] = None
+    save_decode_cache: bool = False
+
+@dataclass
+class KVCachePoolConfig(BaseConfig):
+    enabled: bool = False
+    extra_config: dict[str, Any] = field(default_factory=dict)
+    mooncake_master: MooncakeMasterConfig = field(default_factory=MooncakeMasterConfig)
+    mooncake_store: MooncakeStoreConfig = field(default_factory=MooncakeStoreConfig)
+    kv_connector: KVConnectorConfig = field(default_factory=KVConnectorConfig)
```

### Master 与引擎配置

`LLMServerManager.create` 在 driver 节点拉起 `verl_mooncake_master_<job_id>` actor， 启动 mooncake_master 进程。

`verl/workers/rollout/llm_server.py`

```diff
 class LLMServerManager:

     async def create(cls, config: DictConfig, **constructor_kwargs):
+        rollout_config = getattr(getattr(config, "actor_rollout_ref", None), "rollout", None)
+        _setup_rollout_kv_cache_pool(rollout_config)
         if constructor_kwargs.get("load_balancer_cls") is None:
             ...
         handle = cls._launch_manager_actor((config,), constructor_kwargs)
```

推理引擎启动前写入 Mooncake JSON，并配置 `PYTHONHASHSEED`、`MOONCAKE_CONFIG_PATH` 环境变量，供 vLLM-Ascend 的 Mooncake Store 启动时读取。

`verl/workers/rollout/vllm/vllm_async_server.py`

```diff
 class vLLMHttpServer:

     async def launch_server(self, master_address: str = None, master_port: int = None, dp_rpc_port: int = None):
+        if self.config.kv_cache_pool.enabled:
+            materialize_mooncake_config(self.config, os.environ)
         if self.node_rank != 0:
```

`verl/workers/rollout/vllm/vllm_pd_replica.py`

```diff
         pool = self.config.kv_cache_pool
+        if pool.enabled:
+            env_vars["PYTHONHASHSEED"] = "0"
+            env_vars["MOONCAKE_CONFIG_PATH"] = pool.mooncake_store.config_path or mooncake_json_path(job_id)
         if mooncake_bootstrap_port is not None:
             env_vars["VLLM_MOONCAKE_BOOTSTRAP_PORT"] = str(mooncake_bootstrap_port)
```

### 连接器与请求调度

Ascend 的 P2P 从 `MooncakeConnectorV1` 换成 `MooncakeConnectorV2`，并带上 `kv_port` 与两端 TP。GPU 仍是 `NixlConnector` 或 `MooncakeConnector`。V2 的 worker 端口是 `[kv_port, kv_port+tp)`，另有调度端口 `kv_port+tp`，沿用 V1 只留 TP 个端口会和相邻 engine 重叠。

`verl/workers/rollout/vllm/kv_cache_pool.py`

```diff
-            connector = "MooncakeConnectorV1"
-        cfg = {
-            "kv_connector": connector,
-            "kv_role": role_to_kv_role[role],
-            "engine_id": engine_id,
-        }
-        cfg["kv_port"] = kv_port
-        cfg["kv_connector_extra_config"] = {
-            "prefill": {"dp_size": 1, "tp_size": prefill_tp},
-            "decode": {"dp_size": 1, "tp_size": decode_tp},
-        }
+    if use_ascend_mooncake:
+        return {
+            "kv_connector": "MooncakeConnectorV2",
+            "kv_role": kv_role,
+            "kv_port": kv_port,
+            "kv_connector_extra_config": {
+                "prefill": {"dp_size": 1, "tp_size": prefill_tp},
+                "decode": {"dp_size": 1, "tp_size": decode_tp},
+            },
+        }
```

池关闭时仍返回上面这个 P2P。池打开时在它后面再挂一个 Store，顶层变成 `MultiConnector`，子连接器顺序固定为 P2P、Store。

`verl/workers/rollout/vllm/kv_cache_pool.py`

```diff
+    p2p = build_pd_p2p_connector_config(
+        role=role,
+        transfer_backend=transfer_backend,
+        mooncake_protocol=mooncake_protocol,
+        use_ascend_mooncake=use_ascend_mooncake,
+        kv_port=kv_port,
+        prefill_tp=prefill_tp,
+        decode_tp=decode_tp,
+    )
+    if not kv_cache_pool.enabled:
+        return {**p2p, "engine_id": engine_id, "kv_buffer_device": kv_buffer_device}
+
+    store = build_pd_store_connector_config(
+        role=role,
+        is_npu=use_ascend_mooncake,
+        kv_cache_pool=kv_cache_pool,
+        engine_id=engine_id,
+        prefill_tp=prefill_tp,
+        decode_tp=decode_tp,
+    )
+    cfg = {
+        "engine_id": engine_id,
+        "kv_buffer_device": kv_buffer_device,
+        "kv_connector": "MultiConnector",
+        "kv_role": _ROLE_TO_KV_ROLE[role],
+        "kv_connector_extra_config": {"connectors": [p2p, store]},
+    }
+    return cfg
```

Store 子连接器按设备选择实现。GPU 的 prefill 是 `kv_both`、decode 是 `kv_consumer`；NPU 仍是 `kv_producer` / `kv_consumer`。`save_decode_cache=true` 只写进 decode，用来把 decode KV 回写到池中。`lookup_rpc_port` 在 `extra_config` 之后写死为该 engine 的 id，避免被用户配置改掉。

`verl/workers/rollout/vllm/kv_cache_pool.py`

```diff
+    if role == "decode" and connector.save_decode_cache:
+        extra["save_decode_cache"] = True
+
+    if is_npu:
+        extra["backend"] = "mooncake"
+        if prefill_tp != decode_tp:
+            if role == "prefill":
+                extra["decode_tp_size"] = decode_tp
+            else:
+                extra["prefill_tp_size"] = prefill_tp
+        kv_connector = "AscendStoreConnector"
+        kv_role = _ROLE_TO_KV_ROLE[role]
+    else:
+        if prefill_tp != decode_tp:
+            extra["store_tp_size"] = math.lcm(prefill_tp, decode_tp)
+        kv_connector = "MooncakeStoreConnector"
+        kv_role = "kv_both" if role == "prefill" else "kv_consumer"
+
+    extra.update(kv_cache_pool.extra_config)
+    extra["lookup_rpc_port"] = engine_id
```

非 PD 不走 P2P，直接挂一个扁平 Store，GPU 与 NPU 都是 `kv_both`。

`verl/workers/rollout/vllm/kv_cache_pool.py`

```diff
+    if is_npu:
+        extra["backend"] = "mooncake"
+        kv_connector = "AscendStoreConnector"
+    else:
+        kv_connector = "MooncakeStoreConnector"
+
+    extra.update(kv_cache_pool.extra_config)
+    extra["lookup_rpc_port"] = uuid.uuid4().hex
+    return {
+        "kv_connector": kv_connector,
+        "kv_role": "kv_both",
+        "kv_buffer_device": kv_buffer_device,
+        "kv_connector_extra_config": extra,
+    }
```

池打开后顶层名字是 `MultiConnector`。调度若仍看顶层名字，会错过 V2 的 decode 参数组装，所以先取 `connectors[0]`。

`verl/workers/rollout/vllm/vllm_async_server.py`

```diff
-        connector = (self._disaggregation_kv_transfer_config or {}).get("kv_connector", "")
+        kv_cfg = self._disaggregation_kv_transfer_config or {}
+        connector = kv_cfg.get("kv_connector", "")
+        if connector == "MultiConnector":
+            children = (kv_cfg.get("kv_connector_extra_config") or {}).get("connectors") or []
+            if not children:
+                raise RuntimeError("MultiConnector missing connectors[0]")
+            connector = children[0].get("kv_connector", "")
```

### 端口、休眠与中止

V2 比 V1 多一个调度端口。Ascend 上每个 prefill、每个 decode 的预留宽度从 TP 改为 `tp+1`。GPU 的宽度仍等于 TP。

`verl/workers/rollout/vllm/vllm_pd_replica.py`

```diff
+            # V2 worker ports are [kv_port, kv_port+tp) plus the scheduler port at kv_port+tp.
+            handshake_extra = 1 if use_ascend_mooncake else 0
             prefill_side_channel_ports, decode_side_channel_ports = await port_owner.__ray_call__.remote(
                 reserve_pd_ports,
                 reservation_id,
                 prefill_host_ip,
-                use_ascend_mooncake_v1,
-                [self._prefill_tp] * self._n_prefill,
-                [self._decode_tp] * self._n_decode,
+                use_ascend_mooncake,
+                [self._prefill_tp + handshake_extra] * self._n_prefill,
+                [self._decode_tp + handshake_extra] * self._n_decode,
             )
```

换权重前，Ascend 先对每个 engine 调用 `disconnect_kv_transfer_peers`，把 Store 发送队列排空并断开 Mooncake peer。相关PR：[Mooncake#5362](https://github.com/kvcache-ai/Mooncake/pull/5362)、[vLLM-Ascend#18118](https://github.com/vllm-project/vllm-ascend/pull/18118)、[#20213](https://github.com/vllm-project/vllm-ascend/pull/20213)、[#215535](https://github.com/vllm-project/vllm-ascend/pull/21535)。后面先 sleep 全部 decode、再 sleep 全部 prefill 是 `main` 上已有的 Mooncake 顺序，这次没有改。

`verl/workers/rollout/vllm/vllm_pd_replica.py`

```diff
     async def sleep(self):
         await asyncio.gather(*[server.wait_for_requests_to_drain.remote() for server in self.servers])
+        if self._is_ascend_platform():
+            await asyncio.gather(
+                *[server.collective_rpc.remote(method="disconnect_kv_transfer_peers") for server in self.servers]
+            )
         if self._is_ascend_platform() or self.config.disaggregation.transfer_backend == "mooncake":
             await asyncio.gather(*[server.sleep.remote() for server in self._decode_servers])
             await asyncio.gather(*[server.sleep.remote() for server in self._prefill_servers])
```

PD 不再走基类里对全部 server 的一次 `gather`。`vLLMPDReplica` 先 abort 完全部 prefill，再 abort 全部 decode。prefill 持有 KV，直到 decode 发出 DONE；同一轮先关 decode，prefill 会等到 delayed-free 超时。红行是修改前实际走到的基类逻辑，基类本身仍保留。

`verl/workers/rollout/vllm/vllm_pd_replica.py`

```diff
     async def abort_all_requests(
        self,
        reject_request: bool = False,
        reset_prefix_cache: bool = True,
        abort_only: bool = False,
     ) -> dict[str, Any]:
-        results = await asyncio.gather(
-            *[
-                server.abort_all_requests.remote(
-                    reject_request=reject_request,
-                    reset_prefix_cache=reset_prefix_cache,
-                    abort_only=abort_only,
-                )
-                for server in self.servers
-            ]
-        )
+        prefill_results = await _abort_role(self._prefill_servers)
+        decode_results = await _abort_role(self._decode_servers)
```

文档同步在 `docs/perf/rollout_kv_offload.md` 与 `docs/advance/vllm_multi_pd.md`。

## 工作流程

以 Ascend PD 打开并开启缓存池为例，`save_decode_cache=true`，decode KV 回写到池中。不需要回写时该项保持默认 `false`。`transfer_backend` 必须写 `mooncake`，写成 `nixl` 会在占端口和拉起 engine 之前失败。

```yaml
actor_rollout_ref:
  rollout:
    name: vllm
    enable_prefix_caching: true
    disaggregation:
      enabled: true
      transfer_backend: mooncake
    kv_cache_pool:
      enabled: true
      kv_connector:
        save_decode_cache: true
```

时序覆盖本 PR 碰到的模块。黄底是相对 `main` 的流程变化，框内写明修改前与修改后。未标黄的步骤保持原行为。

```mermaid
sequenceDiagram
    actor User as 训练配置
    participant Cfg as RolloutConfig
    participant Mgr as LLMServerManager
    participant Master as mooncake_master
    participant Rep as vLLMPDReplica
    participant P as Prefill
    participant D as Decode
    participant Store as Mooncake Store

    User->>Cfg: 打开 PD 与 kv_cache_pool
    rect rgb(255, 243, 176)
        Note over Cfg: 修改前：无缓存池配置，手写 kv_transfer_config 直接下发<br/>修改后：校验 vllm、prefix caching、mooncake，并拒绝第二份 kv_transfer_config
    end
    Cfg->>Mgr: LLMServerManager.create
    rect rgb(255, 243, 176)
        Note over Mgr,Master: 修改前：没有 job 级 master<br/>修改后：driver 启动 mooncake_master，回写 address；副本只抄这份地址
        Mgr->>Master: setup_kv_cache_pool
        Master-->>Mgr: host:port
    end
    Mgr->>Rep: 启动 PD 副本
    rect rgb(255, 243, 176)
        Note over Rep: 修改前：Ascend 端口宽度等于 TP，单个 MooncakeConnectorV1<br/>修改后：宽度为 tp+1；P2P 为 MooncakeConnectorV2，再与 Store 组成 MultiConnector
        Rep->>Rep: reserve_pd_ports 与 build_pd_kv_transfer_config
    end
    rect rgb(255, 243, 176)
        Note over P,D: 修改前：引擎启动不写 Mooncake JSON<br/>修改后：launch_server 写入 JSON，并注入 PYTHONHASHSEED 与 MOONCAKE_CONFIG_PATH
        Rep->>P: launch_server
        Rep->>D: launch_server
    end

    User->>P: 生成请求进入 prefill
    rect rgb(255, 243, 176)
        Note over P: 修改前：按顶层连接器名组装 decode 参数<br/>修改后：顶层为 MultiConnector 时先取第一个子连接器，走 V2
    end
    P->>P: prefill 只物化 KV
    P->>D: 下发 decode，携带 remote_block_ids
    D->>P: P2P 拉取本次请求的 KV
    rect rgb(255, 243, 176)
        Note over D,Store: 修改前：没有共享 Store<br/>修改后：Store 复用前缀；save_decode_cache 打开时 decode 把 KV 回写到池中
        D->>Store: 读写共享前缀 KV
    end

    Note over Rep,D: 权重更新前休眠
    Rep->>P: drain
    Rep->>D: drain
    rect rgb(255, 243, 176)
        Note over Rep,D: 修改前：不调用 disconnect<br/>修改后：Ascend 对每个 engine 调用 disconnect_kv_transfer_peers
        Rep->>P: disconnect_kv_transfer_peers
        Rep->>D: disconnect_kv_transfer_peers
    end
    Rep->>D: sleep
    Rep->>P: sleep
    Note over Rep,P: 先 sleep decode 再 sleep prefill，main 上的 Mooncake 路径已经如此

    rect rgb(255, 243, 176)
        Note over Rep,D: 修改前：全部 server 并行 abort<br/>修改后：先完成全部 prefill，再 abort 全部 decode；被中止的 prefill 不再启动 decode
        Rep->>P: abort_all_requests
        Rep->>D: abort_all_requests
    end
    Note over P,D: abort 与 wake 时仍走 main 已有的 reset_prefix_cache，丢掉上一版权重留在 Store 中的 KV
```

## 验证结果

CPU 契约使用既有的 `*_on_cpu.py` 命名，由 `cpu_unit_tests.yml` 收集。覆盖配置互斥、MultiConnector 的子连接器顺序、Ascend 端口宽度 `tp+1`、sleep 与 abort 的顺序、调度读取第一个子连接器，以及 master 启动失败时杀掉命名 actor。`test_vllm_pd_on_npu.py` 只把连接器断言从 V1 改为 V2，本次未在 NPU 上重跑。带真实 `mooncake_master` 的训练没有进入 CI。

端到端为 Ascend A3 × 16 NPU，Qwen3.5-35B-A3B，gsm8k GRPO async，15 step。公共设置为 train batch 32、`rollout.n=5`、prompt 均值约 87 token、decode TP=4、`transfer_backend=mooncake`。四组为 1P3D / 2P2D × 关池 / 开池。开池同时 `save_decode_cache=true`，与上面的用法一致。

![image](./bc5037a7-7f7b-4a53-a10f-2737bd30e7e4.png)

去掉 step 1 后，吞吐仍约 +9.5%（1P3D）和 +9.8%（2P2D）。step 耗时 −13.2% / −14.5%。`update_weights` 约 35s，与缓存池的数据面分离。actor 峰值显存约 18.45 GB 升至 23.39 GB。开池组的 response 更短（1P3D 1316→1262，2P2D 1372→1259），gen 的 ms/token 仍下降（−3.3% / −4.8%），因此 gen 变快不完全来自更短的回答。日志中没有 Store hit-rate。

![image](./73f38cb4-75d0-4ce2-93a2-77fe944face9.png)

15 step 内验证集 accuracy 没有回退，step 15 高出约 2.0–2.4 个百分点。四组 Pearson 均约 0.999，KL 与 probs_diff 持平或略降，未观察到错误 KV 把 rollout 分布拉开。短跑噪声较大，这组差值只说明本次没有负向精度影响。

这组冒烟覆盖 Ascend PD、mooncake、缓存池打开、decode 回写和自动 master，1P3D 与 2P2D 都跑完。未覆盖 GPU 端到端、非 PD 的扁平 Store、自备 master，以及长前缀。当前 prompt 很短，长前缀下缓存池的收益会被低估。

