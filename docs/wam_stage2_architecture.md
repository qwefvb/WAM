# WAM 第二阶段：轨迹解码架构

第二阶段这里只展示轨迹解码与 imagined rollout 的闭环。世界模型参数由第一阶段 checkpoint 提供。

```mermaid
graph LR
    subgraph OBS["固定观测上下文"]
        IMG["当前多相机帧 / 历史寄存器"]
        CKPT["Stage 1 checkpoint"]
        SE["Scene Encoder"]
        ST["观察场景 Sₜ<br/>64 scene tokens"]
        EGO["Ego status"]

        IMG --> SE --> ST
        CKPT -.-> SE
    end

    subgraph INIT["初始轨迹解码"]
        PSA["Planning Scene Adapter"]
        TD0["Trajectory Decoder<br/>candidate / waypoint queries"]
        TAU0["N 个初始候选轨迹 τ⁰<br/>N × K × 3，默认 N=64"]

        ST --> PSA
        PSA --> TD0
        EGO --> TD0
        TD0 --> TAU0
    end

    subgraph ROLLOUT["候选轨迹条件化的 imagined rollout"]
        TA["Trajectory → local action<br/>Δx, Δy, sin/cos Δyaw, Δt"]
        AE["Action Encoder"]
        WP["World Predictor<br/>Sₜ + Mₜ + action → Ŝₜ₊₁"]
        MU["Memory Register Update<br/>Mₜ + Sₜ + Ŝₜ₊₁ + action → Mₜ₊₁"]
        PMA["Planning Memory Adapter"]
        TDI["Trajectory Decoder interact<br/>读取 imagined memory"]
        REFINE["refine_head<br/>修正完整轨迹"]

        TAU0 --> TA
        TA --> AE --> WP
        WP --> MU
        MU --> PMA --> TDI --> REFINE
        REFINE --> TA
        MU -.-> WP
    end

    subgraph OUT["解码输出"]
        TAUN["最终候选轨迹集合<br/>{τ¹ … τᴺ}<br/>及每步 trajectory_intermediates"]

        REFINE --> TAUN
    end

    ST --> WP
    ST --> MU
    CKPT -.-> AE
    CKPT -.-> WP
    CKPT -.-> MU

    classDef context fill:#edf5ff,stroke:#6b9bd1,stroke-width:2px,color:#172033;
    classDef world fill:#d9f5f0,stroke:#5b8f8c,stroke-width:2px,color:#172033;
    classDef planning fill:#eee2ff,stroke:#7048b8,stroke-width:2px,color:#172033;
    classDef output fill:#fff0cf,stroke:#dca549,stroke-width:2px,color:#172033;

    class IMG,CKPT,ST,EGO context;
    class SE,AE,WP,MU world;
    class PSA,TD0,TAU0,TA,PMA,TDI,REFINE planning;
    class TAUN output;
```

核心循环是：候选轨迹 → 局部动作 → imagined world step → memory 更新 → memory 读取 → 轨迹修正。每个候选独立复制初始 memory，已完成的 waypoint 前缀在当前 rollout 中保持 committed，下一步动作跟随修正后的轨迹生成。
