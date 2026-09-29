# WAM 第一阶段模型架构

第一阶段（`stage=world`）学习给定当前观测与记录的真实动作时，未来场景的演化。它训练场景编码器、世界预测器、记忆寄存器及深度/BEV 空间解码头；不包含第二阶段的轨迹候选、规划细化与候选评分模块。

```mermaid
flowchart LR
    subgraph Input["输入"]
        I["当前 4 路相机图像<br/>[B, 4, 3, H, W]"]
        A["真实未来动作<br/>8 × [dx, dy, sinθ, cosθ, dt]"]
    end

    subgraph Encoder["场景编码器"]
        N["ImageNet 归一化"]
        D["DINOv2 + LoRA<br/>DrivoR ImgEncoder"]
        Q["每相机 16 个可学习 Scene Query"]
        S["当前 Scene Registers Sₜ<br/>4 × 16 = 64 tokens，D=256"]
        I --> N --> D
        Q --> D
        D --> S
    end

    subgraph Current["当前帧重建分支"]
        CD["Depth Head<br/>空间 Query + Cross-Attention + 上采样"]
        CB["BEV Head<br/>空间 Query + Cross-Attention + 上采样"]
        S --> CD --> OD["当前深度<br/>[B,1,144,256]"]
        S --> CB --> OB["当前 BEV logits<br/>[B,8,128,256]"]
    end

    subgraph World["世界模型：8 步自回归展开，每步 0.5 秒"]
        M0["Memory Register 初始化<br/>32 tokens，D=256"]
        AE["Action Encoder"]
        WP["World Predictor<br/>Scene Register + Memory + Action + Step Embedding"]
        R["预测未来 Registers Sₜ₊ₖ<br/>64 tokens，D=256"]
        MU["Memory Register 更新<br/>Memory + 固定 Sₜ + 预测 Sₜ₊ₖ + Action"]
        DH["Depth Head"]
        BH["BEV Head"]
        PD["未来深度"]
        PB["未来 BEV logits"]

        S --> M0
        A --> AE
        M0 --> WP
        S --> WP
        AE --> WP
        WP --> R
        R --> DH --> PD
        R --> BH --> PB
        R --> MU
        S --> MU
        AE --> MU
        MU -. "下一步 k+1" .-> WP
    end

    subgraph Loss["第一阶段监督"]
        TD["当前/未来 DA3 深度标签"]
        TB["当前/未来 WoTE BEV 标签"]
        DL["相对尺度不变 Log-depth Smooth L1"]
        BL["BEV Cross-Entropy"]
        TL["总损失<br/>当前深度×2 + 当前BEV×2 +<br/>未来深度 + 未来BEV"]
        OD --> DL
        PD --> DL
        TD --> DL
        OB --> BL
        PB --> BL
        TB --> BL
        DL --> TL
        BL --> TL
    end
```

默认配置：4 个相机、每相机 16 个场景 token（共 64 个）、32 个 memory token、隐藏维度 256、8 个预测步。
