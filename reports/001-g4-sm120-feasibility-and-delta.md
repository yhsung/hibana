# 001：Google Colab G4（SM 12.0）移植可行性與架構差異分析

> **狀態**：已完成基準技術調研  
> **目標模型**：`Qwen4-35B-A3B`（`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`）  
> **目標硬體**：Google Colab G4（NVIDIA RTX PRO 6000 Blackwell Server Edition，SM 12.0，96 GB GDDR7 VRAM，`x86_64`）  
> **對應執行計畫**：[001-g4-sm120-qwen4-port.md](../plans/001-g4-sm120-qwen4-port.md)

---

## 1. 摘要與結論

Hibana 上游（`sharar-project/hibana`）在設計上將「NVIDIA GB10（DGX Spark，SM 12.1、`aarch64`、128 GB 統一記憶體）以外的硬體」列為明確非目標（Non-goals），並已內建 `Qwen4-35B-A3B`（`hibana serve qwen4`）支援。

經逐檔盤點架構、算子、封裝與記憶體規劃後，結論如下：

1. **底層算子高度相容**：SM 12.0（RTX PRO 6000 Blackwell / RTX 50 系列）與 SM 12.1（GB10）同屬消費／工作站支線的 Blackwell（`sm_12x`），共享第 5 代 Tensor Core、warp-level `mma.sync`、NVFP4/FP8 block-scaled 運算與 99 KB block shared memory 上限；Hibana 核心的 NVFP4 MoE、NVFP4 量化、FP8 GEMV、GDN Prefill/Verify 與 3-bit 算子本體即可支援 SM 12.0。
2. **阻斷點集中於系統層與架構鎖定**：真正阻擋 Colab G4 執行的原因在於：(a) `pyproject.toml` 鎖定 `aarch64` 環境；(b) `preflight.py`、`target.py`、`guard.py` 硬鎖 `NVIDIA GB10` 與 `SM 12.1`；(c) `ledger.py` 假設統一記憶體（讀取 `/proc/meminfo` `MemAvailable`）；(d) 多處 CUDA kernel 編譯參數與裝置能力檢查硬寫 `12.1a` 或 `(12, 1)`。
3. **G4 96 GB VRAM 足以容納 Qwen4-35B-A3B**：以 `RadixArk/Qwen4-35B-A3B-NVFP4` 估算，常駐權重、DFlash2 草稿模型與執行空間約需 28–31 GB VRAM，剩餘約 65 GB 可供 KV cache 與 GDN state 使用；若進一步將約 20.5 GB 的 FP8 PLE n-gram 查表載入 VRAM（Single-GPU Resident PLE），仍剩約 44 GB VRAM，可徹底避開 Colab 虛擬磁碟隨機讀取瓶頸。

---

## 2. SM 12.0（Colab G4）vs SM 12.1（GB10）技術差異

| 面向 | **SM 12.0（Colab G4 / RTX PRO 6000 Blackwell）** | **SM 12.1（DGX Spark / NVIDIA GB10）** | 對 Hibana 移植的影響 |
|---|---|---|---|
| **Host 與記憶體架構** | `x86_64` + 獨立 **96 GB GDDR7 VRAM** | `aarch64`（Grace CPU）+ **128 GB 統一 LPDDR5X** | 需分離 GPU VRAM 與 Host RAM 規劃；零拷貝統一指標（如 SSD tier）無法直接沿用 |
| **記憶體頻寬** | 高頻寬獨立 GDDR7（GB202 家族級別，約 ~1.8 TB/s 等級） | ~**273 GB/s** 統一記憶體 | 頻寬差約 6 倍；GB10 為節省頻寬採用的有損策略（expert sharing、3-bit 權重）在 G4 不一定必要 |
| **SM 數量** | 高密度大型晶片（GB202 工作站級，公開規格約 188 SM；未實機驗證） | **48 SM** | 針對 48 SM 調整的波次切分（如 `verify_attn_cuda.py`、`verify_norm.py`）在 G4 可正常執行但可能未達最佳化 |
| **Tensor Core 與指令集** | 5th-gen Tensor Core、warp-level `mma.sync`、FP8/NVFP4、無 `tcgen05`/TMEM、無 `cvt.rs`、單 block 上限 99 KB（101,376 bytes）SMEM | **同左**（同屬 `sm_12x`） | 核心算子語意與數值行為相容 |
| **CUDA 編譯目標** | `sm_120` / `sm_120a` | `sm_121` / `sm_121a` | `sm_120a` 與 `sm_121a` 專屬目標互不相容，跨架構執行可能觸發 `illegal instruction`，必須按實際裝置編譯 |

---

## 3. Hibana 程式碼逐檔盤點（Audit）

### 3.1 已相容或預設共用 SM 12.0 / SM 12.1 的模組

| 模組／檔案 | 現況說明 | 佐證位置 |
|---|---|---|
| **FlashInfer NVFP4 MoE** | 使用 `cutlass_fused_moe` 與 SM120 128×4 block-scale swizzle layout（`swizzle_block_scales_batched`） | [moe.py](../hibana/model/flashnext/moe.py) |
| **NVFP4 量化（Triton）** | 使用 PTX `cvt.rn.satfinite.e2m1x2.f32` 與 SM120 swizzled layout | [nvfp4_quant.py](../hibana/kernels/nvfp4_quant.py) |
| **NVFP4 / FP8 GEMM 派送** | 呼叫 FlashInfer `get_gemm_sm120_module_cutlass_fp4` 與 `DenseGemmKernel`（`dense_blockscaled_gemm_sm120_b12x`） | [prefill_gemm.py](../hibana/kernels/prefill_gemm.py)、[verify_gemm.py](../hibana/kernels/verify_gemm.py) |
| **GDN Prefill（CuTe）** | `_sm12x()` 明確接受 `(12, 0)` 與 `(12, 1)`，否則自動退回 Triton | [gdn_prefill.py](../hibana/kernels/gdn_prefill.py) |
| **FP8 GEMV / GDN Verify / W3 GEMM / IQ2 MoE** | 支援 SM120/SM121；`iq2_moe.py` 明確允許 `((12, 0), (12, 1))`；`w3_gemm.cu` 檢查 SM120 99 KB SMEM 上限 | [fp8_gemv.cu](../hibana/kernels/csrc/fp8_gemv.cu)、[gdn_verify.cu](../hibana/kernels/csrc/gdn_verify.cu)、[w3_gemm.cu](../hibana/kernels/csrc/w3_gemm.cu)、[iq2_moe.py](../hibana/kernels/iq2_moe.py) |

### 3.2 硬鎖 GB10 / SM 12.1 / `aarch64` 的阻斷點（須修改）

| 類別 | 檔案 | 具體阻斷邏輯 | 移植處理方向 |
|---|---|---|---|
| **打包與依賴** | [pyproject.toml](../pyproject.toml) | `environments = ["sys_platform == 'linux' and platform_machine == 'aarch64'"]`；`gb10` 依賴群組綁定 `torch==2.13.0+cu130`、`flashinfer-python==0.6.17`、`triton==3.8.0` | 放寬 `environments` 支援 `x86_64`，新增獨立 G4 constraint 檔與群組 |
| **硬體常數** | [gb10.py](../hibana/hardware/gb10.py) | 寫死 `GPU_NAME = "NVIDIA GB10"`、`COMPUTE_CAPABILITY = (12, 1)`、`UNIFIED_PHYSICAL_MEMORY = True` | 抽象為可切換硬體設定檔（GB10 統一記憶體 vs 獨立 VRAM GPU） |
| **啟動預檢** | [preflight.py](../hibana/launch/preflight.py)、[target.py](../hibana/target.py) | `check_host()` 與 `Target.check()` 強制要求 `aarch64`、`NVIDIA GB10 SM 12.1`、Driver ≥ 580、Host RAM ≥ 120 GB、`/usr/local/cuda/bin/nvcc` | 依硬體模式分流檢查：獨立顯存模式檢查 `x86_64`/CUDA 與 VRAM，不強迫 120 GB Host RAM |
| **記憶體防護** | [guard.py](../hibana/launch/guard.py) | 僅監控 `/proc/meminfo` 的 `MemAvailable` | 保留 Host RAM 監控（防 PLE/load OOM），獨立顯存模式另納 VRAM 預算控制 |
| **記憶體帳本與 Executor** | [ledger.py](../hibana/cache/ledger.py)、[executor.py](../hibana/engine/executor.py)、[model.py](../hibana/model/flashnext/model.py) | `Ledger` 用 `/proc/meminfo` 計算 `budget` 並乘上 `POOL_COST = 1.04`；`FlashNext.__init__` 用 `check_load_headroom(WEIGHT_LOAD_PEAK_BYTES)` 檢查 Host `MemAvailable` | 獨立顯存模式改以 `torch.cuda.mem_get_info()` 扣除 `VRAM floor` 規劃 KV/State pool；Host 僅保留載入暫存檢查 |
| **SSD Prefix Cache** | [ssd.py](../hibana/cache/ssd.py)、[settings.py](../hibana/launch/settings.py) | `Staging` 利用統一記憶體零拷貝註冊 Host buffer 與 `O_DIRECT` | 獨立顯存模式預設關閉 `HIBANA_SSD=0`，若強制開啟則明確報錯拒絕 |
| **CUDA Arch 預設值** | [config.py](../hibana/engine/config.py) | `cuda_arch: str = "12.1a"` | Launcher 依偵測到的 CC 自動帶入 `12.0a`（保留 `EngineConfig()` 預設為 `"12.1a"` 以維持既有測試相容） |
| **QSA 編譯與裝置檢查** | [compression.py](../hibana/kernels/qsa/compression.py)、[query_prep.py](../hibana/kernels/qsa/query_prep.py)、[topk_pages.py](../hibana/kernels/qsa/topk_pages.py)、[score_exact.py](../hibana/kernels/qsa/score_exact.py)、[indexer.py](../hibana/model/flashnext/indexer.py) | 硬編 `-gencode=arch=compute_121,code=sm_121` 且多處檢查 `!= (12, 1)`（註：`indexer.py` 目前也僅支援 `(24, 2, 256)` 幾何，Qwen4 `(16, 2, 256)` 本來就走 `original` 路徑） | 依 `get_device_capability()` 動態產生 `sm_120`/`sm_121` 編譯旗標，檢查放寬至 `((12, 0), (12, 1))` |
| **其餘 `(12, 1)` 限定加速** | [flashnext_fused.py](../hibana/kernels/flashnext_fused.py)、[mlp_fusion.py](../hibana/kernels/mlp_fusion.py)、[mamba2.py](../hibana/kernels/mamba2.py) | `inject_splits`（cuBLAS split-K 位元對位）與部分融合路徑檢查 `== (12, 1)` | 保留為 `(12, 1)` 限定，於 SM 12.0 安全退回標準 cuBLAS／基準路徑（待實測對位後再考慮放寬） |

---

## 4. Qwen4-35B-A3B 在 G4（96 GB VRAM）的記憶體與 I/O 規劃

依據 [qwen4.md](../docs/qwen4.md) 與 [hibana/model/qwen4/config.py](../hibana/model/qwen4/config.py) 的幾何與量化配置（40 層、256 routed experts top-8、PLE 10M × 16 heads × 128 B FP8）：

| 配置模式 | 項目明細（估算） | VRAM 佔用（約略） | 剩餘可用於 KV / State / 餘裕 |
|---|---|---|---|
| **標準模式（PLE 放 Host mmap/preadv2）** | NVFP4 專家（~18 GB）+ Trunk/Embed/Head（BF16 ~4 GB，另加 PLE/Embed/Head 約 ~4–6 GB 視精確型別）+ DFlash2（~1–2 GB）+ Workspaces/Graphs/Activations（~4–5 GB） | **~28–31 GB** | **~65 GB** |
| **VRAM Resident PLE 模式（推薦探索）** | 上述項目 + 完整 PLE FP8 查表（10M × 16 × 128 B ≈ 20.5 GB）常駐 VRAM | **~49–52 GB** | **~44 GB** |

- **為何推薦 Single-GPU Resident PLE**：目前 [ple.py](../hibana/model/flashnext/ple.py) 的 `ResidentRows` 僅在 `tp.size > 1` 啟用；單卡走 `PleTable.gather()` 透過 `preadv2` 從磁碟/OS page cache 讀取隨機 16 rows/token。Colab 的虛擬化磁碟隨機 IOPS 遠低於本機 NVMe，且系統 RAM 若不足以長期留住 20+ GB page cache，decode 會被 I/O 拖慢。G4 擁有 96 GB VRAM，將 PLE 表整份常駐 VRAM 後仍剩 ~44 GB（搭配 Qwen4 原生 NVFP4 KV cache，足夠支撐極長上下文與多並發）。

---

## 5. 已知風險與待驗證項目

1. **Colab G4 Driver 與 CUDA Toolkit 版本未知**：[pyproject.toml](../pyproject.toml) 鎖定 `torch==2.13.0+cu130` 與 `flashinfer-jit-cache==0.6.17+cu130`；需先於實機確認 Colab G4 的 NVIDIA Driver 是否 ≥ 580、是否附帶 CUDA 13 `nvcc`，以及 `uv` 在 `x86_64` 下能否順利解析對應 wheel。
2. **Colab 磁碟與 Host RAM 容量未知**：`RadixArk/Qwen4-35B-A3B-NVFP4` 與 `Dflash2` 需約 47 GB 下載空間加上預留空間（建議 ≥ 60 GB 可用磁碟），且模型串流載入峰值與 PLE page cache 會使用 Host RAM。
3. **無現成 3-bit Qwen4 權重**：依 [qwen4.md](../docs/qwen4.md)，目前沒有公開的 Qwen4 3-bit 校準權重；所幸 G4 頻寬遠高於 GB10，優先驗證 `exact`（BF16 trunk + NVFP4 experts）與僅啟用 FP8 trunk 的效能即可。
