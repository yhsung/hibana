# 001：Google Colab G4（SM 12.0）移植與 Qwen4-35B-A3B 部署計畫

> **依據報告**：[001-g4-sm120-feasibility-and-delta.md](../reports/001-g4-sm120-feasibility-and-delta.md)  
> **追蹤分支**：`g4-sm120`（`origin`: `yhsung/hibana`，同步上游 `upstream`: `sharar-project/hibana`）  
> **目標模型**：`qwen4`（`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`）

---

## 里程碑總覽與關卡（Gates）

| 階段 | 目標 | 關鍵交付物 | 驗收關卡（Go/No-Go） |
|---|---|---|---|
| **Phase 0** | Colab G4 實機環境探勘 | `tools/g4_probe.py`、`reports/002-g4-runtime-probe.md` | **Gate 0**：Driver/CUDA 可支援目標 PyTorch/FlashInfer wheel，且可用磁碟 ≥ 60 GB |
| **Phase 1** | `x86_64` 相依、硬體設定檔與預檢分流 | `pyproject.toml`、`constraints/g4-cu130.txt`、硬體設定檔與 `preflight.py` | **Gate 1**：`uv run pytest tests/unit`（含新增測試）全綠 |
| **Phase 2** | 獨立顯存帳本（VRAM Ledger）與 SSD Tier 隔離 | `ledger.py`、`executor.py`、`model.py`、`ssd.py` 支援離散顯存 | **Gate 2**：離散 VRAM 與 GB10 統一記憶體雙模式單元測試全綠 |
| **Phase 3** | SM 12.0 Kernel 解鎖與 `qwen4` 首次點亮 | QSA 動態 `-gencode`、`HIBANA_CUDA_ARCH=12.0a`、`qwen4` 服務啟動 | **Gate 3**：`qwen4 --exact` 與 `fast` 在 G4 通過 API smoke test 與相關 GPU 測試 |
| **Phase 4** | G4 專屬最佳化與 Colab 託管體驗 | 單卡 Resident PLE、G4 Profile 調校、`tools/colab_g4_bootstrap.sh` | **Gate 4**：PLE 常駐 VRAM 正常運作、無磁碟 I/O 瓶頸、可一鍵啟動與通道對外 |
| **Phase 5** | 基準測試結案與上游同步機制 | `reports/003-g4-qwen4-benchmark.md`、`h2h_pr.py` / `sharar-eval` 數據 | **Gate 5**：成對品質與速度數據落盤，驗證基準線可重現 |

---

## Phase 0：Colab G4 實機環境探勘（Go/No-Go Gate 0）

### 目的
在修改任何核心程式碼前，取得 Colab G4 實機的精確軟硬體參數，避免編譯或套件依賴方向錯誤。

### 工作項目
1. 新增無外部相依的探勘腳本 `tools/g4_probe.py`，在 Colab G4 執行並輸出以下資訊：
   - CPU 架構（`uname -m`）、核心數、Host RAM（`/proc/meminfo` `MemTotal` / `MemAvailable`）
   - `nvidia-smi`：GPU 名稱、Compute Capability、Driver 版本、總 VRAM 與可用 VRAM、SM 數量與 L2 快取大小（透過 CUDA/ctypes 或 PyTorch 查詢）
   - CUDA Toolkit：`/usr/local/cuda/bin/nvcc --version`、系統路徑與 `ninja` / `g++` 版本
   - 磁碟空間與 I/O：`df -h`（確認 `/content` 或掛載磁碟可用空間是否 ≥ 60 GB）及小檔隨機讀取延遲測試
   - Python / Wheel 相容性測試：`uv` 與 `x86_64` 平台上 `torch==2.13.0+cu130`、`flashinfer-python==0.6.17`、`flashinfer-jit-cache==0.6.17+cu130`、`triton==3.8.0` 是否可正常解析安裝
2. 將實機回傳結果整理為 `reports/002-g4-runtime-probe.md`。

### Gate 0 決策條件
- **Go**：Driver 與 CUDA Toolkit 支援 CUDA 13.0（或可取得與 FlashInfer / NVFP4 MoE 相容的 CUDA 12.x 替代鎖定組合），且可配置 ≥ 60 GB 磁碟空間（含 Google Drive / 臨時磁碟）。
- **No-Go / 轉向**：若 Colab G4 Driver 過舊無法執行 CUDA 13 且無相容 `cutlass_fused_moe` wheel，則記錄限制並停止移植，改採 vLLM / SGLang 方案。

---

## Phase 1：`x86_64` 封裝、硬體設定檔與預檢分流

### 目的
讓 Hibana 在保有 100% GB10 原生行為與既有測試相容的前提下，支援 `x86_64` 與離散顯存（Discrete VRAM）NVIDIA GPU 的安裝與啟動預檢。

### 預計修改／新增檔案
- [pyproject.toml](../pyproject.toml)：
  - `[tool.uv] environments` 擴充支援 `sys_platform == 'linux' and (platform_machine == 'aarch64' or platform_machine == 'x86_64')`。
  - 依 Phase 0 結果新增 G4/x86_64 相依群組與 `constraints/g4-cu130.txt`（維持 `constraints/gb10-cu130.txt` 不變）。
- `hibana/hardware/profile.py`（或擴充 [gb10.py](../hibana/hardware/gb10.py)）：
  - 定義硬體設定介面（區分 `unified_memory: bool`、`expected_cc`、`host_floor_kib`、`vram_floor_kib`）。
- [hibana/engine/config.py](../hibana/engine/config.py)：
  - 保留 `EngineConfig.cuda_arch` 預設 `"12.1a"` 以維持 [test_engine_config.py](../tests/unit/test_engine_config.py) 契約；新增 `vram_floor_gib`（對應 `HIBANA_VRAM_FLOOR_GIB`，預設 `4.0`）與 `hardware_mode`（`auto` / `gb10` / `discrete`）。
- [hibana/launch/preflight.py](../hibana/launch/preflight.py) 與 [hibana/target.py](../hibana/target.py)：
  - 偵測 GPU 為 `SM 12.0` + `x86_64`（或明確指定離散模式）時，免除 `aarch64` 與 `NVIDIA GB10` 檢查；改驗證 CUDA Toolkit、`nvcc`、`VRAM` 容量與下載暫存所需 Host RAM／磁碟空間。
  - Launcher（`hibana/launch/settings.py` / `run.py`）在偵測到 SM 12.0 且未顯式設定 `HIBANA_CUDA_ARCH` 時，自動注入 `HIBANA_CUDA_ARCH=12.0a`。
- [hibana/launch/guard.py](../hibana/launch/guard.py)：
  - 離散顯存模式下，保留對 Host RAM 低水位保護（避免 PLE mmap 與重量載入期間擠爆 Colab Host RAM），但不將 GPU VRAM 誤計入 Host `MemAvailable`。
- 單元測試：擴充 [test_engine_config.py](../tests/unit/test_engine_config.py) 與 [test_target.py](../tests/unit/test_target.py)。

### 驗證指令
```bash
uv run pytest tests/unit
python3 tools/check_links.py
```

---

## Phase 2：離散 VRAM 帳本與 SSD Tier 隔離

### 目的
將「統一記憶體單池」預算模型拆分為「GPU VRAM Pool 規劃」與「Host RAM 載入暫存檢查」雙軌制，確保 G4 的 96 GB VRAM 能準確分配給權重、KV Cache、GDN State 與 CUDA Graphs。

### 預計修改檔案
- [hibana/cache/ledger.py](../hibana/cache/ledger.py)：
  - 新增 `vram_available_bytes()`（呼叫 `torch.cuda.mem_get_info()`）。
  - 離散顯存模式下，`Ledger.plan()` 改以 GPU 可用 VRAM 扣除 `vram_floor_bytes`、`future_bytes` 與 `PLAN_SLACK_BYTES` 計算 KV/State pool 容量；統一記憶體模式下 `POOL_COST = 1.04` 邏輯保持不變，離散顯存模式設為 `1.0`（或實測保留值）。
- [hibana/engine/executor.py](../hibana/engine/executor.py)：
  - 離散顯存模式下，`check_load_headroom` 改以剩餘 VRAM 檢查 pool 與後續配置；Host `MemAvailable` 僅檢查 `PleTable` 與 staging 緩衝需求。
- [hibana/model/flashnext/model.py](../hibana/model/flashnext/model.py)：
  - `FlashNext.__init__` 載入前檢查區分 VRAM 需求（權重 + workspace）與 Host RAM 峰值需求（單層 shard staging）。
- [hibana/launch/settings.py](../hibana/launch/settings.py) 與 [hibana/cache/ssd.py](../hibana/cache/ssd.py)：
  - 離散顯存模式下預設 `HIBANA_SSD=0`；若使用者強制啟用 `HIBANA_SSD=1`，立即拋出明確 `ValueError`（說明 `Staging` 依賴統一記憶體零拷貝指標，尚不支援離散顯存 GPU）。

### 驗證指令
- 新增 unit tests（mock `torch.cuda.mem_get_info()` 與 `/proc/meminfo`），驗證 GB10 與 G4（96 GB VRAM / 有限 Host RAM）雙路徑的池化尺寸計算與 SSD 防呆。
- 執行 `uv run pytest tests/unit`。

---

## Phase 3：SM 12.0 Kernel 解鎖與 Qwen4 首次點亮（Gate 3）

### 目的
解除程式碼內多餘的 `(12, 1)` 硬鎖，並在 Colab G4 上成功啟動 `hibana serve qwen4`（先驗證 `exact`，再進 `fast`）。

### 預計修改檔案
- [hibana/kernels/qsa/compression.py](../hibana/kernels/qsa/compression.py)、[query_prep.py](../hibana/kernels/qsa/query_prep.py)、[topk_pages.py](../hibana/kernels/qsa/topk_pages.py)、[score_exact.py](../hibana/kernels/qsa/score_exact.py)：
  - 將硬編碼的 `'-gencode=arch=compute_121,code=sm_121'` 改為依執行期 `torch.cuda.get_device_capability()` 產生對應旗標（`(12, 0)` → `compute_120`/`sm_120`；`(12, 1)` → `compute_121`/`sm_121`）。
  - 將 `!= (12, 1)` 檢查放寬至 `not in ((12, 0), (12, 1))`。
  - 針對 QSA `tvm_ffi` JIT cache 目錄與名稱加入 arch suffix，避免快取汙染。
- [hibana/model/flashnext/indexer.py](../hibana/model/flashnext/indexer.py)：
  - 裝置能力檢查放寬至 `((12, 0), (12, 1))`（註：Qwen4 幾何為 `(16, 2, 256)`，與 `Flash-Next` 的 `(24, 2, 256)` 不同，預設仍走 `original` 路徑）。
- **保持不改（安全退回）**：
  - [hibana/kernels/flashnext_fused.py](../hibana/kernels/flashnext_fused.py) 的 `inject_splits()` 維持 `(12, 1)` 限定（SM 12.0 自動退回標準 cuBLAS GEMM，避免錯誤的 split-K 位元對位假設）。
  - [hibana/kernels/mlp_fusion.py](../hibana/kernels/mlp_fusion.py) 與 [hibana/kernels/mamba2.py](../hibana/kernels/mamba2.py) 維持 `(12, 1)` 限定直到實測驗證。

### G4 實機點亮順序（Gate 3）
1. **基準點亮（無失真）**：
   ```bash
   HIBANA_CUDA_ARCH=12.0a HIBANA_QSA_PREFILL_BACKEND=original HIBANA_SSD=0 \
     uv run hibana serve qwen4 --exact
   ```
2. **效能設定檔驗證**：
   ```bash
   HIBANA_CUDA_ARCH=12.0a HIBANA_SSD=0 uv run hibana serve qwen4
   ```
3. **驗證項目**：
   - `/v1/chat/completions`（含 reasoning / tool call）與 `/v1/messages` smoke test。
   - 相關 GPU 算子單元測試（`HIBANA_RUN_GPU=1 uv run pytest tests/gpu` 中與 FlashNext / Qwen4 / NVFP4 / GDN / DFlash2 相關項目）。
   - 與參考輸出進行貪婪（greedy）一致性抽測。

---

## Phase 4：G4 專屬最佳化與 Colab 託管體驗

### 目的
發揮 G4 96 GB GDDR7（高頻寬、大容量獨立 VRAM）的優勢，消除 Colab 磁碟隨機讀取瓶頸並提供可重複的託管腳本。

### 工作項目
1. **單卡 Resident PLE 支援（[ple.py](../hibana/model/flashnext/ple.py)）**：
   - 放寬 `ResidentRows` 僅限 `tp.size > 1` 的限制，允許單卡在 `HIBANA_PLE_RESIDENT=1`（離散顯存且 VRAM 餘裕足夠時自動啟用）將整個 ~20.5 GB FP8 PLE 表載入 VRAM（免去 `all_gather`，直接 `index_select`）。
   - 更新 `FlashNext` / `Ledger` 預算：將 Resident PLE 大小計入啟動常駐 VRAM，確保不會擠壓 KV/State pool 至 OOM。
2. **G4 Serving Profile 調校**：
   - 實測比較 `exact`（BF16 trunk + 全量 8/256 NVFP4 experts + DFlash2）與 `fast`（FP8 trunk + expert sharing + soft accept）在 G4 上的 tok/s 與延遲差距；若 `exact` 在 1.8 TB/s GDDR7 上已足夠快，考慮為 G4 提供無須 expert sharing 的專屬預設調校。
   - 評估 `verify_attn_cuda.py` / `verify_norm.py` 針對 48 SM 的波次切分在 G4（~188 SM）上的利用率。
3. **Colab 啟動與對外連線工具**：
   - 新增 `tools/colab_g4_bootstrap.sh`（或範本 Notebook）：自動化環境設定、HF 快取路徑（支援 Colab 本地 NVMe 與 Google Drive 持久化快取）、健康檢查與反向代理／SSH tunnel 暴露 `/v1` 與 Anthropic Messages API。

---

## Phase 5：基準測試結案與上游同步機制

### 目的
完成品質與速度的量化結案，並維持 `yhsung/hibana` 與 `sharar-project/hibana` 之間清晰可追溯的同步流程。

### 工作項目
1. **基準評測**：
   - 使用 `tools/h2h_pr.py`（並視需要結合 `sharar-eval`）於 Colab G4 量測 `qwen4` 在 `exact` / `fast`（含 Resident PLE 開／關）的單路與多路吞吐量（tok/s）、TTFT、長上下文表現及 GSM8K / MMLU-Pro 品質驗證。
   - 產出 `reports/003-g4-qwen4-benchmark.md`，回寫並結案本計畫。
2. **Fork 同步紀律**：
   - `main` 分支只透過 `git fetch upstream && git merge --ff-only upstream/main` 保持與 `sharar-project/hibana` 一致。
   - 所有 G4 移植開發皆在 `g4-sm120`（或其衍生功能分支）進行，定期從 `main` rebase 或 merge，並在每次重要階段更新 [PLAN.md](../PLAN.md)。
