# Hibana Fork 總計畫與事實來源（SSOT）

> **Fork 定位**：將 [sharar-project/hibana](https://github.com/sharar-project/hibana) 移植並調校至 **Google Colab G4（NVIDIA RTX PRO 6000 Blackwell Server Edition，SM 12.0，96 GB GDDR7，x86_64）**，優先支援 **`Qwen4-35B-A3B`**（`hibana serve qwen4`），同時保持與上游 `main` 乾淨對齊。  
> **追蹤遠端**：`origin`（`https://github.com/yhsung/hibana`）｜ **上游遠端**：`upstream`（`https://github.com/sharar-project/hibana`）  
> **開發分支**：`g4-sm120`（`main` 維持與 `upstream/main` 一致，不做分叉改動）

---

## 全域追溯矩陣（Traceability Matrix）

| ID | 分析報告（Report） | 執行計畫（Plan） | 生命週期狀態 | 進度 / 階段 | 關鍵阻斷點（Blockers）與驗證指標 |
|---|---|---|---|---|---|
| **001** | [001-g4-sm120-feasibility-and-delta.md](reports/001-g4-sm120-feasibility-and-delta.md) | [001-g4-sm120-qwen4-port.md](plans/001-g4-sm120-qwen4-port.md) | **狀態 2**：推進中子計畫 | **10%**（Phase 0 探勘腳本已完成，待於 Colab G4 實機執行） | **Blocker**：需於實際 Colab G4 實例確認 NVIDIA Driver / CUDA 13 支援、`x86_64` wheel 解析與可用磁碟空間（≥ 60 GB）。<br>**Gate 0**：產出 `reports/002-g4-runtime-probe.md` 決定 Go/No-Go。 |

> 狀態定義：狀態 1（調研參考，無 plan）、狀態 2（推進中子計畫，有 report 與 plan 且未結案）、狀態 3（已結案閉環，測試與驗證產物全數落盤）。

---

## 分支與上游同步規範

1. **單一事實來源（SSOT）**：所有 G4 移植架構決策、進度百分比、阻斷點與實測數據均回寫本檔與對應 `reports/`、`plans/` 文件。
2. **分支隔離**：
   - `main`：僅以 `git merge --ff-only upstream/main` 追蹤上游 `sharar-project/hibana`。
   - `g4-sm120`：承載所有 G4 / SM 12.0 / Colab 相關文件、工具與程式碼修改，並推送至 `origin/g4-sm120`。
3. **文件連結檢查**：新增或修改任何 `.md` 後必須執行 `python3 tools/check_links.py` 確保無斷鏈。
4. **注意**：上游倉庫 [AGENTS.md](AGENTS.md) 規範既有追蹤檔案不留 PR/日期等歷史紀錄；本 fork 的進度追蹤統一集中在 `PLAN.md`、`plans/` 與 `reports/`，提交 PR 回上游前不應夾帶這些 fork 追蹤檔。

---

## 當前里程碑路線圖（001）

- **Phase 0（進行中）**：已建立 [tools/g4_probe.py](tools/g4_probe.py)，待於 Colab G4 實機執行以量測 Driver、CUDA、VRAM、Host RAM、磁碟與 `x86_64` wheel 相容性，紀錄於 `reports/002-g4-runtime-probe.md`（**Gate 0**）。
- **Phase 1**：`x86_64` 相依配置、`hardware` 設定檔、`preflight.py` / `target.py` / `guard.py` 分流與單元測試。
- **Phase 2**：`Ledger` / `Executor` 離散顯存池規劃、`HIBANA_SSD=0` 防呆與單元測試。
- **Phase 3**：解除 QSA 等 SM 12.1 硬鎖，於 G4 點亮 `qwen4 --exact` 與 `fast`（**Gate 3**）。
- **Phase 4**：單卡 Resident PLE（~20.5 GB FP8 常駐 VRAM）、G4 Profile 調校與 Colab 啟動腳本。
- **Phase 5**：G4 成對品質與速度基準評測（`h2h_pr.py` / `sharar-eval`），產出基準報告並結案。
