# FinScope AI 金融儀表板

銘傳大學管理學院財務金融學系「與 Python 金融計算」期末報告。
學號 14541030，林坤翬。主標的 NVDA（輝達），基準 SPY；
多股票宇宙共 21 檔（美股 12 檔含 SPY/QQQ、台股 9 檔含 0050），
資料期間 2024-01-01 起至最新交易日。

## 如何執行

```bash
pip install requests numpy matplotlib   # yfinance 為選用，有裝會優先使用
python3 build_dashboard.py
```

執行後產生：

| 檔案 | 說明 |
|---|---|
| `index.html` | 完整儀表板（GitHub Pages 用），資料內嵌，瀏覽器直接開啟 |
| `dashboard.html` | 同上（繳交用，內容相同） |
| `data.json` | 21 檔股票快照資料（含來源與截止日標示） |
| `output/fig1_price.png` | NVDA 收盤價 + MA20/MA60（範本圖 1） |
| `output/fig2_hist.png` | NVDA 日報酬分布（範本圖 2） |
| `output/fig3_cum.png` | NVDA 累積報酬 vs SPY（範本圖 3） |
| `output/fig4_custom.png` | 自選圖：20 日滾動波動 + 回撤（範本圖 4） |
| `output/dashboard.html` | 儀表板（output 版） |
| `output/dashboard_data.json` / `.js` | 範本格式資料檔（`window.DASH`，NVDA vs SPY） |

換主標的：修改 `build_dashboard.py` 頂部設定區的 `STUDENT_ID`、`TICKER`、`BENCHMARK`、`START`。

## 功能

- 多股票總覽：ticker tape、KPI 卡、市場廣度、報酬分佈、族群平均、恐懼貪婪指數、規則式自動摘要
- 多股票總表：搜尋、台/美股篩選、欄位排序、sparkline、點選切換主標的；報酬 treemap
- 主標的深度分析：K 線 + MA20/60/120 + 成交量、RSI、MACD、期間切換、
  與基準正規化績效、回撤曲線、月報酬熱力圖
- 風險與相關性：風險–報酬散佈圖、10 檔相關性熱力圖、全宇宙統計表
- 回測實驗室：均線交叉策略，參數/成本可調，t 日訊號 t+1 執行避免未來函數
- 統計模型：邏輯迴歸預測隔日漲跌（時間切分、與基準準確率並列、混淆矩陣、係數圖）
- 多代理人訊號共識：四位規則式代理人（趨勢/動能/風險/相對強弱），非生成式 AI
- 蒙地卡羅 GBM 情境模擬（明確標示模擬資料）、投資組合實驗室（權重可調）
- 即時層：Binance BTC/ETH、Frankfurter USD/TWD、Alternative.me 恐懼貪婪指數；
  API 失敗時優雅降級顯示提示，快照圖表不受影響
- 台股紅漲綠跌／美股綠漲紅跌切換、深淺色切換、響應式版面

## 資料來源與授權

- 股票日線 OHLCV：Yahoo Finance（優先 yfinance，無 yfinance 時以 requests 呼叫
  Yahoo Finance chart API，同一資料源；台股代號加 `.TW`）。
  報酬率用 Adj Close（含除息還原），股價走勢用 Close，依課程範本規定。
  網頁所有數字皆由 Python 產生的資料檔提供，未使用亂數產生價格。
- 即時 API：Binance 公開行情（data-api.binance.vision，免金鑰）、
  Frankfurter（央行參考匯率）、Alternative.me Fear & Greed Index（依要求署名）。
- 圖表函式庫：Apache ECharts 5.5.0（Apache-2.0，建置時自 CDN 下載並
  內嵌於 HTML，離線開啟圖表仍可顯示；字體為 CDN 載入＋系統字體 fallback）；
  字體：Noto Serif TC / Noto Sans TC / IBM Plex Mono（Google Fonts）。
- 版面資訊架構參考高星開源儀表板（shadcn/ui、Tabler、OpenBB），未複製其程式碼；
  Logo 為自製 SVG。

## 真實／模擬標示

除「蒙地卡羅情境模擬」區塊（有橘色「模擬資料」標籤）外，
所有圖表皆為真實資料或其計算結果。「規則式自動摘要」與「多代理人訊號共識」
為指標門檻規則產生的文字與分數，不是生成式 AI 的觀點。

## AI 輔助開發揭露

本專案由 AI 工具輔助開發（程式碼、版面與文字草稿），
作者負責選題、檢查數值與圖表解讀；AI 對話紀錄依課程規定另行繳交。
統計模型與回測結果誠實呈現（含未優於基準的情況），非投資建議；
歷史與回測績效不代表未來表現。
