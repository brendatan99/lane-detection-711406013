**「Python × OpenCV × 程式」的學理、流程、重要函式**

---

# **1\) Python 與 OpenCV 在專案中的角色**

* **Python**：程式語言本體，負責把流程「串起來」──讀影片、逐幀處理、參數設定、輸出結果、接收命令列參數等。  
* **OpenCV**（cv2）：電腦視覺函式庫，提供影像處理的「工具箱」，例如：

  * 讀寫影像/影片：`cv2.VideoCapture / VideoWriter`  
  * 色彩空間轉換：`cvtColor`（RGB↔HSV/HLS/GRAY）  
    邊緣與梯度：`Sobel`  
  * 形態學運算（去雜訊）：`morphologyEx`（OPEN/CLOSE/ERODE/DILATE）  
    透視變換：`getPerspectiveTransform, warpPerspective`  
  * 幾何繪圖：`polylines, fillPoly, addWeighted`

把 Python 想成「指揮」，OpenCV 是「工兵部隊」。

---

# **2\) 影像處理基礎（實作）**

1. **色彩空間**：RGB 對人類友好，但做檢測不穩定；我們改用：  
   * **HSV**：在這裡抓「黃色」車道線（H 範圍約 15–35 度）。  
     **HLS**：取 **L**（亮度）通道，抓「白色」車道線（高亮區）。  
2. **邊緣/梯度（Sobel X）**：偵測「垂直邊」變化（與車道線方向相容），可補色彩判斷不足的部分。  
3. **二值化**：把上述條件（黃/白/邊緣）合成黑白影像（255=可能是線，0=背景），方便後續幾何搜尋。  
4. **形態學運算**：  
   * **Close**（先膨脹再侵蝕）把斷裂的小洞補起來；  
   * **Open**（先侵蝕再膨脹）去掉零星小點雜訊。  
5. **對比增強（CLAHE）**：在 HLS 的 L 通道做自適應直方圖均衡，壓抑陰影/高光，讓二值化更穩。  
---

# **3\) 整體流程（以 v4 最終版為例）**

對影片的每一幀，重複下列步驟：

1. **前處理**：RGB→HLS/HSV/GRAY，做 CLAHE；計算黃/白遮罩 \+ SobelX，合併後做形態學清理 → 得到「二值圖」。  
   **透視轉換（鳥瞰圖）**：把地面梯形 ROI 投影到矩形視角（上窄下寬 → 上下平行），讓車道線近似為兩條垂直的曲線，好搜尋、好擬合。  
   * 用 `getPerspectiveTransform + warpPerspective`。  
   * v4 會讓 **ROI 中心小幅跟隨上一幀中心**，避免後段吃到路肩/護欄。

2. **車道線搜尋與追蹤**：  
   * **初始化**（或前一幀失敗）：**Sliding Window**  
      對鳥瞰二值圖做**底部直方圖**，找左右峰值當起點，往上滑窗蒐集像素，分別用二次多項式擬合出左/右線。  
   * **追蹤**：有了上次的多項式，就在「上次曲線 ± margin」窄帶內找新像素（`search around poly`），更快更穩；若失敗再回到 sliding window。  
3. **穩定化與健全性檢查（v4 的關鍵）**：  
   * **車道寬先驗 \+ EMA 平滑**：  
      由左右曲線在底部的 x 差得到「像素寬」，做指數平均（EMA）。若只見一側，用「寬度先驗」**平移**出另一側。  
   * **可靠度評分**：計算窄帶內的**支持像素數**，以及左右**曲率比值**。過低或過大 → 視為不可靠。  
   * **變化上限**：限制每幀寬度變動（±8%）、中心位移（±40 像素），避免跳太遠。  
   * **回退 last\_good**：當前幀不可靠時，用「上一個可信解」暫代。

4. **可視化**：  
   * 在鳥瞰平面上，以**車道中心 ±（半寬×比例）做內縮填色**（綠色），避免過寬；再畫**中心紅線**。  
   * 逆向透視回原相機視角（`warpPerspective` with inverse），與原畫面疊合。  
   * 用 **Pillow** 畫中文：左右彎曲半徑、偏移量，以及左下角的**學號/姓名**浮水印。

5. **寫回影片**：`cv2.VideoWriter` 逐幀寫出。

---

# **4\) 重要數學／幾何（直觀版）**

1. **多項式擬合（y→x）**  
    在鳥瞰座標，以 y 為自變數擬合 `x = a y^2 + b y + c`。  
   * `c` 可視為底部的 x 截距；`a, b` 描述彎曲與斜率。  
2. **曲率（Curvature）**  
    把像素換算成公尺（x 對應 3.7m/車道寬，y 對應 30m/720px），在 y=bottombound 計算曲率半徑：  
    \[ R \= \\frac{\\left(1+(2ay+b)^2\\right)^{3/2}}{|2a|} \]  
3. **偏移（Offset）**  
    以底部 y 評估左/右 x，取中心 `(x_L + x_R)/2` 與畫面中心 `W/2` 的差，再乘以 x 的像素→公尺比例，得到車輛相對車道中心的**偏移量**（正=向右）。  
---

# **5\) 為什麼「一行指令」就能完成？**

* `argparse` 讓程式接受 `-i`（輸入）與 `-o`（輸出）；我們也備好**預設路徑**。  
* `main()` 裡做三件事：  
  1. `VideoCapture` 打開影片；  
  2. while 迴圈：讀一幀 → `LaneTracker.process(frame)` → `VideoWriter.write()`；  
  3. 釋放資源、關檔。  
* **所有步驟都封裝在 `LaneTracker`**（前處理、透視、偵測/追蹤、穩定化、可視化）；使用者只需提供檔案路徑。

---

# **6\) 程式結構要點（讀碼小抄）**

* `PARAMS`：集中管理所有可調參數（ROI、margin、平滑係數、限制門檻）。  
* `apply_clahe_l / hsv_mask_yellow / white_mask_from_l / sobel_x_binary / morph_cleanup`：前處理模組化。  
* `auto_perspective_pts + warpPerspective`：建立/套用透視矩陣（含 ROI 跟隨中心的位移）。  
* `sliding_window_polyfit / search_around_poly`：初始化與追蹤兩種路徑。  
* `LaneTracker` 狀態：  
  * `left_fit/right_fit`：本幀擬合結果；`last_good_*`：可回退的穩定解。  
  * `lane_width_px`：像素寬度先驗（EMA）；`last_center_x` / `roi_shift_px`：中心/ROI 跟隨。  
* **Pillow**：`ImageFont.truetype` 指定中文字型，`ImageDraw.text` 寫中文字，不再亂碼。

---

# **7\) 參數怎麼影響結果（調參眉角）**

* **ROI**（`bottom_width/top_width/top_y`）：太寬易吃到護欄/路肩；太窄可能漏車道。  
* **margin**：越小越貼線，但噪聲多時易漏檢；越大更穩但可能含雜訊。  
* **inner\_ratio**：決定綠色區域縮多少；過小會看起來很寬，過大可能缺角。  
* **ema\_alpha / delta limits**：越小越平滑但反應較慢；太大會抖動。  
* **min\_support\_px / max\_curv\_ratio**：可靠度門檻，調高可更穩，但遇到畫面突然變差時可能「不跟」。

---

# **8\) 常見問題與排錯**

* **開不了影片**：路徑錯、檔名大小寫、中文路徑編碼；可用正斜線或雙引號包起。  
* **中文亂碼**：OpenCV 的 `putText` 不支援 CJK，所以改用 **Pillow**；字型路徑用 `msjh.ttc/msyh.ttc` 等常見中文字型。  
* **右邊一路被吃進去**：縮小 `bottom_width/top_width`、減 `margin`、提高 `white_l_min`，或放大 `min_support_px`。  
* **紅線後段飄**：調小 `center_delta_limit_px`（例如 30）、加大 `roi_follow_max_shift_px`（讓 ROI 跟更快），或提高 `lane_width_delta_limit` 的約束（例如 0.06）。

---

# **9\) 為什麼 v4 看起來比前幾版穩？**

因為把「偵測」＋「追蹤」之外，又疊了三個關鍵：

1. **先驗**（寬度）＋**補側**（只見一側也能合成另一側）；  
2. **門檻**（支持像素、曲率比）＋**回退**（last\_good）；  
3. **變化上限**＋**ROI 跟隨**（讓視窗跟著車道跑）。  
    這三層相當於「防止跳車」，特別在後段彎道、反光與護欄干擾時能把紅線拉回正中央。

---

# **10\) 延伸：若要更上一階**

* 做**相機標定**（棋盤格），把像素→公尺比例做精準標定。  
* 加入**語意分割**（Deep Learning, e.g., LaneNet/Ultra-Fast-Lane-Detection），在複雜場景更穩。  
* 引入**時間濾波器**（如 Kalman/α–β 濾波）做更強的動態平滑。

---
