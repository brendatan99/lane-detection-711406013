#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# v4: 後段穩定強化版（可靠度評分 + last_good 回退 + 變化上限 + ROI 跟隨）
import cv2, os, argparse
import numpy as np

# Pillow for 中文
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_OK = True
except Exception:
    PIL_OK = False

STUDENT_ID = "711406013"
STUDENT_NAME = "譚曉雯"

PARAMS = {
    # 前處理
    "white_l_min": 215,
    "sx_thresh": (30, 110),
    "morph_kernel": 5,
    "refine_open": True,
    "refine_kernel": 3,

    # ROI（收斂且允許微移中心）
    "roi": {"bottom_width": 0.84, "top_width": 0.10, "top_y": 0.63},
    "roi_follow_max_shift_px": 30,   # ROI 中心每幀最多跟隨位移（像素）

    # 滑窗/追蹤
    "n_windows": 9, "margin": 70, "minpix": 60,

    # 平滑/限制
    "ema_alpha": 0.12,               # 曲線 EMA
    "lane_width_px_bounds": (380, 760),
    "lane_width_ema": 0.20,
    "lane_width_delta_limit": 0.08,  # 每幀寬度最多 ±8%
    "center_delta_limit_px": 40,     # 中心位移每幀最多 ±40 px

    # 內縮填色
    "inner_ratio": 0.90,
    "min_inner_px": 6,

    # 可靠度門檻
    "min_support_px": 1500,          # 每側最少支持像素
    "max_curv_ratio": 3.0            # 左右曲率比值太離譜 → 視為不可靠
}

# ---------- utils ----------
def apply_clahe_l(img):
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS); L = hls[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    hls[:, :, 1] = clahe.apply(L); return cv2.cvtColor(hls, cv2.COLOR_HLS2BGR), hls[:, :, 1]

def hsv_mask_yellow(img, h=(15, 35), s=(80, 255), v=(80, 255)):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([h[0], s[0], v[0]], np.uint8),
                             np.array([h[1], s[1], v[1]], np.uint8))

def white_mask_from_l(L, l_min=210):
    m = np.zeros_like(L, np.uint8); m[L >= l_min] = 255; return m

def sobel_x_binary(gray, thresh=(20, 100)):
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3); sx = np.absolute(sx)
    sx = np.uint8(255 * sx / (np.max(sx) + 1e-6))
    b = np.zeros_like(sx, np.uint8); b[(sx >= thresh[0]) & (sx <= thresh[1])] = 255; return b

def morph_cleanup(binary, p=PARAMS):
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (p["morph_kernel"], p["morph_kernel"]))
    out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, ker, iterations=1)
    if p["refine_open"]:
        ker2 = cv2.getStructuringElement(cv2.MORPH_RECT, (p["refine_kernel"], p["refine_kernel"]))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, ker2, iterations=1)
    return out

def combine_binary(img, L, p=PARAMS):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return morph_cleanup(cv2.bitwise_or(cv2.bitwise_or(hsv_mask_yellow(img), white_mask_from_l(L, p["white_l_min"])),
                                        sobel_x_binary(gray, p["sx_thresh"])), p)

def auto_perspective_pts(w, h, roi, center_shift_px=0):
    bw = w * roi["bottom_width"] / 2; tw = w * roi["top_width"] / 2
    cx = w / 2 + center_shift_px
    src = np.float32([[cx - tw, h * roi["top_y"]],
                      [cx + tw, h * roi["top_y"]],
                      [cx + bw, h * 0.97],
                      [cx - bw, h * 0.97]])
    margin = int(w * 0.10)
    dst = np.float32([[margin, int(h * 0.05)],
                      [w - margin, int(h * 0.05)],
                      [w - margin, int(h * 0.95)],
                      [margin, int(h * 0.95)]])
    return src, dst

def perspective_warp(img, src, dst, inv=False):
    M = cv2.getPerspectiveTransform(src, dst) if not inv else cv2.getPerspectiveTransform(dst, src)
    return cv2.warpPerspective(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR), M

def sliding_window_polyfit(binary_warped, n_windows, margin, minpix):
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2 :, :], axis=0)
    midpoint = histogram.shape[0] // 2
    leftx_base = int(np.argmax(histogram[:midpoint]))
    rightx_base = int(np.argmax(histogram[midpoint:]) + midpoint)
    nonzero = binary_warped.nonzero(); nonzeroy = np.array(nonzero[0]); nonzerox = np.array(nonzero[1])
    window_height = int(binary_warped.shape[0] / n_windows)
    leftx_current, rightx_current = leftx_base, rightx_base
    left_lane_inds, right_lane_inds = [], []
    for _ in range(n_windows):
        y_low  = binary_warped.shape[0] - (_ + 1) * window_height
        y_high = binary_warped.shape[0] - _ * window_height
        xll, xlh = leftx_current - margin, leftx_current + margin
        xrl, xrh = rightx_current - margin, rightx_current + margin
        gl = ((nonzeroy >= y_low) & (nonzeroy < y_high) & (nonzerox >= xll) & (nonzerox < xlh)).nonzero()[0]
        gr = ((nonzeroy >= y_low) & (nonzeroy < y_high) & (nonzerox >= xrl) & (nonzerox < xrh)).nonzero()[0]
        left_lane_inds.append(gl); right_lane_inds.append(gr)
        if len(gl) > minpix: leftx_current  = int(np.mean(nonzerox[gl]))
        if len(gr) > minpix: rightx_current = int(np.mean(nonzerox[gr]))
    left_lane_inds  = np.concatenate(left_lane_inds)  if len(left_lane_inds)  else []
    right_lane_inds = np.concatenate(right_lane_inds) if len(right_lane_inds) else []
    lx, ly = nonzerox[left_lane_inds],  nonzeroy[left_lane_inds]
    rx, ry = nonzerox[right_lane_inds], nonzeroy[right_lane_inds]
    lf = np.polyfit(ly, lx, 2) if lx.size > 300 and ly.size > 300 else None
    rf = np.polyfit(ry, rx, 2) if rx.size > 300 and ry.size > 300 else None
    return lf, rf

def search_around_poly(binary_warped, left_fit, right_fit, margin):
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0]); nonzerox = np.array(nonzero[1])
    l_inds = ((nonzerox > (left_fit[0]*(nonzeroy**2) + left_fit[1]*nonzeroy + left_fit[2] - margin)) &
              (nonzerox < (left_fit[0]*(nonzeroy**2) + left_fit[1]*nonzeroy + left_fit[2] + margin)))
    r_inds = ((nonzerox > (right_fit[0]*(nonzeroy**2) + right_fit[1]*nonzeroy + right_fit[2] - margin)) &
              (nonzerox < (right_fit[0]*(nonzeroy**2) + right_fit[1]*nonzeroy + right_fit[2] + margin)))
    lx, ly = nonzerox[l_inds], nonzeroy[l_inds]
    rx, ry = nonzerox[r_inds], nonzeroy[r_inds]
    lf = np.polyfit(ly, lx, 2) if lx.size > 300 else None
    rf = np.polyfit(ry, rx, 2) if rx.size > 300 else None
    # 也回傳支持像素數（當作可靠度）
    return lf, rf, lx.size, rx.size

def get_cjk_font(size=28):
    if not PIL_OK: return None
    for p in [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msjh.ttf",
              r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\mingliu.ttc"]:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()

def draw_text_pil(bgr_img, lines, origin=(40, 40)):
    if not PIL_OK:
        out = bgr_img.copy(); y = origin[1]
        for t in lines:
            cv2.putText(out, t.encode('ascii','ignore').decode('ascii'), (origin[0], y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA); y += 40
        return out
    base = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0,0,0,0)); draw = ImageDraw.Draw(overlay)
    font = get_cjk_font(28); x0,y0 = origin; y=y0
    for t in lines: draw.text((x0,y), t, font=font, fill=(255,255,255,230)); y+=32
    return cv2.cvtColor(np.array(Image.alpha_composite(base, overlay).convert("RGB")), cv2.COLOR_RGB2BGR)

def draw_watermark(img, sid, name):
    if not PIL_OK: return img
    h, w = img.shape[:2]
    base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0,0,0,0)); draw = ImageDraw.Draw(overlay)
    font = get_cjk_font(28); pad=12
    lines = [f"學號: {sid}", f"姓名: {name}"]
    widths = [draw.textlength(t, font=font) for t in lines]
    box_w = int(max(widths)+pad*2); box_h = int(32*len(lines)+pad*2)
    x0=40; y0=h-box_h-30
    draw.rectangle([x0,y0,x0+box_w,y0+box_h], fill=(0,0,0,140))
    y=y0+pad
    for t in lines: draw.text((x0+pad,y), t, font=font, fill=(255,255,255,230)); y+=32
    return cv2.cvtColor(np.array(Image.alpha_composite(base, overlay).convert("RGB")), cv2.COLOR_RGB2BGR)

# ---------- 主追蹤器 ----------
class LaneTracker:
    def __init__(self, p):
        self.p = p
        self.left_fit = None; self.right_fit = None
        self.last_good_left = None; self.last_good_right = None
        self.lane_width_px = None
        self.last_center_x = None
        self.roi_shift_px = 0

    def poly_x(self, fit, y): return fit[0]*y*y + fit[1]*y + fit[2]

    def clamp(self, v, lo, hi): return max(lo, min(hi, v))

    def process(self, frame):
        h, w = frame.shape[:2]
        # 1) 前處理
        img_c, Lc = apply_clahe_l(frame)
        binary = combine_binary(img_c, Lc, self.p)

        # 2) 透視（ROI 中心跟前一幀中心微移）
        shift = self.clamp(self.roi_shift_px, -self.p["roi_follow_max_shift_px"], self.p["roi_follow_max_shift_px"])
        src, dst = auto_perspective_pts(w, h, self.p["roi"], center_shift_px=shift)
        bw, _ = perspective_warp(binary, src, dst, inv=False)

        # 3) 偵測/追蹤 + 可靠度
        if self.left_fit is None or self.right_fit is None:
            lf, rf = sliding_window_polyfit(bw, self.p["n_windows"], self.p["margin"], self.p["minpix"])
            lsup, rsup = 0, 0
        else:
            lf, rf, lsup, rsup = search_around_poly(bw, self.left_fit, self.right_fit, self.p["margin"])
            if lf is None or rf is None:
                lf, rf = sliding_window_polyfit(bw, self.p["n_windows"], self.p["margin"], self.p["minpix"]); lsup, rsup = 0, 0

        # 只抓到一側 → 用寬度先驗補另一側
        yb = h-1
        if lf is None and rf is None:
            lf, rf = self.last_good_left, self.last_good_right
            if lf is None or rf is None: return frame

        # 初估/平滑寬度
        def update_width(lf, rf):
            nonlocal yb
            width_now = self.poly_x(rf,yb) - self.poly_x(lf,yb)
            if width_now <= 0: return
            if self.lane_width_px is None: self.lane_width_px = width_now
            else:
                # 限制每幀變動 ±8%
                limit = self.p["lane_width_delta_limit"]
                lo = self.lane_width_px*(1-limit); hi = self.lane_width_px*(1+limit)
                width_now = self.clamp(width_now, lo, hi)
                a = self.p["lane_width_ema"]; self.lane_width_px = (1-a)*self.lane_width_px + a*width_now

        if lf is not None and rf is not None: update_width(lf, rf)
        if self.lane_width_px is None: self.lane_width_px = 550.0  # 初值（1280x720）

        if lf is None and rf is not None:
            c = self.poly_x(rf, yb) - self.lane_width_px
            lf = np.array(rf, float); lf[2] = c
        if rf is None and lf is not None:
            c = self.poly_x(lf, yb) + self.lane_width_px
            rf = np.array(lf, float); rf[2] = c

        # 幾何/可靠度檢查
        lxb, rxb = self.poly_x(lf,yb), self.poly_x(rf,yb)
        if rxb <= lxb: lf, rf, lxb, rxb = rf, lf, rxb, lxb
        width_now = rxb - lxb
        minw, maxw = self.p["lane_width_px_bounds"]
        reliable = (width_now>=minw and width_now<=maxw and
                    (lsup>=self.p["min_support_px"] or self.last_good_left is not None) and
                    (rsup>=self.p["min_support_px"] or self.last_good_right is not None))

        # 曲率相近檢查
        ploty = np.linspace(0, h-1, h)
        lx = lf[0]*ploty**2 + lf[1]*ploty + lf[2]
        rx = rf[0]*ploty**2 + rf[1]*ploty + rf[2]
        ym_per_pix = 30/720.0; xm_per_pix = 3.7/max(width_now,1.0)
        lcr = np.polyfit(ploty*ym_per_pix, lx*xm_per_pix, 2)
        rcr = np.polyfit(ploty*ym_per_pix, rx*xm_per_pix, 2)
        y_eval = (h-1)*ym_per_pix
        lR = ((1 + (2*lcr[0]*y_eval + lcr[1])**2)**1.5)/(abs(2*lcr[0])+1e-6)
        rR = ((1 + (2*rcr[0]*y_eval + rcr[1])**2)**1.5)/(abs(2*rcr[0])+1e-6)
        curv_ratio = max(lR, rR) / max(1.0, min(lR, rR))
        if curv_ratio > self.p["max_curv_ratio"]: reliable = False

        # 不可靠 → 用 last_good（若有）
        if reliable:
            # EMA 平滑
            if self.left_fit  is not None:  lf = (1-self.p["ema_alpha"])*self.left_fit  + self.p["ema_alpha"]*lf
            if self.right_fit is not None:  rf = (1-self.p["ema_alpha"])*self.right_fit + self.p["ema_alpha"]*rf
            self.left_fit, self.right_fit = lf, rf
            self.last_good_left, self.last_good_right = lf, rf
        else:
            if self.last_good_left is not None and self.last_good_right is not None:
                lf, rf = self.last_good_left, self.last_good_right
            self.left_fit, self.right_fit = lf, rf  # 仍更新內部狀態以便下一幀

        # 中線與 ROI 跟隨（限制每幀中心位移）
        centerx = ( (lf[0]*ploty**2 + lf[1]*ploty + lf[2]) + (rf[0]*ploty**2 + rf[1]*ploty + rf[2]) )/2.0
        center_bottom = (lxb + rxb)/2.0
        if self.last_center_x is None: self.last_center_x = center_bottom
        delta_c = self.clamp(center_bottom - self.last_center_x, -self.p["center_delta_limit_px"], self.p["center_delta_limit_px"])
        self.last_center_x += delta_c
        self.roi_shift_px = self.clamp(self.roi_shift_px + 0.3*delta_c, -self.p["roi_follow_max_shift_px"], self.p["roi_follow_max_shift_px"])

        # 內縮填色與紅線
        half_inner = max(self.p["min_inner_px"], 0.5*self.lane_width_px*self.p["inner_ratio"])
        left_i  = centerx - half_inner; right_i = centerx + half_inner
        warp_zero = np.zeros((h,w), np.uint8); color_warp = np.dstack((warp_zero,)*3)
        pts_left  = np.array([np.transpose(np.vstack([left_i,  ploty]))]).astype(np.int32)
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_i, ploty]))) ]).astype(np.int32)
        cv2.fillPoly(color_warp, [np.hstack((pts_left, pts_right))], (0,255,0))
        cv2.polylines(color_warp, [np.array(np.transpose(np.vstack([centerx, ploty])), dtype=np.int32)], False, (0,0,255), 4)
        unwarped,_ = perspective_warp(color_warp, src, dst, inv=True)
        out = cv2.addWeighted(frame, 1.0, unwarped, 0.35, 0)

        # 文案
        offset_m = ((w/2.0) - center_bottom) * xm_per_pix
        lines = [f"R_curv(L/R):  {lR:6.1f} m  /  {rR:6.1f} m",
                 f"相對車道中心偏移:  {abs(offset_m):.2f} m（{'右' if offset_m>0 else '左'}偏）"]
        out = draw_text_pil(out, lines, (40,30))
        out = draw_watermark(out, STUDENT_ID, STUDENT_NAME)
        return out

# ---------- IO ----------
def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened(): raise RuntimeError(f"無法開啟影片: {input_path}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_path, fourcc, fps, (w,h))
    tracker = LaneTracker(PARAMS)
    while True:
        ok, frame = cap.read()
        if not ok: break
        out.write(tracker.process(frame))
    cap.release(); out.release()

if __name__ == "__main__":
    default_in  = r"C:\Users\88691\lane_demo\LaneVideo.mp4"
    default_out = r"C:\Users\88691\lane_demo\LaneVideo_out_v4.mp4"
    ap = argparse.ArgumentParser()
    ap.add_argument("-i","--input",  type=str, default=default_in)
    ap.add_argument("-o","--output", type=str, default=default_out)
    args = ap.parse_args()
    process_video(args.input, args.output)
    print("Output saved to:", args.output)
