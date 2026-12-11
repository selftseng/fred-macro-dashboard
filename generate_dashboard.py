import os
import pandas as pd
import pandas_datareader.data as web
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. 設定抓取區間、快取路徑與核心指標字典
# ==========================================
FULL_START_DATE = "2007-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")
CACHE_CSV_PATH = "fred_raw_cache.csv"
INCREMENTAL_LOOKBACK_DAYS = 45

SERIES_MAP = {
    # --- 面板 1 & 流動性拆解圖：流動性與大盤（日/週頻率）---
    "WALCL": "Fed_Total_Assets_M",      # 聯準會總資產 (百萬美元)
    "WTREGEN": "TGA_Balance_M",         # 財政部一般帳戶 (百萬美元)
    "RRPONTSYD": "ON_RRP_B",            # 隔夜逆回購 (十億美元)
    "SP500": "SP500",                   # S&P 500 指數
    
    # --- 面板 2：信用風險與殖利率曲線（日頻率）---
    "BAMLH0A0HYM2": "HY_OAS",           # 高收益債信用利差 (%)
    "T10Y2Y": "Spread_10Y2Y",           # 10Y-2Y 公債殖利率利差 (%)
    
    # --- 面板 3：通膨與勞動市場（月頻率）---
    "PCEPILFE": "Core_PCE_Index",       # 核心 PCE 物價指數
    "UNRATE": "Unemployment_Rate",      # 失業率 (%)
    "SAHMREALTIME": "Sahm_Rule",        # 薩姆規則衰退指標 (百分比點)
    
    # --- 面板 4：實質與名目利率定價之錨（日頻率）---
    "DFII10": "Real_Yield_10Y",         # 10年期 TIPS 實質利率 (%)
    "DGS10": "Nominal_Yield_10Y",       # 10年期名目公債殖利率 (%)
    
    # --- 景氣循環背景標記（月頻率，0=擴張, 1=衰退）---
    "USREC": "US_Recession"             # NBER 美國經濟衰退指標
}

def _download_series_batch(series_dict: dict, start: str, end: str) -> pd.DataFrame:
    """從 FRED 下載指定字典與時間區間的時間序列"""
    batch_df = pd.DataFrame()
    for series_id, col_name in series_dict.items():
        try:
            s = web.DataReader(series_id, "fred", start, end)
            batch_df[col_name] = s[series_id]
            print(f"[抓取成功] {series_id} ({start} ~ {end})")
        except Exception as e:
            print(f"[抓取失敗] {series_id}: {e}")
    return batch_df

def fetch_fred_data_with_cache(
    series_dict: dict,
    full_start: str,
    end: str,
    cache_path: str = CACHE_CSV_PATH,
    lookback_days: int = INCREMENTAL_LOOKBACK_DAYS
) -> pd.DataFrame:
    """具備本地 CSV 快取與增量更新機制的 FRED 抓取函式"""
    cached_df = pd.DataFrame()
    if os.path.exists(cache_path):
        try:
            cached_df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            cached_df.index.name = "DATE"
            print(f"[快取載入] 已讀取本地快取 {cache_path}（共 {len(cached_df)} 筆）")
        except Exception as e:
            print(f"[快取警告] 讀取快取失敗，將重新建立完整快取：{e}")
            cached_df = pd.DataFrame()

    if cached_df.empty:
        print(f"[完整抓取] 首次執行，下載 {full_start} 至 {end} 完整歷史資料...")
        merged_df = _download_series_batch(series_dict, full_start, end)
    else:
        existing_series = {sid: col for sid, col in series_dict.items() if col in cached_df.columns}
        new_series = {sid: col for sid, col in series_dict.items() if col not in cached_df.columns}

        last_cached_dt = cached_df.index.max()
        inc_start_dt = max(
            last_cached_dt - pd.Timedelta(days=lookback_days),
            pd.to_datetime(full_start)
        )
        inc_start_str = inc_start_dt.strftime("%Y-%m-%d")

        print(f"[增量抓取] 僅向 FRED 請求最近 {lookback_days} 天增量區間（{inc_start_str} ~ {end}）...")
        inc_df = _download_series_batch(existing_series, inc_start_str, end)

        if new_series:
            print(f"[新指標補齊] 偵測到新增指標 {list(new_series.keys())}，補抓完整歷史...")
            new_cols_df = _download_series_batch(new_series, full_start, end)
            inc_df = inc_df.combine_first(new_cols_df)

        if not inc_df.empty:
            merged_df = inc_df.combine_first(cached_df)
        else:
            merged_df = cached_df

    merged_df = merged_df.sort_index()
    merged_df = merged_df[~merged_df.index.duplicated(keep="last")]
    merged_df.index.name = "DATE"
    merged_df.to_csv(cache_path)
    return merged_df

def extract_recession_periods(usrec_series: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """將 USREC 時間序列轉換為 (衰退起始日, 衰退結束日) 的區間列表"""
    s = usrec_series.dropna()
    if s.empty:
        return []
    
    is_rec = s == 1
    starts = s.index[is_rec & (~is_rec.shift(1, fill_value=False))]
    ends = s.index[is_rec & (~is_rec.shift(-1, fill_value=False))]
    
    periods = []
    for start_dt, end_dt in zip(starts, ends):
        end_of_month = end_dt + pd.offsets.MonthEnd(0)
        periods.append((start_dt, end_of_month))
    return periods

def calc_percentile(series: pd.Series, current_val: float) -> str:
    """計算目前數值在 2007 年至今歷史區間中所處的百分位數 (0% ~ 100%)"""
    clean_s = series.dropna()
    if clean_s.empty or pd.isna(current_val):
        return "N/A"
    pct = (clean_s <= current_val).mean() * 100
    return f"{pct:.0f}% 分位"

def format_liq_impact_badge(delta_b: float, is_net_positive_when_up: bool = True) -> str:
    """格式化近 4 週變動金額與對美股流動性的方向影響標籤"""
    if pd.isna(delta_b):
        return ""
    is_favorable = (delta_b >= 0) if is_net_positive_when_up else (delta_b <= 0)
    css_cls = "delta-good" if is_favorable else "delta-bad"
    return f'<span class="delta-pill {css_cls}">({delta_b:+,.1f}B)</span>'

def add_series_extremes(
    figure: go.Figure,
    series: pd.Series,
    row: int,
    secondary_y: bool,
    color: str,
    prefix_label: str,
    val_fmt: str,
    date_fmt: str = "%Y-%m",
    max_ay: int = -22,
    min_ay: int = 22
):
    """在指定子圖上標示時間序列的歷史最高與最低點"""
    s = series.dropna()
    if s.empty:
        return

    max_idx = s.idxmax()
    max_val = s.loc[max_idx]
    min_idx = s.idxmin()
    min_val = s.loc[min_idx]

    figure.add_trace(
        go.Scatter(
            x=[max_idx, min_idx],
            y=[max_val, min_val],
            mode="markers",
            marker=dict(
                size=8,
                symbol="diamond",
                color=color,
                line=dict(width=1.5, color="#ffffff")
            ),
            name=f"{prefix_label} 極值",
            showlegend=False,
            hovertemplate=(
                f"<b>{prefix_label} 歷史極值</b><br>"
                f"日期：%{{x|%Y-%m-%d}}<br>"
                f"數值：<b>{val_fmt}</b><extra></extra>"
            )
        ),
        row=row, col=1, secondary_y=secondary_y
    )

    figure.add_annotation(
        x=max_idx,
        y=max_val,
        text=f"高 {val_fmt.format(max_val)} ({max_idx.strftime(date_fmt)})",
        showarrow=True,
        arrowhead=2,
        arrowsize=0.8,
        arrowwidth=1.2,
        arrowcolor=color,
        ax=0,
        ay=max_ay,
        font=dict(size=10.5, color=color, family="sans-serif"),
        bgcolor="rgba(255, 255, 255, 0.85)",
        bordercolor=color,
        borderwidth=1,
        borderpad=2,
        row=row, col=1, secondary_y=secondary_y
    )

    figure.add_annotation(
        x=min_idx,
        y=min_val,
        text=f"低 {val_fmt.format(min_val)} ({min_idx.strftime(date_fmt)})",
        showarrow=True,
        arrowhead=2,
        arrowsize=0.8,
        arrowwidth=1.2,
        arrowcolor=color,
        ax=0,
        ay=min_ay,
        font=dict(size=10.5, color=color, family="sans-serif"),
        bgcolor="rgba(255, 255, 255, 0.85)",
        bordercolor=color,
        borderwidth=1,
        borderpad=2,
        row=row, col=1, secondary_y=secondary_y
    )

df = fetch_fred_data_with_cache(SERIES_MAP, FULL_START_DATE, END_DATE)

# ==========================================
# 2. 數據清洗與衍生指標計算
# ==========================================
daily_cols = [
    "Fed_Total_Assets_M", "TGA_Balance_M", "ON_RRP_B",
    "SP500", "HY_OAS", "Spread_10Y2Y", "Real_Yield_10Y", "Nominal_Yield_10Y"
]
df_daily = df[daily_cols].dropna(subset=["SP500"]).ffill()

df_daily["Fed_Assets_B"] = df_daily["Fed_Total_Assets_M"] / 1000.0
df_daily["TGA_B"] = df_daily["TGA_Balance_M"] / 1000.0

df_daily["Net_Liquidity_B"] = (
    df_daily["Fed_Assets_B"]
    - df_daily["TGA_B"]
    - df_daily["ON_RRP_B"]
)

df_daily["Net_Liq_4W_Change_B"] = df_daily["Net_Liquidity_B"].diff(20)
df_daily["Fed_Assets_4W_Chg_B"] = df_daily["Fed_Assets_B"].diff(20)
df_daily["TGA_4W_Chg_B"] = df_daily["TGA_B"].diff(20)
df_daily["ON_RRP_4W_Chg_B"] = df_daily["ON_RRP_B"].diff(20)

df_daily["Real_Yield_1M_Chg_bps"] = df_daily["Real_Yield_10Y"].diff(20) * 100
df_daily["Breakeven_10Y"] = df_daily["Nominal_Yield_10Y"] - df_daily["Real_Yield_10Y"]
df_daily = df_daily.dropna(subset=["Net_Liquidity_B"])

df_monthly = df[["Core_PCE_Index", "Unemployment_Rate", "Sahm_Rule"]].dropna(how="all").copy()
df_monthly["Core_PCE_YoY_%"] = df_monthly["Core_PCE_Index"].pct_change(periods=12) * 100

latest_pce_series = df_monthly["Core_PCE_YoY_%"].dropna()
latest_unrate_series = df_monthly["Unemployment_Rate"].dropna()
latest_sahm_series = df_monthly["Sahm_Rule"].dropna()

chart_start = df_daily.index.min()
df_monthly_plot = df_monthly[df_monthly.index >= chart_start].dropna(subset=["Core_PCE_YoY_%"])

recession_periods = extract_recession_periods(df["US_Recession"])
recession_periods = [(s, e) for s, e in recession_periods if e >= chart_start]

# ==========================================
# 3. 計算頂部風險燈號狀態邏輯
# ==========================================
latest_daily_date = df_daily.index[-1].strftime("%Y-%m-%d")
latest_fed_b = df_daily["Fed_Assets_B"].iloc[-1]
latest_tga_b = df_daily["TGA_B"].iloc[-1]
latest_rrp_b = df_daily["ON_RRP_B"].iloc[-1]
latest_liq = df_daily["Net_Liquidity_B"].iloc[-1]

latest_liq_4w = df_daily["Net_Liq_4W_Change_B"].iloc[-1]
latest_fed_4w = df_daily["Fed_Assets_4W_Chg_B"].iloc[-1]
latest_tga_4w = df_daily["TGA_4W_Chg_B"].iloc[-1]
latest_rrp_4w = df_daily["ON_RRP_4W_Chg_B"].iloc[-1]

latest_sp500 = df_daily["SP500"].iloc[-1]
latest_hy = df_daily["HY_OAS"].iloc[-1]
latest_10y2y = df_daily["Spread_10Y2Y"].iloc[-1]
latest_real_yield = df_daily["Real_Yield_10Y"].iloc[-1]
latest_nominal_yield = df_daily["Nominal_Yield_10Y"].iloc[-1]
latest_breakeven = df_daily["Breakeven_10Y"].iloc[-1]
latest_real_chg_bps = df_daily["Real_Yield_1M_Chg_bps"].iloc[-1]

latest_pce = latest_pce_series.iloc[-1]
latest_pce_date = latest_pce_series.index[-1].strftime("%Y-%m")
latest_unrate = latest_unrate_series.iloc[-1]
latest_sahm = latest_sahm_series.iloc[-1]
latest_labor_date = latest_sahm_series.index[-1].strftime("%Y-%m")

pct_liq = calc_percentile(df_daily["Net_Liquidity_B"], latest_liq)
pct_real_yield = calc_percentile(df_daily["Real_Yield_10Y"], latest_real_yield)
pct_hy = calc_percentile(df_daily["HY_OAS"], latest_hy)
pct_10y2y = calc_percentile(df_daily["Spread_10Y2Y"], latest_10y2y)
pct_pce = calc_percentile(latest_pce_series, latest_pce)
pct_sahm = calc_percentile(latest_sahm_series, latest_sahm)

fed_4w_html = format_liq_impact_badge(latest_fed_4w, is_net_positive_when_up=True)
tga_4w_html = format_liq_impact_badge(latest_tga_4w, is_net_positive_when_up=False)
rrp_4w_html = format_liq_impact_badge(latest_rrp_4w, is_net_positive_when_up=False)
net_4w_html = format_liq_impact_badge(latest_liq_4w, is_net_positive_when_up=True)

def evaluate_status_cards() -> list[dict]:
    """依據總經閾值判定各項指標燈號"""
    cards = []

    if latest_liq_4w >= 50:
        liq_status, liq_badge = "green", "流動性擴張"
    elif latest_liq_4w > -100:
        liq_status, liq_badge = "yellow", "流動性持平"
    else:
        liq_status, liq_badge = "red", "流動性緊縮"
    cards.append({
        "title": "美股淨流動性 (Net Liq)",
        "value": f"${latest_liq:,.1f}B",
        "sub": f"近 4 週 {latest_liq_4w:+,.1f}B ｜ 歷史 {pct_liq}",
        "status": liq_status,
        "badge": liq_badge
    })

    if latest_real_yield < 1.50:
        ry_status, ry_badge = "green", "實質利率寬鬆"
    elif latest_real_yield < 2.25:
        ry_status, ry_badge = "yellow", "限制性區間"
    else:
        ry_status, ry_badge = "red", "實質利率緊縮警戒"
    cards.append({
        "title": "10Y TIPS 實質利率 (DFII10)",
        "value": f"{latest_real_yield:.2f}%",
        "sub": f"名目 {latest_nominal_yield:.2f}% ｜ 近1月 {latest_real_chg_bps:+.0f} bps ｜ 歷史 {pct_real_yield}",
        "status": ry_status,
        "badge": ry_badge
    })

    if latest_hy < 4.0:
        hy_status, hy_badge = "green", "信用寬鬆"
    elif latest_hy < 5.5:
        hy_status, hy_badge = "yellow", "利差升溫"
    else:
        hy_status, hy_badge = "red", "信用壓力警戒"
    cards.append({
        "title": "高收益債利差 (HY OAS)",
        "value": f"{latest_hy:.2f}%",
        "sub": f"警戒線 >5.5% ｜ 歷史 {pct_hy}",
        "status": hy_status,
        "badge": hy_badge
    })

    if latest_10y2y >= 0.25:
        yc_status, yc_badge = "green", "正斜率正常"
    elif latest_10y2y >= 0:
        yc_status, yc_badge = "yellow", "倒掛剛轉正（觀察期）"
    else:
        yc_status, yc_badge = "red", "殖利率倒掛"
    cards.append({
        "title": "10Y–2Y 殖利率利差",
        "value": f"{latest_10y2y:+.2f}%",
        "sub": f"S&P 500 {latest_sp500:,.2f} ｜ 歷史 {pct_10y2y}",
        "status": yc_status,
        "badge": yc_badge
    })

    if latest_pce <= 2.3:
        pce_status, pce_badge = "green", "接近 2% 目標"
    elif latest_pce <= 3.0:
        pce_status, pce_badge = "yellow", "通膨溫和黏性"
    else:
        pce_status, pce_badge = "red", "通膨高於目標"
    cards.append({
        "title": f"核心 PCE 年增率 ({latest_pce_date})",
        "value": f"{latest_pce:.2f}%",
        "sub": f"Fed 目標 2.00% ｜ 歷史 {pct_pce}",
        "status": pce_status,
        "badge": pce_badge
    })

    if latest_sahm < 0.30:
        sahm_status, sahm_badge = "green", "就業穩健"
    elif latest_sahm < 0.50:
        sahm_status, sahm_badge = "yellow", "就業趨緩預警"
    else:
        sahm_status, sahm_badge = "red", "觸發薩姆衰退訊號"
    cards.append({
        "title": f"薩姆規則指標 ({latest_labor_date})",
        "value": f"{latest_sahm:.2f}",
        "sub": f"失業率 {latest_unrate:.1f}% (線 ≥0.50) ｜ 歷史 {pct_sahm}",
        "status": sahm_status,
        "badge": sahm_badge
    })

    return cards

status_cards = evaluate_status_cards()

# ==========================================
# 4. 建立主圖表：四面板 Plotly 互動儀表板
# ==========================================
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.055,
    row_heights=[0.31, 0.23, 0.23, 0.23],
    specs=[
        [{"secondary_y": True}],
        [{"secondary_y": True}],
        [{"secondary_y": True}],
        [{"secondary_y": False}]
    ],
    subplot_titles=(
        "<b>1. 資金流動性：美股淨流動性 vs. S&P 500</b>",
        "<b>2. 信用與景氣循環：HY OAS 利差 vs. 10Y–2Y 利差</b>",
        "<b>3. 雙重使命追蹤：核心 PCE 年增率 vs. 美國失業率</b>",
        "<b>4. 資產定價之錨：10Y 名目 vs. 10Y 實質利率 (色帶=通膨預期)</b>"
    )
)

fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["Net_Liquidity_B"],
        name="美股淨流動性 ($B)",
        mode="lines",
        line=dict(color="#0284c7", width=2),
        hovertemplate="淨流動性: <b>$%{y:,.1f}B</b><extra></extra>"
    ),
    row=1, col=1, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["SP500"],
        name="S&P 500 指數",
        mode="lines",
        line=dict(color="#ea580c", width=2),
        hovertemplate="S&P 500: <b>%{y:,.2f}</b><extra></extra>"
    ),
    row=1, col=1, secondary_y=True
)

fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["HY_OAS"],
        name="高收益債利差 HY OAS (%)",
        mode="lines",
        line=dict(color="#dc2626", width=1.8),
        hovertemplate="HY OAS: <b>%{y:.2f}%</b><extra></extra>"
    ),
    row=2, col=1, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["Spread_10Y2Y"],
        name="10Y–2Y 利差 (%)",
        mode="lines",
        line=dict(color="#16a34a", width=1.8),
        hovertemplate="10Y–2Y 利差: <b>%{y:.2f}%</b><extra></extra>"
    ),
    row=2, col=1, secondary_y=True
)

fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="#16a34a",
    opacity=0.65,
    row=2, col=1, secondary_y=True
)

fig.add_trace(
    go.Scatter(
        x=df_monthly_plot.index,
        y=df_monthly_plot["Core_PCE_YoY_%"],
        name="核心 PCE 年增率 (%)",
        mode="lines+markers",
        marker=dict(size=4),
        line=dict(color="#9333ea", width=2),
        hovertemplate="核心 PCE YoY: <b>%{y:.2f}%</b><extra></extra>"
    ),
    row=3, col=1, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=df_monthly_plot.index,
        y=df_monthly_plot["Unemployment_Rate"],
        name="失業率 (%)",
        mode="lines+markers",
        marker=dict(size=4),
        line=dict(color="#d97706", width=2),
        hovertemplate="失業率: <b>%{y:.1f}%</b><extra></extra>"
    ),
    row=3, col=1, secondary_y=True
)

fig.add_hline(
    y=2.0,
    line_dash="dash",
    line_color="#9333ea",
    opacity=0.65,
    row=3, col=1, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["Nominal_Yield_10Y"],
        name="10Y 名目殖利率 DGS10 (%)",
        mode="lines",
        line=dict(color="#0d9488", width=2),
        hovertemplate="10Y 名目殖利率: <b>%{y:.2f}%</b><extra></extra>"
    ),
    row=4, col=1, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["Real_Yield_10Y"],
        name="10Y 實質利率 DFII10 (%)",
        mode="lines",
        line=dict(color="#e11d48", width=2),
        fill="tonexty",
        fillcolor="rgba(13, 148, 136, 0.14)",
        customdata=df_daily["Breakeven_10Y"],
        hovertemplate=(
            "10Y 實質利率: <b>%{y:.2f}%</b><br>"
            "10Y 通膨預期 (Breakeven): <b>%{customdata:.2f}%</b><extra></extra>"
        )
    ),
    row=4, col=1, secondary_y=False
)

fig.add_hline(
    y=0.0,
    line_dash="dot",
    line_color="#64748b",
    opacity=0.65,
    row=4, col=1, secondary_y=False
)

EXTREME_SPECS = [
    (df_daily["Net_Liquidity_B"], 1, False, "#0284c7", "淨流動性", "${:,.0f}B", "%Y-%m"),
    (df_daily["SP500"], 1, True, "#ea580c", "S&P 500", "{:,.0f}", "%Y-%m"),
    (df_daily["HY_OAS"], 2, False, "#dc2626", "HY OAS", "{:.2f}%", "%Y-%m"),
    (df_daily["Spread_10Y2Y"], 2, True, "#16a34a", "10Y-2Y", "{:+.2f}%", "%Y-%m"),
    (df_monthly_plot["Core_PCE_YoY_%"], 3, False, "#9333ea", "核心PCE", "{:.2f}%", "%Y-%m"),
    (df_monthly_plot["Unemployment_Rate"], 3, True, "#d97706", "失業率", "{:.1f}%", "%Y-%m"),
    (df_daily["Nominal_Yield_10Y"], 4, False, "#0d9488", "10Y名目", "{:.2f}%", "%Y-%m"),
    (df_daily["Real_Yield_10Y"], 4, False, "#e11d48", "10Y實質", "{:.2f}%", "%Y-%m"),
]

for s_data, r_idx, sec_y, l_col, lbl, fmt, d_fmt in EXTREME_SPECS:
    add_series_extremes(fig, s_data, r_idx, sec_y, l_col, lbl, fmt, d_fmt)

for rec_start, rec_end in recession_periods:
    fig.add_vrect(
        x0=max(rec_start, chart_start),
        x1=rec_end,
        fillcolor="rgba(148, 163, 184, 0.22)",
        opacity=1,
        layer="below",
        line_width=0,
        row="all",
        col=1
    )

fig.add_trace(
    go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(size=12, symbol="square", color="rgba(148, 163, 184, 0.35)"),
        name="NBER 經濟衰退期 (USREC)",
        showlegend=True
    ),
    row=1, col=1
)

fig.update_layout(
    autosize=True,
    height=1280,
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0.0,
        font=dict(size=11)
    ),
    margin=dict(l=55, r=55, t=90, b=40)
)

default_end = df_daily.index.max()
default_start = default_end - pd.DateOffset(years=5)
default_start_str = default_start.strftime("%Y-%m-%d")
default_end_str = default_end.strftime("%Y-%m-%d")

fig.update_xaxes(
    range=[default_start, default_end],
    rangeselector=dict(
        buttons=list([
            dict(count=1, label="1Y", step="year", stepmode="backward"),
            dict(count=3, label="3Y", step="year", stepmode="backward"),
            dict(count=5, label="5Y", step="year", stepmode="backward"),
            dict(count=10, label="10Y", step="year", stepmode="backward"),
            dict(step="all", label="全部")
        ]),
        x=0.0,
        y=1.015,
        xanchor="left",
        yanchor="bottom"
    ),
    row=1, col=1
)

fig.update_xaxes(
    rangeslider=dict(visible=True, thickness=0.025),
    type="date",
    row=4, col=1
)

dual_axis_configs = [
    (1, "淨流動性 ($B)", "#0284c7", "S&P 500 指數", "#ea580c"),
    (2, "HY OAS 利差 (%)", "#dc2626", "10Y–2Y 利差 (%)", "#16a34a"),
    (3, "核心 PCE YoY (%)", "#9333ea", "失業率 (%)", "#d97706"),
]

for r, l_title, l_color, r_title, r_color in dual_axis_configs:
    fig.update_yaxes(
        title_text=f"<b>{l_title}</b>",
        title_font=dict(color=l_color, size=11),
        tickfont=dict(color=l_color, size=10),
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.22)",
        row=r, col=1, secondary_y=False
    )
    fig.update_yaxes(
        title_text=f"<b>{r_title}</b>",
        title_font=dict(color=r_color, size=11),
        tickfont=dict(color=r_color, size=10),
        showgrid=False,
        row=r, col=1, secondary_y=True
    )

fig.update_yaxes(
    title_text="<b>10Y 殖利率 (%)</b>",
    title_font=dict(color="#0d9488", size=11),
    tickfont=dict(color="#0d9488", size=10),
    showgrid=True,
    gridcolor="rgba(148, 163, 184, 0.22)",
    row=4, col=1, secondary_y=False
)

for annotation in fig.layout.annotations:
    if not annotation.showarrow:
        annotation.x = 0.0
        annotation.xanchor = "left"

# ==========================================
# 5. 建立獨立折疊子圖：美股淨流動性分項拆解
# ==========================================
fig_liq = make_subplots(specs=[[{"secondary_y": True}]])

fig_liq.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["Fed_Assets_B"],
        name="聯準會總資產 WALCL ($B)",
        mode="lines",
        line=dict(color="#2563eb", width=2.2),
        hovertemplate="Fed 總資產: <b>$%{y:,.1f}B</b><extra></extra>"
    ),
    secondary_y=False
)

fig_liq.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["TGA_B"],
        name="財政部一般帳戶 TGA ($B)",
        mode="lines",
        line=dict(color="#d97706", width=1.8),
        hovertemplate="TGA 餘額: <b>$%{y:,.1f}B</b><extra></extra>"
    ),
    secondary_y=True
)

fig_liq.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["ON_RRP_B"],
        name="隔夜逆回購 ON RRP ($B)",
        mode="lines",
        line=dict(color="#059669", width=1.8),
        hovertemplate="ON RRP: <b>$%{y:,.1f}B</b><extra></extra>"
    ),
    secondary_y=True
)

LIQ_EXTREME_SPECS = [
    (df_daily["Fed_Assets_B"], False, "#2563eb", "Fed 總資產", "${:,.0f}B", -22, 22),
    (df_daily["TGA_B"], True, "#d97706", "TGA 餘額", "${:,.0f}B", -24, 24),
    (df_daily["ON_RRP_B"], True, "#059669", "ON RRP", "${:,.0f}B", -20, -24),
]

for s_data, sec_y, col, lbl, fmt, m_ay, n_ay in LIQ_EXTREME_SPECS:
    add_series_extremes(
        fig_liq, s_data, row=1, secondary_y=sec_y, color=col,
        prefix_label=lbl, val_fmt=fmt, date_fmt="%Y-%m", max_ay=m_ay, min_ay=n_ay
    )

for rec_start, rec_end in recession_periods:
    fig_liq.add_vrect(
        x0=max(rec_start, chart_start),
        x1=rec_end,
        fillcolor="rgba(148, 163, 184, 0.22)",
        opacity=1,
        layer="below",
        line_width=0
    )

fig_liq.update_layout(
    autosize=True,
    height=420,
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.08,
        xanchor="left",
        x=0.0,
        font=dict(size=11)
    ),
    margin=dict(l=55, r=55, t=75, b=40),
    xaxis=dict(
        range=[default_start, default_end],
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(count=10, label="10Y", step="year", stepmode="backward"),
                dict(step="all", label="全部")
            ]),
            x=0.0,
            y=1.01,
            xanchor="left",
            yanchor="bottom"
        ),
        rangeslider=dict(visible=True, thickness=0.05),
        type="date"
    )
)

fig_liq.update_yaxes(
    title_text="<b>Fed 總資產 ($B)</b>",
    title_font=dict(color="#2563eb", size=11),
    tickfont=dict(color="#2563eb", size=10),
    showgrid=True,
    gridcolor="rgba(148, 163, 184, 0.22)",
    secondary_y=False
)

fig_liq.update_yaxes(
    title_text="<b>TGA & ON RRP ($B)</b>",
    title_font=dict(color="#059669", size=11),
    tickfont=dict(color="#059669", size=10),
    showgrid=False,
    secondary_y=True
)

# ==========================================
# 6. 組合完整 HTML 網頁（含手機緊湊高度優化）
# ==========================================
plotly_config = {
    "responsive": True,
    "displaylogo": False,
    "scrollZoom": False,
    "toImageButtonOptions": {
        "format": "png",
        "filename": f"fred_macro_charts_{latest_daily_date}",
        "scale": 3
    }
}

plotly_div = fig.to_html(
    full_html=False,
    include_plotlyjs="cdn",
    div_id="macro-plotly-chart",
    default_width="100%",
    default_height="1280px",
    config=plotly_config
)

liq_plotly_div = fig_liq.to_html(
    full_html=False,
    include_plotlyjs=False,
    div_id="liq-breakdown-chart",
    default_width="100%",
    default_height="420px",
    config={
        "responsive": True,
        "displaylogo": False,
        "scrollZoom": False,
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"fred_liquidity_breakdown_{latest_daily_date}",
            "scale": 3
        }
    }
)

cards_html = ""
for card in status_cards:
    cards_html += f"""
    <div class="card status-{card['status']}">
        <div class="card-header">
            <span class="card-title">{card['title']}</span>
            <span class="badge badge-{card['status']}">{card['badge']}</span>
        </div>
        <div class="card-value">{card['value']}</div>
        <div class="card-sub">{card['sub']}</div>
    </div>
    """

build_timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

full_html_template = f"""<!DOCTYPE html>
<html lang="zh-Hant" data-theme="light">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0">
    <title>美國總體經濟與流動性監控儀表板 (FRED)</title>
    <script src="https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js"></script>
    <style>
        :root {{
            --bg-page: #f8fafc;
            --bg-card: #ffffff;
            --bg-subtle: #f1f5f9;
            --text-main: #0f172a;
            --text-body: #334155;
            --text-muted: #64748b;
            --border-color: #e2e8f0;
            --shadow-card: 0 1px 3px rgba(0, 0, 0, 0.04);

            --green-bg: #dcfce7;
            --green-text: #166534;
            --green-border: #22c55e;
            --yellow-bg: #fef9c3;
            --yellow-text: #854d0e;
            --yellow-border: #eab308;
            --red-bg: #fee2e2;
            --red-text: #991b1b;
            --red-border: #ef4444;

            --pill-bg: #eff6ff;
            --pill-text: #2563eb;
            --code-bg: #f1f5f9;
        }}

        [data-theme="dark"] {{
            --bg-page: #0b1120;
            --bg-card: #111827;
            --bg-subtle: #1e293b;
            --text-main: #f1f5f9;
            --text-body: #cbd5e1;
            --text-muted: #94a3b8;
            --border-color: #1f2937;
            --shadow-card: 0 2px 6px rgba(0, 0, 0, 0.35);

            --green-bg: rgba(34, 197, 94, 0.16);
            --green-text: #4ade80;
            --green-border: #22c55e;
            --yellow-bg: rgba(234, 179, 8, 0.16);
            --yellow-text: #facc15;
            --yellow-border: #eab308;
            --red-bg: rgba(239, 68, 68, 0.18);
            --red-text: #f87171;
            --red-border: #ef4444;

            --pill-bg: rgba(59, 130, 246, 0.18);
            --pill-text: #60a5fa;
            --code-bg: #1e293b;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        html, body {{
            width: 100%;
            overflow-x: hidden;
            -webkit-overflow-scrolling: touch;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
            background-color: var(--bg-page);
            color: var(--text-main);
            padding: 20px;
            line-height: 1.5;
            transition: background-color 0.2s ease, color 0.2s ease;
        }}
        .container {{
            width: 100%;
            max-width: 1400px;
            margin: 0 auto;
        }}
        header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin-bottom: 18px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border-color);
        }}
        .header-left h1 {{
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-main);
        }}
        .header-left .meta {{
            font-size: 0.85rem;
            color: var(--text-muted);
            margin-top: 2px;
        }}
        .header-actions {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
        }}
        .pill-btn {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: var(--bg-card);
            color: var(--text-main);
            border: 1px solid var(--border-color);
            border-radius: 999px;
            padding: 7px 14px;
            font-size: 0.84rem;
            font-weight: 600;
            cursor: pointer;
            box-shadow: var(--shadow-card);
            transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.1s ease;
        }}
        .pill-btn:hover {{
            background: var(--bg-subtle);
        }}
        .pill-btn:active {{
            transform: scale(0.97);
        }}
        .pill-btn:disabled {{
            opacity: 0.6;
            cursor: wait;
        }}
        .pill-btn.active {{
            border-color: #3b82f6;
            color: var(--pill-text);
            background: var(--pill-bg);
        }}
        .cards-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 14px;
            margin-bottom: 20px;
        }}
        .card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: var(--shadow-card);
            border-left-width: 5px;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }}
        .card.status-green {{ border-left-color: var(--green-border); }}
        .card.status-yellow {{ border-left-color: var(--yellow-border); }}
        .card.status-red {{ border-left-color: var(--red-border); }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
        }}
        .card-title {{
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-muted);
        }}
        .badge {{
            font-size: 0.75rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 999px;
            white-space: nowrap;
        }}
        .badge-green {{ background: var(--green-bg); color: var(--green-text); }}
        .badge-yellow {{ background: var(--yellow-bg); color: var(--yellow-text); }}
        .badge-red {{ background: var(--red-bg); color: var(--red-text); }}
        .card-value {{
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 4px;
            color: var(--text-main);
        }}
        .card-sub {{
            font-size: 0.78rem;
            color: var(--text-muted);
        }}
        .chart-wrapper {{
            width: 100%;
            min-height: 1150px;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 12px;
            box-shadow: var(--shadow-card);
            overflow: hidden;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }}
        .chart-wrapper .plotly-graph-div,
        .chart-wrapper .js-plotly-plot {{
            width: 100% !important;
        }}
        @media (pointer: coarse), (max-width: 768px) {{
            .chart-wrapper .js-plotly-plot .drag,
            .chart-wrapper .js-plotly-plot .nsewdrag,
            #liq-breakdown-chart .js-plotly-plot .drag,
            #liq-breakdown-chart .js-plotly-plot .nsewdrag {{
                touch-action: pan-y !important;
            }}
        }}
        .touch-hint {{
            display: none;
            font-size: 0.74rem;
            color: var(--text-muted);
            padding: 2px 6px 4px 6px;
        }}
        @media (pointer: coarse), (max-width: 768px) {{
            .touch-hint {{
                display: block;
            }}
        }}
        details.fold-box {{
            width: 100%;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            margin-top: 18px;
            padding: 14px 18px;
            box-shadow: var(--shadow-card);
            overflow: hidden;
            transition: background-color 0.2s ease, border-color 0.2s ease;
        }}
        details.fold-box summary {{
            font-size: 0.98rem;
            font-weight: 700;
            color: var(--text-main);
            cursor: pointer;
            list-style: none;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            user-select: none;
        }}
        details.fold-box summary::-webkit-details-marker {{
            display: none;
        }}
        details.fold-box summary .summary-badge {{
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--pill-text);
            background: var(--pill-bg);
            padding: 3px 10px;
            border-radius: 999px;
        }}
        details.fold-box[open] summary .summary-badge {{
            color: var(--text-muted);
            background: var(--bg-subtle);
        }}
        .liq-summary-bar {{
            margin-top: 12px;
            padding: 10px 14px;
            background: var(--bg-subtle);
            border-radius: 8px;
            font-size: 0.84rem;
            color: var(--text-body);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px 16px;
        }}
        .liq-summary-bar strong {{
            color: var(--text-main);
        }}
        .delta-pill {{
            font-weight: 700;
            font-size: 0.80rem;
            margin-left: 2px;
        }}
        .delta-good {{
            color: var(--green-text);
        }}
        .delta-bad {{
            color: var(--red-text);
        }}
        .liq-legend-note {{
            width: 100%;
            font-size: 0.76rem;
            color: var(--text-muted);
            margin-top: 2px;
        }}
        .guide-content {{
            margin-top: 16px;
            padding-top: 14px;
            border-top: 1px solid var(--border-color);
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
            font-size: 0.88rem;
        }}
        .guide-section h3 {{
            font-size: 0.95rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 10px;
            padding-left: 8px;
            border-left: 3px solid #3b82f6;
        }}
        .guide-section ul {{
            list-style: none;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .guide-section li {{
            color: var(--text-body);
            line-height: 1.55;
        }}
        .guide-section li strong {{
            color: var(--text-main);
        }}
        .guide-section code {{
            background: var(--code-bg);
            color: var(--text-main);
            padding: 1px 5px;
            border-radius: 4px;
            font-size: 0.82rem;
        }}
        footer {{
            margin-top: 16px;
            text-align: right;
            font-size: 0.78rem;
            color: var(--text-muted);
        }}

        @media (max-width: 1024px) {{
            .cards-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
        @media (max-width: 860px) {{
            .guide-content {{
                grid-template-columns: 1fr;
            }}
        }}
        @media (max-width: 640px) {{
            body {{
                padding: 10px;
            }}
            .header-left h1 {{
                font-size: 1.2rem;
            }}
            .header-left .meta {{
                font-size: 0.75rem;
            }}
            .pill-btn {{
                padding: 6px 11px;
                font-size: 0.78rem;
            }}
            .cards-grid {{
                grid-template-columns: 1fr;
                gap: 8px;
                margin-bottom: 14px;
            }}
            .card {{
                padding: 10px 12px;
            }}
            .card-value {{
                font-size: 1.4rem;
            }}
            /* 手機版緊湊高度：將外層容器最小高度由 1120px 調降為 820px */
            .chart-wrapper {{
                padding: 6px 4px;
                min-height: 820px;
            }}
            details.fold-box {{
                padding: 12px;
            }}
        }}
    </style>
</head>
<body>
    <div id="dashboard-capture-root" class="container">
        <header>
            <div class="header-left">
                <h1>美國總體經濟與流動性監控儀表板</h1>
                <div class="meta">資料來源：St. Louis Fed (FRED) ｜ 最新日頻：{latest_daily_date} ｜ 生成：{build_timestamp}</div>
            </div>
            <div id="header-actions-bar" class="header-actions">
                <button id="reset-zoom-btn" class="pill-btn" type="button" aria-label="重設時間區間為近 5 年">
                    <span>🔄</span>
                    <span>重設 5Y</span>
                </button>
                <button id="export-png-btn" class="pill-btn" type="button" aria-label="匯出目前畫面為高解析度 PNG 圖片">
                    <span>📸</span>
                    <span id="export-png-label">匯出高解析 PNG</span>
                </button>
                <button id="extremes-toggle-btn" class="pill-btn active" type="button" aria-label="切換歷史高低點標籤">
                    <span>📌</span>
                    <span id="extremes-label">極值標籤：開</span>
                </button>
                <button id="theme-toggle-btn" class="pill-btn" type="button" aria-label="切換深色或淺色模式">
                    <span id="theme-icon">🌙</span>
                    <span id="theme-label">深色模式</span>
                </button>
            </div>
        </header>

        <section class="cards-grid">
            {cards_html}
        </section>

        <section class="chart-wrapper">
            <div class="touch-hint">💡 觸控提示：單指可順暢上下滑動瀏覽頁面；輕點折線查看數值，使用上方 1Y/3Y/5Y 按鈕切換區間。</div>
            {plotly_div}
        </section>

        <details id="liq-breakdown-details" class="fold-box">
            <summary>
                <span>美股淨流動性分項拆解：Fed 總資產 (WALCL)、TGA (WTREGEN) 與 ON RRP (RRPONTSYD)</span>
                <span id="liq-toggle-badge" class="summary-badge">＋ 展開拆解走勢圖</span>
            </summary>
            <div class="liq-summary-bar">
                <span><strong>最新公式拆解 ({latest_daily_date})：</strong></span>
                <span>Fed 總資產：<strong>${latest_fed_b:,.1f}B</strong> {fed_4w_html}</span>
                <span>− 財政部 TGA：<strong>${latest_tga_b:,.1f}B</strong> {tga_4w_html}</span>
                <span>− 隔夜逆回購 ON RRP：<strong>${latest_rrp_b:,.1f}B</strong> {rrp_4w_html}</span>
                <span>＝ 美股淨流動性：<strong>${latest_liq:,.1f}B</strong> {net_4w_html}</span>
                <div class="liq-legend-note">＊括號內為近 4 週（20 個交易日）增減變動；綠色代表向市場釋放流動性，紅色代表抽離市場流動性。</div>
            </div>
            <div style="margin-top: 10px; width: 100%; overflow: hidden;">
                {liq_plotly_div}
            </div>
        </details>

        <details id="guide-details" class="fold-box">
            <summary>
                <span>總經指標判讀邏輯與燈號閾值說明</span>
                <span id="guide-toggle-badge" class="summary-badge">＋ 展開指標判讀手冊</span>
            </summary>
            <div class="guide-content">
                <div class="guide-section">
                    <h3>一、頂部 6 張風險燈號卡片判讀</h3>
                    <ul>
                        <li><strong>1. 美股淨流動性（Fed 資產 − TGA − ON RRP）：</strong>衡量市場實際可用美元資金水位。近 4 週增加 <code>≥ $50B</code> 為綠燈（擴張）；減少逾 <code>$100B</code> 為紅燈（資金抽離）。</li>
                        <li><strong>2. 10Y TIPS 實質利率（DFII10）：</strong>扣除通膨後的無風險實質折現率。<code>&lt; 1.50%</code> 為綠燈（有利高估值成長股）；<code>≥ 2.25%</code> 為紅燈（壓抑科技股與黃金估值）。</li>
                        <li><strong>3. 高收益債利差（HY OAS）：</strong>企業信用風險溫度計。<code>&lt; 4.0%</code> 為綠燈（融資順暢）；突破 <code>5.5%</code> 為紅燈（違約風險升溫、股市易出現劇烈回檔）。</li>
                        <li><strong>4. 10Y–2Y 殖利率利差：</strong><code>≥ +0.25%</code> 為綠燈（正斜率）；<code>&lt; 0%</code> 為紅燈（倒掛緊縮）；剛由負轉正（<code>0% ~ +0.25%</code>）為黃燈，歷史上衰退常發生在轉正後的陡峭化階段。</li>
                        <li><strong>5. 核心 PCE 年增率（Core PCE YoY）：</strong>聯準會官方通膨錨點。<code>≤ 2.3%</code> 為綠燈（接近 2% 目標，具備降息空間）；<code>&gt; 3.0%</code> 為紅燈（通膨高企限制貨幣寬鬆）。</li>
                        <li><strong>6. 薩姆規則指標（Sahm Rule）：</strong>失業率 3 個月移動平均較過去 12 個月低點上升幅度。<code>&lt; 0.30</code> 為綠燈；達到 <code>≥ 0.50</code> 為紅燈（歷史上高度對應美國已步入經濟衰退）。</li>
                        <li><strong>歷史百分位數（Percentile）：</strong>副標題右側的「歷史 X% 分位」表示目前數值在 2007 年至今所有歷史資料中所處的位置（<code>100%</code> 為歷史最高點，<code>0%</code> 為歷史最低點）。</li>
                    </ul>
                </div>
                <div class="guide-section">
                    <h3>二、下方圖表面板與匯出功能說明</h3>
                    <ul>
                        <li><strong>面板 1（資金流動性 vs. S&amp;P 500）：</strong>觀察藍線（淨流動性）與橘線（大盤指數）是否同步。若 S&amp;P 500 創高但淨流動性持續下滑，代表上漲動能仰賴估值擴張而非資金推升，需留意回檔風險。</li>
                        <li><strong>面板 2（HY OAS 利差 vs. 10Y–2Y 利差）：</strong>觀察信用市場與債市預期的共振。當綠線（10Y–2Y 利差）結束倒掛並快速向上突破 <code>0%</code> 虛線，且紅線（HY OAS）同步飆升時，為典型衰退確認訊號。</li>
                        <li><strong>面板 3（核心 PCE 年增率 vs. 失業率）：</strong>追蹤聯準會「穩定物價」與「充分就業」雙重使命。理想軟著陸為紫線（核心 PCE）穩步向 <code>2.0%</code> 虛線收斂，同時棕線（失業率）維持低檔平穩。</li>
                        <li><strong>面板 4（10Y 名目殖利率 vs. 10Y TIPS 實質利率）：</strong>兩線之間的半透明填充色帶即為市場隱含的 10 年期通膨預期（Breakeven）。若名目殖利率上升主要由「紅線（實質利率）」推升，代表貨幣實質緊縮，對估值殺傷力最大。</li>
                        <li><strong>本地 CSV 增量快取機制：</strong>每次執行自動讀取 <code>fred_raw_cache.csv</code>，僅向 FRED 抓取最近 45 天增量並合併，大幅縮短執行時間。</li>
                    </ul>
                </div>
            </div>
        </details>

        <footer>
            指標代碼：WALCL, WTREGEN, RRPONTSYD, SP500, DFII10, DGS10, BAMLH0A0HYM2, T10Y2Y, PCEPILFE, UNRATE, SAHMREALTIME, USREC
        </footer>
    </div>

    <script>
        (function () {{
            const mainChartDiv = document.getElementById('macro-plotly-chart');
            const liqChartDiv = document.getElementById('liq-breakdown-chart');
            const liqDetails = document.getElementById('liq-breakdown-details');
            const liqToggleBadge = document.getElementById('liq-toggle-badge');
            const guideDetails = document.getElementById('guide-details');
            const guideToggleBadge = document.getElementById('guide-toggle-badge');

            const resetZoomBtn = document.getElementById('reset-zoom-btn');
            const exportPngBtn = document.getElementById('export-png-btn');
            const exportPngLabel = document.getElementById('export-png-label');

            const toggleBtn = document.getElementById('theme-toggle-btn');
            const themeIcon = document.getElementById('theme-icon');
            const themeLabel = document.getElementById('theme-label');
            const extremesBtn = document.getElementById('extremes-toggle-btn');
            const extremesLabel = document.getElementById('extremes-label');
            const htmlEl = document.documentElement;

            const DEFAULT_5Y_RANGE = ['{default_start_str}', '{default_end_str}'];
            let showExtremes = true;

            const lightMainColors = ['#0284c7', '#ea580c', '#dc2626', '#16a34a', '#9333ea', '#d97706', '#0d9488', '#e11d48'];
            const darkMainColors  = ['#38bdf8', '#fb923c', '#f87171', '#4ade80', '#c084fc', '#fbbf24', '#2dd4bf', '#fb7185'];

            const lightLiqColors = ['#2563eb', '#d97706', '#059669'];
            const darkLiqColors  = ['#60a5fa', '#fbbf24', '#34d399'];

            function isTouchOrMobile() {{
                return (
                    window.innerWidth <= 768 ||
                    'ontouchstart' in window ||
                    navigator.maxTouchPoints > 0
                );
            }}

            if (exportPngBtn) {{
                exportPngBtn.addEventListener('click', async function () {{
                    if (typeof html2canvas === 'undefined') {{
                        alert('截圖模組尚未載入完成，請稍後再試或使用圖表右上角的相機圖示匯出。');
                        return;
                    }}

                    const isDark = htmlEl.getAttribute('data-theme') === 'dark';
                    const bgHex = isDark ? '#0b1120' : '#f8fafc';
                    const origText = exportPngLabel.textContent;

                    exportPngBtn.disabled = true;
                    exportPngLabel.textContent = '產生高畫質圖檔中...';

                    try {{
                        const canvas = await html2canvas(document.body, {{
                            scale: 2,
                            useCORS: true,
                            backgroundColor: bgHex,
                            logging: false,
                            ignoreElements: function (el) {{
                                return el.id === 'header-actions-bar' || (el.classList && el.classList.contains('modebar'));
                            }}
                        }});

                        const link = document.createElement('a');
                        const themeSuffix = isDark ? 'dark' : 'light';
                        link.download = `US_Macro_Dashboard_{latest_daily_date}_${{themeSuffix}}.png`;
                        link.href = canvas.toDataURL('image/png');
                        document.body.appendChild(link);
                        link.click();
                        document.body.removeChild(link);
                    }} catch (err) {{
                        console.error('匯出 PNG 失敗:', err);
                        alert('匯出整頁圖片時發生錯誤，建議改用圖表右上角內建相機圖示下載。');
                    }} finally {{
                        exportPngBtn.disabled = false;
                        exportPngLabel.textContent = origText;
                    }}
                }});
            }}

            function setupDynamicYAutoscale(chartDiv, xAxisNames, axisRefLines) {{
                if (!chartDiv) return null;
                let isUpdatingY = false;
                let debounceTimer = null;

                function getVisibleXRange(explicitRange) {{
                    if (explicitRange && explicitRange.length === 2) return explicitRange;
                    const layout = chartDiv.layout || {{}};
                    for (const name of xAxisNames) {{
                        const ax = layout[name];
                        if (ax && ax.range && ax.range.length === 2) return ax.range;
                    }}
                    return null;
                }}

                function autoscale(explicitRange) {{
                    if (isUpdatingY || !chartDiv.data || !chartDiv.layout) return;
                    const range = getVisibleXRange(explicitRange);
                    if (!range) return;

                    const tMin = new Date(range[0]).getTime();
                    const tMax = new Date(range[1]).getTime();
                    if (isNaN(tMin) || isNaN(tMax) || tMin >= tMax) return;

                    const yRanges = {{}};

                    chartDiv.data.forEach(trace => {{
                        if (trace.visible === 'legendonly' || trace.visible === false) return;
                        if (!trace.x || !trace.y || trace.x.length === 0) return;

                        const yAxisKey = trace.yaxis || 'y';
                        const layoutAxisName = yAxisKey === 'y' ? 'yaxis' : 'yaxis' + yAxisKey.slice(1);

                        let minVal = Infinity;
                        let maxVal = -Infinity;

                        for (let i = 0; i < trace.x.length; i++) {{
                            const tx = new Date(trace.x[i]).getTime();
                            if (tx >= tMin && tx <= tMax) {{
                                const val = trace.y[i];
                                if (val !== null && val !== undefined && !isNaN(val)) {{
                                    if (val < minVal) minVal = val;
                                    if (val > maxVal) maxVal = val;
                                }}
                            }}
                        }}

                        if (minVal <= maxVal) {{
                            if (!yRanges[layoutAxisName]) {{
                                yRanges[layoutAxisName] = {{ min: minVal, max: maxVal }};
                            }} else {{
                                yRanges[layoutAxisName].min = Math.min(yRanges[layoutAxisName].min, minVal);
                                yRanges[layoutAxisName].max = Math.max(yRanges[layoutAxisName].max, maxVal);
                            }}
                        }}
                    }});

                    const updateObj = {{}};
                    let hasUpdates = false;

                    Object.keys(yRanges).forEach(axisName => {{
                        let {{ min, max }} = yRanges[axisName];
                        if (axisRefLines && axisRefLines[axisName] !== undefined) {{
                            const ref = axisRefLines[axisName];
                            min = Math.min(min, ref);
                            max = Math.max(max, ref);
                        }}
                        const span = max - min;
                        const pad = span > 0 ? span * 0.08 : (Math.abs(max) * 0.05 || 0.5);
                        updateObj[axisName + '.range'] = [min - pad, max + pad];
                        updateObj[axisName + '.autorange'] = false;
                        hasUpdates = true;
                    }});

                    if (hasUpdates) {{
                        isUpdatingY = true;
                        Plotly.relayout(chartDiv, updateObj).finally(() => {{
                            isUpdatingY = false;
                        }});
                    }}
                }}

                function schedule(explicitRange, delayMs = 60) {{
                    clearTimeout(debounceTimer);
                    debounceTimer = setTimeout(() => autoscale(explicitRange), delayMs);
                }}

                chartDiv.on('plotly_relayout', function (eventData) {{
                    if (isUpdatingY || !eventData) return;

                    for (const prefix of xAxisNames) {{
                        if (eventData[prefix + '.autorange']) {{
                            schedule(null, 80);
                            return;
                        }}
                    }}

                    let detectedRange = null;
                    for (const prefix of xAxisNames) {{
                        if (Array.isArray(eventData[prefix + '.range']) && eventData[prefix + '.range'].length === 2) {{
                            detectedRange = eventData[prefix + '.range'];
                            break;
                        }}
                        if (eventData[prefix + '.range[0]'] !== undefined && eventData[prefix + '.range[1]'] !== undefined) {{
                            detectedRange = [eventData[prefix + '.range[0]'], eventData[prefix + '.range[1]']];
                            break;
                        }}
                    }}

                    if (detectedRange) {{
                        schedule(detectedRange, 60);
                    }}
                }});

                chartDiv.on('plotly_restyle', function () {{
                    schedule(null, 60);
                }});

                return schedule;
            }}

            const scheduleMainAutoscale = setupDynamicYAutoscale(
                mainChartDiv,
                ['xaxis4', 'xaxis3', 'xaxis2', 'xaxis'],
                {{ 'yaxis4': 0.0, 'yaxis5': 2.0, 'yaxis7': 0.0 }}
            );

            const scheduleLiqAutoscale = setupDynamicYAutoscale(
                liqChartDiv,
                ['xaxis'],
                {{}}
            );

            // ==========================================
            // 3. 深色 / 淺色模式與手機緊湊高度自適應調整
            // ==========================================
            function applyResponsiveAndTheme(isDark) {{
                const isMobile = window.innerWidth <= 640;
                const touchMode = isTouchOrMobile();
                const fontColor = isDark ? '#e2e8f0' : '#1e293b';
                const gridColor = isDark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(148, 163, 184, 0.24)';
                const zeroLineColor = isDark ? 'rgba(148, 163, 184, 0.25)' : 'rgba(148, 163, 184, 0.35)';
                const btnBg = isDark ? '#1e293b' : '#f1f5f9';
                const btnActiveBg = isDark ? '#3b82f6' : '#cbd5e1';
                const btnFontColor = isDark ? '#f1f5f9' : '#0f172a';
                const hoverBg = isDark ? '#1e293b' : '#ffffff';
                const hoverBorder = isDark ? '#475569' : '#cbd5e1';
                const sliderBg = isDark ? '#0f172a' : '#f8fafc';
                const badgeBg = isDark ? 'rgba(15, 23, 42, 0.88)' : 'rgba(255, 255, 255, 0.85)';

                // 手機版緊湊高度與留白參數（可依喜好微調 mainHeight，例如 780 ~ 900）
                const mainHeight = isMobile ? 840 : 1280;
                const liqHeight = isMobile ? 320 : 420;
                const sideMargin = isMobile ? 36 : 55;
                const topMarginMain = isMobile ? 105 : 90;
                const topMarginLiq = isMobile ? 85 : 75;
                const bottomMargin = isMobile ? 28 : 40;
                const subTitleSize = isMobile ? 10.5 : 13;

                const targetDragMode = touchMode ? false : 'zoom';

                if (mainChartDiv && mainChartDiv.layout) {{
                    const palette = isDark ? darkMainColors : lightMainColors;
                    const breakevenFill = isDark ? 'rgba(45, 212, 191, 0.16)' : 'rgba(13, 148, 136, 0.14)';

                    const mainUpdate = {{
                        'height': mainHeight,
                        'dragmode': targetDragMode,
                        'margin.l': sideMargin,
                        'margin.r': sideMargin,
                        'margin.t': topMarginMain,
                        'margin.b': bottomMargin,
                        'font.color': fontColor,
                        'legend.font.color': fontColor,
                        'legend.font.size': isMobile ? 9.5 : 11,
                        'hoverlabel.bgcolor': hoverBg,
                        'hoverlabel.bordercolor': hoverBorder,
                        'hoverlabel.font.color': fontColor,
                        'xaxis.tickfont.color': fontColor,
                        'xaxis.linecolor': zeroLineColor,
                        'xaxis.rangeselector.bgcolor': btnBg,
                        'xaxis.rangeselector.activecolor': btnActiveBg,
                        'xaxis.rangeselector.font.color': btnFontColor,
                        'xaxis.rangeselector.font.size': isMobile ? 10 : 11,
                        'xaxis2.tickfont.color': fontColor,
                        'xaxis2.linecolor': zeroLineColor,
                        'xaxis3.tickfont.color': fontColor,
                        'xaxis3.linecolor': zeroLineColor,
                        'xaxis4.tickfont.color': fontColor,
                        'xaxis4.tickfont.size': isMobile ? 9.5 : 11,
                        'xaxis4.linecolor': zeroLineColor,
                        // 手機版隱藏底部大型 Range Slider，把垂直空間還給四個子圖
                        'xaxis4.rangeslider.visible': !isMobile,
                        'xaxis4.rangeslider.bgcolor': sliderBg,
                        'xaxis4.rangeslider.bordercolor': zeroLineColor,

                        'yaxis.gridcolor': gridColor,
                        'yaxis.title.text': isMobile ? '' : '<b>淨流動性 ($B)</b>',
                        'yaxis.title.font.color': palette[0],
                        'yaxis.tickfont.color': palette[0],
                        'yaxis.tickfont.size': isMobile ? 9 : 10,

                        'yaxis2.title.text': isMobile ? '' : '<b>S&P 500 指數</b>',
                        'yaxis2.title.font.color': palette[1],
                        'yaxis2.tickfont.color': palette[1],
                        'yaxis2.tickfont.size': isMobile ? 9 : 10,

                        'yaxis3.gridcolor': gridColor,
                        'yaxis3.title.text': isMobile ? '' : '<b>HY OAS 利差 (%)</b>',
                        'yaxis3.title.font.color': palette[2],
                        'yaxis3.tickfont.color': palette[2],
                        'yaxis3.tickfont.size': isMobile ? 9 : 10,

                        'yaxis4.title.text': isMobile ? '' : '<b>10Y–2Y 利差 (%)</b>',
                        'yaxis4.title.font.color': palette[3],
                        'yaxis4.tickfont.color': palette[3],
                        'yaxis4.tickfont.size': isMobile ? 9 : 10,

                        'yaxis5.gridcolor': gridColor,
                        'yaxis5.title.text': isMobile ? '' : '<b>核心 PCE YoY (%)</b>',
                        'yaxis5.title.font.color': palette[4],
                        'yaxis5.tickfont.color': palette[4],
                        'yaxis5.tickfont.size': isMobile ? 9 : 10,

                        'yaxis6.title.text': isMobile ? '' : '<b>失業率 (%)</b>',
                        'yaxis6.title.font.color': palette[5],
                        'yaxis6.tickfont.color': palette[5],
                        'yaxis6.tickfont.size': isMobile ? 9 : 10,

                        'yaxis7.gridcolor': gridColor,
                        'yaxis7.title.text': isMobile ? '' : '<b>10Y 殖利率 (%)</b>',
                        'yaxis7.title.font.color': palette[6],
                        'yaxis7.tickfont.color': palette[6],
                        'yaxis7.tickfont.size': isMobile ? 9 : 10
                    }};

                    if (Array.isArray(mainChartDiv.layout.annotations)) {{
                        mainChartDiv.layout.annotations.forEach((ann, idx) => {{
                            if (!ann.showarrow) {{
                                mainUpdate[`annotations[${{idx}}].font.color`] = fontColor;
                                mainUpdate[`annotations[${{idx}}].font.size`] = subTitleSize;
                            }} else {{
                                const seriesIdx = Math.floor((idx - 4) / 2);
                                const c = palette[seriesIdx] || fontColor;
                                mainUpdate[`annotations[${{idx}}].font.color`] = c;
                                mainUpdate[`annotations[${{idx}}].bordercolor`] = c;
                                mainUpdate[`annotations[${{idx}}].arrowcolor`] = c;
                                mainUpdate[`annotations[${{idx}}].bgcolor`] = badgeBg;
                                mainUpdate[`annotations[${{idx}}].visible`] = showExtremes && !isMobile;
                            }}
                        }});
                    }}

                    Plotly.restyle(mainChartDiv, {{ 'line.color': palette }}, [0, 1, 2, 3, 4, 5, 6, 7]);
                    Plotly.restyle(mainChartDiv, {{ 'fillcolor': breakevenFill }}, [7]);
                    Plotly.restyle(mainChartDiv, {{
                        'marker.color': palette,
                        'visible': showExtremes
                    }}, [8, 9, 10, 11, 12, 13, 14, 15]);

                    mainUpdate['shapes[0].line.color'] = palette[3];
                    mainUpdate['shapes[1].line.color'] = palette[4];
                    Plotly.relayout(mainChartDiv, mainUpdate).then(() => {{
                        Plotly.Plots.resize(mainChartDiv);
                    }});
                }}

                if (liqChartDiv && liqChartDiv.layout) {{
                    const liqPalette = isDark ? darkLiqColors : lightLiqColors;
                    const liqUpdate = {{
                        'height': liqHeight,
                        'dragmode': targetDragMode,
                        'margin.l': sideMargin,
                        'margin.r': sideMargin,
                        'margin.t': topMarginLiq,
                        'margin.b': bottomMargin,
                        'font.color': fontColor,
                        'legend.font.color': fontColor,
                        'legend.font.size': isMobile ? 9.5 : 11,
                        'hoverlabel.bgcolor': hoverBg,
                        'hoverlabel.bordercolor': hoverBorder,
                        'hoverlabel.font.color': fontColor,
                        'xaxis.tickfont.color': fontColor,
                        'xaxis.linecolor': zeroLineColor,
                        'xaxis.rangeselector.bgcolor': btnBg,
                        'xaxis.rangeselector.activecolor': btnActiveBg,
                        'xaxis.rangeselector.font.color': btnFontColor,
                        'xaxis.rangeslider.visible': !isMobile,
                        'xaxis.rangeslider.bgcolor': sliderBg,
                        'xaxis.rangeslider.bordercolor': zeroLineColor,
                        'yaxis.gridcolor': gridColor,
                        'yaxis.title.text': isMobile ? '' : '<b>Fed 總資產 ($B)</b>',
                        'yaxis.title.font.color': liqPalette[0],
                        'yaxis.tickfont.color': liqPalette[0],
                        'yaxis.tickfont.size': isMobile ? 9 : 10,
                        'yaxis2.title.text': isMobile ? '' : '<b>TGA & ON RRP ($B)</b>',
                        'yaxis2.title.font.color': liqPalette[2],
                        'yaxis2.tickfont.color': liqPalette[2],
                        'yaxis2.tickfont.size': isMobile ? 9 : 10
                    }};

                    if (Array.isArray(liqChartDiv.layout.annotations)) {{
                        liqChartDiv.layout.annotations.forEach((_, idx) => {{
                            const seriesIdx = Math.floor(idx / 2);
                            const c = liqPalette[seriesIdx] || fontColor;
                            liqUpdate[`annotations[${{idx}}].font.color`] = c;
                            liqUpdate[`annotations[${{idx}}].bordercolor`] = c;
                            liqUpdate[`annotations[${{idx}}].arrowcolor`] = c;
                            liqUpdate[`annotations[${{idx}}].bgcolor`] = badgeBg;
                            liqUpdate[`annotations[${{idx}}].visible`] = showExtremes && !isMobile;
                        }});
                    }}

                    Plotly.restyle(liqChartDiv, {{ 'line.color': liqPalette }}, [0, 1, 2]);
                    Plotly.restyle(liqChartDiv, {{
                        'marker.color': liqPalette,
                        'visible': showExtremes
                    }}, [3, 4, 5]);
                    Plotly.relayout(liqChartDiv, liqUpdate);
                }}
            }}

            if (resetZoomBtn) {{
                resetZoomBtn.addEventListener('click', function () {{
                    if (mainChartDiv) {{
                        Plotly.relayout(mainChartDiv, {{
                            'xaxis.range': DEFAULT_5Y_RANGE,
                            'xaxis.autorange': false
                        }});
                        if (scheduleMainAutoscale) scheduleMainAutoscale(DEFAULT_5Y_RANGE, 50);
                    }}
                    if (liqChartDiv && liqDetails && liqDetails.open) {{
                        Plotly.relayout(liqChartDiv, {{
                            'xaxis.range': DEFAULT_5Y_RANGE,
                            'xaxis.autorange': false
                        }});
                        if (scheduleLiqAutoscale) scheduleLiqAutoscale(DEFAULT_5Y_RANGE, 50);
                    }}
                }});
            }}

            function setTheme(themeName) {{
                const isDark = themeName === 'dark';
                htmlEl.setAttribute('data-theme', themeName);
                themeIcon.textContent = isDark ? '☀️' : '🌙';
                themeLabel.textContent = isDark ? '淺色模式' : '深色模式';
                try {{
                    localStorage.setItem('macro-dashboard-theme', themeName);
                }} catch (e) {{}}
                applyResponsiveAndTheme(isDark);
            }}

            let initialTheme = 'light';
            try {{
                const saved = localStorage.getItem('macro-dashboard-theme');
                if (saved === 'dark' || saved === 'light') {{
                    initialTheme = saved;
                }} else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {{
                    initialTheme = 'dark';
                }}
            }} catch (e) {{}}

            htmlEl.setAttribute('data-theme', initialTheme);
            themeIcon.textContent = initialTheme === 'dark' ? '☀️' : '🌙';
            themeLabel.textContent = initialTheme === 'dark' ? '淺色模式' : '深色模式';

            if (toggleBtn) {{
                toggleBtn.addEventListener('click', function () {{
                    const current = htmlEl.getAttribute('data-theme');
                    setTheme(current === 'dark' ? 'light' : 'dark');
                }});
            }}

            if (extremesBtn) {{
                extremesBtn.addEventListener('click', function () {{
                    showExtremes = !showExtremes;
                    extremesBtn.classList.toggle('active', showExtremes);
                    extremesLabel.textContent = showExtremes ? '極值標籤：開' : '極值標籤：關';
                    applyResponsiveAndTheme(htmlEl.getAttribute('data-theme') === 'dark');
                }});
            }}

            if (liqDetails) {{
                liqDetails.addEventListener('toggle', function () {{
                    if (liqToggleBadge) {{
                        liqToggleBadge.textContent = liqDetails.open ? '－ 收合拆解走勢圖' : '＋ 展開拆解走勢圖';
                    }}
                    if (liqDetails.open && liqChartDiv) {{
                        setTimeout(() => {{
                            Plotly.Plots.resize(liqChartDiv);
                            applyResponsiveAndTheme(htmlEl.getAttribute('data-theme') === 'dark');
                            if (scheduleLiqAutoscale) scheduleLiqAutoscale(null, 50);
                        }}, 60);
                    }}
                }});
            }}

            if (guideDetails) {{
                guideDetails.addEventListener('toggle', function () {{
                    if (guideToggleBadge) {{
                        guideToggleBadge.textContent = guideDetails.open ? '－ 收合說明' : '＋ 展開指標判讀手冊';
                    }}
                }});
            }}

            let resizeTimer = null;
            window.addEventListener('resize', function () {{
                clearTimeout(resizeTimer);
                resizeTimer = setTimeout(() => {{
                    applyResponsiveAndTheme(htmlEl.getAttribute('data-theme') === 'dark');
                }}, 180);
            }});

            window.addEventListener('load', function () {{
                if (isTouchOrMobile()) {{
                    const modebars = document.querySelectorAll('.modebar');
                    modebars.forEach(mb => mb.style.display = 'none');
                }}
                applyResponsiveAndTheme(htmlEl.getAttribute('data-theme') === 'dark');
                if (scheduleMainAutoscale) scheduleMainAutoscale(null, 200);
            }});
        }})();
    </script>
</body>
</html>
"""

output_html = "us_macro_dashboard.html"
with open(output_html, "w", encoding="utf-8") as f:
    f.write(full_html_template)

print(f"\n[完成] 含手機緊湊高度優化的總經儀表板已匯出至：{output_html}")
