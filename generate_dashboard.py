import pandas as pd
import pandas_datareader.data as web
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. 設定抓取區間與核心指標字典
# ==========================================
start_date = "2007-01-01"
end_date = datetime.today().strftime("%Y-%m-%d")

SERIES_MAP = {
    # --- 面板 1：流動性與大盤（日/週頻率）---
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
    
    # --- 景氣循環背景標記（月頻率，0=擴張, 1=衰退）---
    "USREC": "US_Recession"             # NBER 美國經濟衰退指標
}

def fetch_fred_data(series_dict: dict, start: str, end: str) -> pd.DataFrame:
    """批次從 FRED 下載時間序列並合併為單一 DataFrame"""
    raw_df = pd.DataFrame()
    for series_id, col_name in series_dict.items():
        try:
            s = web.DataReader(series_id, "fred", start, end)
            raw_df[col_name] = s[series_id]
            print(f"[成功] {series_id} -> {col_name}")
        except Exception as e:
            print(f"[失敗] {series_id}: {e}")
    return raw_df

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

df = fetch_fred_data(SERIES_MAP, start_date, end_date)

# ==========================================
# 2. 數據清洗與衍生指標計算
# ==========================================
# (A) 日頻率基準表（以 SP500 交易日對齊，避免前視偏差）
daily_cols = ["Fed_Total_Assets_M", "TGA_Balance_M", "ON_RRP_B", "SP500", "HY_OAS", "Spread_10Y2Y"]
df_daily = df[daily_cols].dropna(subset=["SP500"]).ffill()

# 計算美股淨流動性（統一換算為十億美元 Billions USD）
df_daily["Net_Liquidity_B"] = (
    (df_daily["Fed_Total_Assets_M"] / 1000.0)
    - (df_daily["TGA_Balance_M"] / 1000.0)
    - df_daily["ON_RRP_B"]
)
# 計算淨流動性 4 週（約 20 個交易日）變動量
df_daily["Net_Liq_4W_Change_B"] = df_daily["Net_Liquidity_B"].diff(20)
df_daily = df_daily.dropna(subset=["Net_Liquidity_B"])

# (B) 月頻率獨立計算（避免在日頻率表上誤算 12 個交易日）
df_monthly = df[["Core_PCE_Index", "Unemployment_Rate", "Sahm_Rule"]].dropna(how="all").copy()
df_monthly["Core_PCE_YoY_%"] = df_monthly["Core_PCE_Index"].pct_change(periods=12) * 100

# 保留完整的最新月度指標（各指標公布時間略有先後，分別取最新非空值）
latest_pce_series = df_monthly["Core_PCE_YoY_%"].dropna()
latest_unrate_series = df_monthly["Unemployment_Rate"].dropna()
latest_sahm_series = df_monthly["Sahm_Rule"].dropna()

# 裁切月頻率圖表起點與日頻率主圖對齊
chart_start = df_daily.index.min()
df_monthly_plot = df_monthly[df_monthly.index >= chart_start].dropna(subset=["Core_PCE_YoY_%"])

# 提取圖表可視範圍內的 NBER 衰退區間
recession_periods = extract_recession_periods(df["US_Recession"])
recession_periods = [(s, e) for s, e in recession_periods if e >= chart_start]

# ==========================================
# 3. 計算頂部風險燈號狀態邏輯
# ==========================================
latest_daily_date = df_daily.index[-1].strftime("%Y-%m-%d")
latest_liq = df_daily["Net_Liquidity_B"].iloc[-1]
latest_liq_4w = df_daily["Net_Liq_4W_Change_B"].iloc[-1]
latest_sp500 = df_daily["SP500"].iloc[-1]
latest_hy = df_daily["HY_OAS"].iloc[-1]
latest_10y2y = df_daily["Spread_10Y2Y"].iloc[-1]

latest_pce = latest_pce_series.iloc[-1]
latest_pce_date = latest_pce_series.index[-1].strftime("%Y-%m")
latest_unrate = latest_unrate_series.iloc[-1]
latest_sahm = latest_sahm_series.iloc[-1]
latest_labor_date = latest_sahm_series.index[-1].strftime("%Y-%m")

def evaluate_status_cards() -> list[dict]:
    """依據總經閾值判定各項指標燈號（green / yellow / red）"""
    cards = []

    # 卡片 1：美股淨流動性（看 4 週動能變化）
    if latest_liq_4w >= 50:
        liq_status, liq_badge = "green", "流動性擴張"
    elif latest_liq_4w > -100:
        liq_status, liq_badge = "yellow", "流動性持平"
    else:
        liq_status, liq_badge = "red", "流動性緊縮"
    cards.append({
        "title": "美股淨流動性 (Net Liq)",
        "value": f"${latest_liq:,.1f}B",
        "sub": f"近 4 週變動：{latest_liq_4w:+,.1f}B ({latest_daily_date})",
        "status": liq_status,
        "badge": liq_badge
    })

    # 卡片 2：高收益債信用利差（HY OAS）
    if latest_hy < 4.0:
        hy_status, hy_badge = "green", "信用寬鬆"
    elif latest_hy < 5.5:
        hy_status, hy_badge = "yellow", "利差升溫"
    else:
        hy_status, hy_badge = "red", "信用壓力警戒"
    cards.append({
        "title": "高收益債利差 (HY OAS)",
        "value": f"{latest_hy:.2f}%",
        "sub": f"閾值參考：<4% 正常 / >5.5% 警戒",
        "status": hy_status,
        "badge": hy_badge
    })

    # 卡片 3：10Y - 2Y 殖利率利差
    if latest_10y2y >= 0.25:
        yc_status, yc_badge = "green", "正斜率正常"
    elif latest_10y2y >= 0:
        yc_status, yc_badge = "yellow", "倒掛剛轉正（觀察期）"
    else:
        yc_status, yc_badge = "red", "殖利率倒掛"
    cards.append({
        "title": "10Y–2Y 殖利率利差",
        "value": f"{latest_10y2y:+.2f}%",
        "sub": f"S&P 500 最新：{latest_sp500:,.2f}",
        "status": yc_status,
        "badge": yc_badge
    })

    # 卡片 4：核心 PCE 年增率（Fed 目標 2.0%）
    if latest_pce <= 2.3:
        pce_status, pce_badge = "green", "接近 2% 目標"
    elif latest_pce <= 3.0:
        pce_status, pce_badge = "yellow", "通膨溫和黏性"
    else:
        pce_status, pce_badge = "red", "通膨高於目標"
    cards.append({
        "title": f"核心 PCE 年增率 ({latest_pce_date})",
        "value": f"{latest_pce:.2f}%",
        "sub": "Fed 長期通膨目標：2.00%",
        "status": pce_status,
        "badge": pce_badge
    })

    # 卡片 5：薩姆規則衰退指標（0.50 為衰退觸發線）
    if latest_sahm < 0.30:
        sahm_status, sahm_badge = "green", "就業穩健"
    elif latest_sahm < 0.50:
        sahm_status, sahm_badge = "yellow", "就業趨緩預警"
    else:
        sahm_status, sahm_badge = "red", "觸發薩姆衰退訊號"
    cards.append({
        "title": f"薩姆規則指標 ({latest_labor_date})",
        "value": f"{latest_sahm:.2f}",
        "sub": f"失業率：{latest_unrate:.1f}%（衰退警戒線 ≥ 0.50）",
        "status": sahm_status,
        "badge": sahm_badge
    })

    return cards

status_cards = evaluate_status_cards()

# ==========================================
# 4. 建立三面板雙軸 Plotly 互動儀表板
# ==========================================
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    row_heights=[0.40, 0.30, 0.30],
    specs=[
        [{"secondary_y": True}],
        [{"secondary_y": True}],
        [{"secondary_y": True}]
    ],
    subplot_titles=(
        "<b>1. 資金流動性：美股淨流動性 (Fed Assets - TGA - ON RRP) vs. S&P 500</b>",
        "<b>2. 信用與景氣循環：高收益債利差 (HY OAS) vs. 10Y–2Y 殖利率利差</b>",
        "<b>3. 雙重使命追蹤：核心 PCE 年增率 (YoY %) vs. 美國失業率 (%)</b>"
    )
)

# 面板 1：美股淨流動性 vs S&P 500
fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["Net_Liquidity_B"],
        name="美股淨流動性 ($B)",
        mode="lines",
        line=dict(color="#1f77b4", width=2),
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
        line=dict(color="#ff7f0e", width=2),
        hovertemplate="S&P 500: <b>%{y:,.2f}</b><extra></extra>"
    ),
    row=1, col=1, secondary_y=True
)

# 面板 2：高收益債利差 vs 10Y-2Y 利差
fig.add_trace(
    go.Scatter(
        x=df_daily.index,
        y=df_daily["HY_OAS"],
        name="高收益債利差 HY OAS (%)",
        mode="lines",
        line=dict(color="#d62728", width=1.8),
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
        line=dict(color="#2ca02c", width=1.8),
        hovertemplate="10Y–2Y 利差: <b>%{y:.2f}%</b><extra></extra>"
    ),
    row=2, col=1, secondary_y=True
)

fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="#2ca02c",
    opacity=0.6,
    row=2, col=1, secondary_y=True
)

# 面板 3：核心 PCE 年增率 vs 失業率
fig.add_trace(
    go.Scatter(
        x=df_monthly_plot.index,
        y=df_monthly_plot["Core_PCE_YoY_%"],
        name="核心 PCE 年增率 (%)",
        mode="lines+markers",
        marker=dict(size=4),
        line=dict(color="#9467bd", width=2),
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
        line=dict(color="#8c564b", width=2),
        hovertemplate="失業率: <b>%{y:.1f}%</b><extra></extra>"
    ),
    row=3, col=1, secondary_y=True
)

fig.add_hline(
    y=2.0,
    line_dash="dash",
    line_color="#9467bd",
    opacity=0.6,
    row=3, col=1, secondary_y=False
)

# 繪製 NBER 美國經濟衰退陰影區塊
for rec_start, rec_end in recession_periods:
    fig.add_vrect(
        x0=max(rec_start, chart_start),
        x1=rec_end,
        fillcolor="rgba(128, 128, 128, 0.22)",
        opacity=1,
        layer="below",
        line_width=0,
        row="all",
        col=1
    )

# 虛擬圖例標示衰退期陰影
fig.add_trace(
    go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(size=12, symbol="square", color="rgba(128, 128, 128, 0.35)"),
        name="NBER 經濟衰退期 (USREC)",
        showlegend=True
    ),
    row=1, col=1
)

fig.update_layout(
    height=1020,
    template="plotly_white",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0.0
    ),
    margin=dict(l=60, r=60, t=70, b=40)
)

fig.update_xaxes(
    rangeselector=dict(
        buttons=list([
            dict(count=1, label="1Y", step="year", stepmode="backward"),
            dict(count=3, label="3Y", step="year", stepmode="backward"),
            dict(count=5, label="5Y", step="year", stepmode="backward"),
            dict(count=10, label="10Y", step="year", stepmode="backward"),
            dict(step="all", label="全部")
        ]),
        x=0.76,
        y=1.06
    ),
    row=1, col=1
)

fig.update_xaxes(
    rangeslider=dict(visible=True, thickness=0.03),
    type="date",
    row=3, col=1
)

axis_configs = [
    (1, "淨流動性 ($B)", "#1f77b4", "S&P 500 指數", "#ff7f0e"),
    (2, "HY OAS 利差 (%)", "#d62728", "10Y–2Y 利差 (%)", "#2ca02c"),
    (3, "核心 PCE YoY (%)", "#9467bd", "失業率 (%)", "#8c564b"),
]

for r, l_title, l_color, r_title, r_color in axis_configs:
    fig.update_yaxes(
        title_text=f"<b>{l_title}</b>",
        title_font=dict(color=l_color, size=12),
        tickfont=dict(color=l_color),
        showgrid=True,
        gridcolor="rgba(200, 200, 200, 0.25)",
        row=r, col=1, secondary_y=False
    )
    fig.update_yaxes(
        title_text=f"<b>{r_title}</b>",
        title_font=dict(color=r_color, size=12),
        tickfont=dict(color=r_color),
        showgrid=False,
        row=r, col=1, secondary_y=True
    )

for annotation in fig.layout.annotations:
    annotation.x = 0.0
    annotation.xanchor = "left"

# ==========================================
# 5. 組合頂部風險燈號卡片與 Plotly HTML 網頁
# ==========================================
plotly_div = fig.to_html(full_html=False, include_plotlyjs="cdn")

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
<html lang="zh-Hant">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>美國總體經濟與流動性監控儀表板 (FRED)</title>
    <style>
        :root {{
            --bg-page: #f8fafc;
            --bg-card: #ffffff;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --border-color: #e2e8f0;
            --green-bg: #dcfce7;
            --green-text: #166534;
            --green-border: #22c55e;
            --yellow-bg: #fef9c3;
            --yellow-text: #854d0e;
            --yellow-border: #eab308;
            --red-bg: #fee2e2;
            --red-text: #991b1b;
            --red-border: #ef4444;
        }}
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
            background-color: var(--bg-page);
            color: var(--text-main);
            padding: 20px;
            line-height: 1.5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 18px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border-color);
        }}
        header h1 {{
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-main);
        }}
        header .meta {{
            font-size: 0.85rem;
            color: var(--text-muted);
        }}
        .cards-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 14px;
            margin-bottom: 20px;
        }}
        .card {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
            border-left-width: 5px;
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
        }}
        .card-sub {{
            font-size: 0.78rem;
            color: var(--text-muted);
        }}
        .chart-wrapper {{
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 12px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
        }}
        footer {{
            margin-top: 16px;
            text-align: right;
            font-size: 0.78rem;
            color: var(--text-muted);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>美國總體經濟與流動性監控儀表板</h1>
            <div class="meta">資料來源：St. Louis Fed (FRED) ｜ 最新日頻基準：{latest_daily_date} ｜ 頁面生成：{build_timestamp}</div>
        </header>

        <section class="cards-grid">
            {cards_html}
        </section>

        <section class="chart-wrapper">
            {plotly_div}
        </section>

        <footer>
            指標代碼：WALCL, WTREGEN, RRPONTSYD, SP500, BAMLH0A0HYM2, T10Y2Y, PCEPILFE, UNRATE, SAHMREALTIME, USREC
        </footer>
    </div>
</body>
</html>
"""

output_html = "us_macro_dashboard.html"
with open(output_html, "w", encoding="utf-8") as f:
    f.write(full_html_template)

print(f"\n[完成] 完整總經風險儀表板已匯出至：{output_html}")
