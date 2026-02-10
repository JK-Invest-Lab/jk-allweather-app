import streamlit as st
import pandas as pd
import numpy as np
import FinanceDataReader as fdr
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import os
import traceback
from concurrent.futures import ThreadPoolExecutor

# --------------------------------------------------------------------------
# 1. 설정 및 스타일링 (UI/UX 및 반응형 테이블 최적화)
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="JK올웨더 vs 김성일올웨더 비교분석", 
    layout="wide", 
    initial_sidebar_state="collapsed"
)

# CSS: 반응형 스크롤 테이블 및 가독성 디자인 적용
st.markdown("""
<style>
    /* 전체 폰트 및 테마 색상 연동 */
    html, body, [class*="css"] {
        font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
        color: var(--text-color);
        background-color: var(--background-color);
    }
    
    /* 단위 라벨 스타일 */
    .unit-label {
        font-size: 0.85rem;
        color: var(--text-color);
        opacity: 0.7;
        margin-bottom: 4px;
        font-weight: 600;
        text-align: right; 
    }

    /* 테이블을 감싸는 스크롤 컨테이너 */
    .table-container {
        width: 100%;
        overflow-x: auto; 
        margin-bottom: 1em;
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px; 
        background-color: var(--secondary-background-color);
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    /* HTML 테이블 스타일 */
    .custom-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.9rem; 
        white-space: nowrap; 
    }
    
    /* 헤더 스타일 */
    .custom-table thead tr th {
        background-color: var(--background-color);
        color: var(--text-color);
        border-bottom: 2px solid #888; 
        padding: 12px 15px;
        text-align: center !important;
        font-weight: 700;
        white-space: normal; 
        vertical-align: middle;
        min-width: 80px; 
    }
    
    /* 데이터 셀 스타일 */
    .custom-table tbody tr td {
        padding: 10px 15px;
        border-bottom: 1px solid rgba(128, 128, 128, 0.1);
        text-align: center !important;
        vertical-align: middle;
    }
    
    /* 행 마우스 오버 효과 */
    .custom-table tbody tr:hover {
        background-color: rgba(128, 128, 128, 0.05);
        transition: background-color 0.2s;
    }
    
    .custom-table tbody tr:last-child td {
        border-bottom: none;
    }

    /* 메트릭 박스 스타일 */
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.title("📊 JK올웨더 vs 김성일올웨더 비교분석")
status_area = st.empty()

# --------------------------------------------------------------------------
# 2. 포맷팅 및 데이터 가공 함수
# --------------------------------------------------------------------------

def floor_6_num(val):
    if pd.isna(val) or val is None: return np.nan
    return np.floor((val + 1e-10) * 1000000) / 1000000

def format_date_index(df):
    if df.empty: return df
    if isinstance(df.index, pd.DatetimeIndex):
        idx_name = df.index.name if df.index.name else 'Date'
        df.index = df.index.strftime('%Y-%m-%d')
        df.index.name = idx_name
    return df

def render_html_table(df):
    if df.empty:
        st.write("데이터가 없습니다.")
        return
    
    df_reset = df.copy()
    if df_reset.index.name is None:
        df_reset.index.name = "Date"
        
    df_reset = df_reset.reset_index()
    html_table = df_reset.to_html(classes="custom-table", border=0, escape=False, index=False)
    st.markdown(f'<div class="table-container">{html_table}</div>', unsafe_allow_html=True)

def transform_df_for_display(df, pct_cols=None, exclude_cols=None):
    if df.empty: return df
    new_df = df.copy()
    
    numeric_cols = new_df.select_dtypes(include=[np.number]).columns.tolist()
    
    if pct_cols == 'all':
        target_cols = numeric_cols
    else:
        target_cols = pct_cols if pct_cols else []

    if exclude_cols:
        final_targets = []
        for col in target_cols:
            is_excluded = False
            for exc in exclude_cols:
                if exc in col: 
                    is_excluded = True
                    break
            if not is_excluded:
                final_targets.append(col)
        target_cols = final_targets
    
    for col in target_cols:
        new_df[col] = new_df[col] * 100

    for col in numeric_cols:
        new_df[col] = new_df[col].apply(lambda x: f"{floor_6_num(x):.6f}" if pd.notnull(x) else "-")

    new_df = format_date_index(new_df)
    return new_df

# --------------------------------------------------------------------------
# 3. 데이터 수집 및 시뮬레이션
# --------------------------------------------------------------------------
@st.cache_data(ttl=3600)
def fetch_data_parallel(codes, start, end):
    result_df = pd.DataFrame()
    def fetch(code):
        try:
            c = str(code).strip().replace('A', '')
            d = fdr.DataReader(c, start, end)
            if d.empty: return c, None
            return c, d['Close']
        except: return str(code), None
            
    unique_codes = list(set(codes))
    with ThreadPoolExecutor() as executor:
        results = list(executor.map(fetch, unique_codes))
        
    for code, series in results:
        if series is not None: result_df[code] = series
    
    return result_df.ffill()

def run_simulation(name, weights_df, price_df, initial_money):
    try:
        weights_df.columns = [c.strip() for c in weights_df.columns]
        col_code = '종목코드'
        if col_code not in weights_df.columns: return pd.Series(dtype=float), 0

        weights_df[col_code] = weights_df[col_code].astype(str).str.strip().str.replace('A', '')
        valid_mask = weights_df[col_code].isin(price_df.columns)
        valid_weights = weights_df[valid_mask].copy()
        
        if valid_weights.empty: return pd.Series(dtype=float, name=name), 0
            
        codes = valid_weights[col_code].values
        col_weight = '종목별최초투자비중'
        if col_weight not in valid_weights.columns:
            if '비중' in valid_weights.columns: col_weight = '비중'
            else: return pd.Series(dtype=float), 0
            
        w_raw = valid_weights[col_weight].values.astype(float)
        target_weights = w_raw / np.sum(w_raw)
        
        commission_rate = 0.00015 
        threshold = 0.1
        rebalancing_period = 100000 
        
        sim_price_df = price_df[codes].dropna()
        if sim_price_df.empty: return pd.Series(dtype=float), 0
        
        sim_prices = sim_price_df.values
        dates = sim_price_df.index
        n_days = len(dates)
        portfolio_values = np.zeros(n_days)
        
        current_prices = sim_prices[0]
        
        # [쥬피터 버전 로직] np.floor 사용 (정수 수량 매매)
        quantities = np.floor((initial_money * target_weights) / current_prices)
        
        buy_amt = quantities * current_prices
        
        # [쥬피터 버전 로직] Day 0 수수료 차감
        cost = np.sum(buy_amt * commission_rate)
        
        # [쥬피터 버전 로직] 현금 잔고 계산
        cash = initial_money - np.sum(buy_amt) - cost
        
        portfolio_values[0] = np.sum(quantities * current_prices) + cash
        trades = 0
        
        for i in range(1, n_days):
            current_prices = sim_prices[i]
            stock_val = np.sum(quantities * current_prices)
            total_val = stock_val + cash
            
            if total_val <= 0: portfolio_values[i] = total_val; continue

            is_regular = (i % rebalancing_period == 0)
            current_w = (quantities * current_prices) / total_val
            
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = current_w / target_weights
                diff = np.abs(ratio - 1)
                diff[np.isnan(diff) | np.isinf(diff)] = 0
                
            is_irregular = np.any(diff > threshold)
            
            if is_regular or is_irregular:
                trades += 1
                target_amt = total_val * target_weights
                new_quantities = np.floor(target_amt / current_prices)
                delta_q = new_quantities - quantities
                
                trade_amt = np.sum(np.abs(delta_q) * current_prices)
                trade_cost = trade_amt * commission_rate 
                
                cash_change = -np.sum(delta_q * current_prices) - trade_cost
                cash += cash_change
                
                quantities = new_quantities
                total_val = np.sum(quantities * current_prices) + cash
                
            portfolio_values[i] = total_val
            
        return pd.Series(portfolio_values, index=dates, name=name), trades
    except Exception:
        return pd.Series(dtype=float), 0

def analyze_historical_mdd(drawdown_series):
    try:
        if drawdown_series.empty: return pd.DataFrame()
        is_dd = drawdown_series < 0
        cycle_id = (is_dd != is_dd.shift()).cumsum()
        cycle_groups = drawdown_series[is_dd].groupby(cycle_id)
        
        cycles = []
        for _, group in cycle_groups:
            if group.empty: continue
            cycles.append({
                'Start': group.index[0],
                'Bottom Date': group.idxmin(),
                'End': group.index[-1],
                'MDD': group.min(),
                'Recovery Days': len(group)
            })
            
        df_cycles = pd.DataFrame(cycles)
        if df_cycles.empty: return pd.DataFrame(columns=['Start', 'Bottom Date', 'End', 'MDD', 'Recovery Days'])
        return df_cycles.sort_values(by='MDD', ascending=True).head(5)
    except Exception:
        return pd.DataFrame()

def calc_annual_returns_fixed(series, initial_inv=None):
    try:
        returns = {}
        years = series.index.year.unique()
        for year in years:
            year_data = series[series.index.year == year]
            if year_data.empty: continue
            end_val = year_data.iloc[-1]
            if year == series.index[0].year:
                base_val = initial_inv if initial_inv else year_data.iloc[0]
            else:
                prev_year_mask = series.index.year == (year - 1)
                base_val = series[prev_year_mask].iloc[-1] if any(prev_year_mask) else year_data.iloc[0]
            returns[year] = (end_val / base_val) - 1
        return pd.Series(returns, name=series.name)
    except:
        return pd.Series(dtype=float)

# --------------------------------------------------------------------------
# [수정] CAGR 계산 시 초기 투자금을 분모로 사용하도록 변경
# --------------------------------------------------------------------------
def calc_cagr_pct(series, initial_money=None):
    if len(series) < 2: return 0
    days = (series.index[-1] - series.index[0]).days
    if days == 0: return 0
    
    # [핵심 수정] 분모를 series.iloc[0] (수수료 차감 후) 대신 initial_money (원금) 사용
    # initial_money가 주어지지 않으면 기존 방식(iloc[0]) 사용 (벤치마크 등)
    start_val = initial_money if initial_money else series.iloc[0]
    
    if start_val == 0: return 0
    
    total_ret = series.iloc[-1] / start_val
    return (total_ret ** (365.0 / days)) - 1

# --------------------------------------------------------------------------
# [수정] Sharpe Ratio 계산 시에도 CAGR에 initial_money 전달
# --------------------------------------------------------------------------
def calc_sharpe_ratio(series, risk_free_rate_pct=3.5, initial_money=None):
    if len(series) < 2: return 0
    daily_ret = series.pct_change().dropna()
    if daily_ret.empty: return 0
    
    # [핵심 수정] CAGR 계산에 initial_money 전달
    cagr = calc_cagr_pct(series, initial_money) 
    
    rf_decimal = risk_free_rate_pct / 100.0
    annual_vol = daily_ret.std() * np.sqrt(252)
    if annual_vol == 0: return 0
    
    return (cagr - rf_decimal) / annual_vol

# --------------------------------------------------------------------------
# 5. 메인 UI
# --------------------------------------------------------------------------
st.sidebar.header("📁 데이터 및 설정")

default_kim = "올웨더포트_김성일성장형.xlsx"
default_focus = "올웨더포트_focusAI_KODEXS&P_타임나스닥.xlsx"

file_kim = st.sidebar.file_uploader("1. 김성일 포트폴리오", type=['xlsx'])
file_focus = st.sidebar.file_uploader("2. JK(Focus AI) 포트폴리오", type=['xlsx'])

if not file_kim and os.path.exists(default_kim): file_kim = default_kim
if not file_focus and os.path.exists(default_focus): file_focus = default_focus

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ 파라미터 설정")
start_date = st.sidebar.date_input("시작일", datetime(2023, 4, 30))
end_date = st.sidebar.date_input("종료일", datetime.now())
initial_money = st.sidebar.number_input("초기 투자금 (원)", value=100000000, step=1000000, format="%d")
n_days_input = st.sidebar.number_input("N일 수익률 기간", min_value=1, value=250)
rf_rate_input = st.sidebar.number_input("무위험 수익률(국채금리) %", value=3.5, step=0.1, format="%.1f")

if file_kim and file_focus:
    with status_area.container():
        st.info("데이터 정밀 분석 중...")
    
    try:
        if isinstance(file_kim, str): df_kim = pd.read_excel(file_kim, dtype={'종목코드': str}, engine='openpyxl')
        else: df_kim = pd.read_excel(file_kim, dtype={'종목코드': str}, engine='openpyxl')
            
        if isinstance(file_focus, str): df_focus = pd.read_excel(file_focus, dtype={'종목코드': str}, engine='openpyxl')
        else: df_focus = pd.read_excel(file_focus, dtype={'종목코드': str}, engine='openpyxl')
        
        df_kim.columns = [c.strip() for c in df_kim.columns]
        df_focus.columns = [c.strip() for c in df_focus.columns]

        codes_kim = df_kim['종목코드'].astype(str).str.strip().str.replace('A', '').tolist()
        codes_focus = df_focus['종목코드'].astype(str).str.strip().str.replace('A', '').tolist()
        
        benchmark_map = {'434060': 'KODEX TDF2050', '005930': '삼성전자', '361580': 'KBSTAR200TR', '360750': 'TIGERS&P500'}
        all_codes = list(set(codes_kim + codes_focus + list(benchmark_map.keys())))
        
        price_df = fetch_data_parallel(all_codes, start_date, end_date)
        
        if price_df.empty:
            st.error("데이터 수집 실패. 네트워크 연결을 확인하세요.")
        else:
            res_kim, trades_kim = run_simulation("김성일올웨더", df_kim, price_df, initial_money)
            res_focus, trades_focus = run_simulation("JK올웨더", df_focus, price_df, initial_money)
            
            bench_data = {}
            for code, name in benchmark_map.items():
                if code in price_df.columns:
                    s = price_df[code].dropna()
                    if not s.empty:
                        base = s.iloc[0]
                        # 벤치마크도 초기자금 기준 지수화
                        bench_data[name] = (s / base) * initial_money
            
            val_df = pd.DataFrame({'JK올웨더': res_focus, '김성일올웨더': res_kim})
            for name, series in bench_data.items(): val_df[name] = series
            val_df = val_df.dropna()
            
            if val_df.empty:
                st.error("유효한 분석 기간이 없습니다.")
            else:
                s_dt = pd.to_datetime(start_date); e_dt = pd.to_datetime(end_date)
                calendar_days = (e_dt - s_dt).days or 1
                ann_trades_focus = trades_focus / (calendar_days / 365.0)
                ann_trades_kim = trades_kim / (calendar_days / 365.0)
                
                cum_ret_df = (val_df / initial_money) - 1
                cum_ret_df['차이'] = cum_ret_df['JK올웨더'] - cum_ret_df['김성일올웨더']
                
                ann_ret_list = []
                for col in val_df.columns:
                    init_val = initial_money if col in ['JK올웨더', '김성일올웨더'] else None
                    ann_ret_list.append(calc_annual_returns_fixed(val_df[col], initial_inv=init_val))
                annual_ret_df = pd.concat(ann_ret_list, axis=1)
                annual_ret_df.index = annual_ret_df.index.astype(str)
                annual_ret_df.index.name = "년도"
                
                mon_ret_list = []
                for col in val_df.columns:
                    m_resampled = val_df[col].resample('M').last()
                    if m_resampled.empty:
                        mon_ret_list.append(pd.Series(name=col))
                        continue

                    m_returns = []
                    dates = m_resampled.index
                    
                    for i in range(len(m_resampled)):
                        curr_val = m_resampled.iloc[i]
                        if i == 0:
                            # 첫 달은 초기투자금 기준
                            prev_val = initial_money
                        else:
                            prev_val = m_resampled.iloc[i-1]
                        
                        if prev_val == 0: ret = 0
                        else: ret = (curr_val / prev_val) - 1
                        m_returns.append(ret)
                    
                    m_series = pd.Series(m_returns, index=dates, name=col)
                    m_series.index = m_series.index.strftime('%Y-%m')
                    mon_ret_list.append(m_series)

                monthly_ret_df = pd.concat(mon_ret_list, axis=1)
                
                n_day_df = val_df.pct_change(periods=n_days_input).dropna(how='all')
                daily_df = val_df.pct_change().dropna(how='all')
                
                stat_data = []
                for col in val_df.columns:
                    # [수정] CAGR 계산 시 initial_money 전달 (포트폴리오만 해당)
                    # 벤치마크도 initial_money로 스케일링 되었으므로 동일 적용 가능
                    cagr = calc_cagr_pct(val_df[col], initial_money)
                    
                    # [수정] 샤프지수 계산 시 initial_money 전달
                    sharpe = calc_sharpe_ratio(val_df[col], risk_free_rate_pct=rf_rate_input, initial_money=initial_money)
                    
                    std_daily_simple = daily_df[col].dropna().std() if col in daily_df.columns else 0
                    std_annualized = std_daily_simple * np.sqrt(252)
                    std_n = n_day_df[col].dropna().std() if col in n_day_df.columns else 0
                        
                    stat_data.append({
                        '종목': col,
                        'CAGR': cagr, 
                        '샤프지수': sharpe, 
                        '연환산 변동성': std_annualized,
                        f'{n_days_input}일 수익률 표준편차': std_n
                    })
                
                stat_df = pd.DataFrame(stat_data).set_index('종목').T
                stat_df.index.name = "성과지표"
                stat_df.columns.name = None
                
                roll_max = val_df.cummax()
                drawdown = (val_df - roll_max) / roll_max 
                
                days_to_rec = drawdown.copy(); days_to_rec[:] = 0.0
                for col in drawdown.columns:
                    cnt = 0; counting = False; vals = drawdown[col].values; res = np.zeros(len(vals))
                    for i, v in enumerate(vals):
                        if v < -1e-8:
                            if not counting: counting=True
                            cnt += 1; res[i] = cnt
                        else:
                            if counting: cnt=0; counting=False
                            res[i] = 0
                    days_to_rec[col] = res
                    
                underwater = (drawdown * days_to_rec) * 100
                
                status_area.empty()
                
                colors = {
                    '김성일올웨더': '#1f77b4', 'KODEX TDF2050': 'purple', 
                    '삼성전자': '#d62728', 'KBSTAR200TR': '#ff7f0e', 'TIGERS&P500': '#2ca02c'
                }
                
                # -----------------------------------------------------------
                # UI Layout
                # -----------------------------------------------------------
                st.markdown("### 📌 핵심 요약")
                m1, m2, m3, m4 = st.columns(4)
                
                final_ret = cum_ret_df['JK올웨더'].iloc[-1]
                final_mdd = drawdown['JK올웨더'].min()
                final_cagr = stat_df.loc['CAGR', 'JK올웨더']
                final_sharpe = stat_df.loc['샤프지수', 'JK올웨더']
                
                m1.metric("JK올웨더 총 수익률", f"{final_ret*100:.2f}%")
                m2.metric("CAGR (연평균)", f"{final_cagr*100:.2f}%")
                m3.metric("최대 낙폭 (MDD)", f"{final_mdd*100:.2f}%")
                m4.metric("샤프 지수", f"{final_sharpe:.4f}")
                
                st.divider()

                t1, t2, t3, t4, t5 = st.tabs(["📊 종합 분석", "📋 통계 데이터", "📉 리스크(MDD)", "🗓 N일 수익률", "📑 전체 데이터"])
                
                with t1:
                    c_left, c_right = st.columns([2, 1])
                    with c_left:
                        st.markdown("##### 📈 3종 핵심 비교")
                        fig_3 = go.Figure()
                        for c in ['JK올웨더', '김성일올웨더', 'KODEX TDF2050']:
                            if c in cum_ret_df.columns:
                                line_style = dict(color=colors.get(c)) if c in colors else dict()
                                fig_3.add_trace(go.Scatter(x=cum_ret_df.index, y=cum_ret_df[c]*100, name=c, line=line_style))
                        fig_3.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10), hovermode='x unified')
                        st.plotly_chart(fig_3, use_container_width=True)
                    
                    with c_right:
                        st.markdown("##### 📊 누적 수익률")
                        st.markdown('<p class="unit-label">단위: %</p>', unsafe_allow_html=True)
                        disp_cum = transform_df_for_display(cum_ret_df.tail(10), pct_cols='all')
                        render_html_table(disp_cum)

                    st.markdown("##### ⚖️ 누적 수익률 격차 (JK - 김성일)")
                    fig_diff = go.Figure()
                    fig_diff.add_trace(go.Scatter(
                        x=cum_ret_df.index, 
                        y=cum_ret_df['차이'] * 100, 
                        mode='lines',
                        name='수익률 차이',
                        fill='tozeroy',
                        line=dict(color='#ff7f0e', width=2)
                    ))
                    fig_diff.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.7)
                    fig_diff.update_layout(
                        height=300, 
                        margin=dict(l=10, r=10, t=30, b=10), 
                        hovermode='x unified',
                        yaxis_title="차이 (%p)"
                    )
                    st.plotly_chart(fig_diff, use_container_width=True)

                    st.markdown("##### 🌐 전체 자산 수익률 추이")
                    fig_all = make_subplots(specs=[[{"secondary_y": True}]])
                    for col in cum_ret_df.columns:
                        if col == '차이': continue
                        line_style = dict(color=colors.get(col)) if col in colors else dict()
                        fig_all.add_trace(go.Scatter(x=cum_ret_df.index, y=cum_ret_df[col]*100, name=col, line=line_style))
                    fig_all.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10), hovermode='x unified')
                    st.plotly_chart(fig_all, use_container_width=True)

                with t2:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("##### ⚙️ 성과 지표")
                        st.caption(f"거래 횟수: JK {ann_trades_focus:.2f}회/년 | 김성일 {ann_trades_kim:.2f}회/년")
                        st.markdown('<p class="unit-label">단위: % (샤프지수 제외)</p>', unsafe_allow_html=True)
                        
                        disp_stat = transform_df_for_display(stat_df, pct_cols='all', exclude_cols=['샤프지수'])
                        render_html_table(disp_stat)
                        
                    with col2:
                        st.markdown("##### 📅 연도별 수익률")
                        st.markdown('<p class="unit-label">단위: %</p>', unsafe_allow_html=True)
                        disp_ann = transform_df_for_display(annual_ret_df, pct_cols='all')
                        render_html_table(disp_ann)
                        
                    st.markdown("##### 📆 일별 수익률 (최근 10일)")
                    st.markdown('<p class="unit-label">단위: %</p>', unsafe_allow_html=True)
                    disp_daily = transform_df_for_display(daily_df.tail(10), pct_cols='all')
                    render_html_table(disp_daily)

                with t3:
                    c3_1, c3_2 = st.columns([1, 1])
                    
                    with c3_1:
                        st.markdown("##### 📉 MDD Top 5")
                        target_col = st.selectbox("분석할 상품", val_df.columns, index=0)
                        top5_mdd = analyze_historical_mdd(drawdown[target_col])
                        
                        if not top5_mdd.empty:
                            mdd_disp = top5_mdd.copy()
                            if 'Start' in mdd_disp: mdd_disp['Start'] = mdd_disp['Start'].dt.strftime('%Y-%m-%d')
                            if 'Bottom Date' in mdd_disp: mdd_disp['Bottom Date'] = mdd_disp['Bottom Date'].dt.strftime('%Y-%m-%d')
                            if 'End' in mdd_disp: mdd_disp['End'] = mdd_disp['End'].dt.strftime('%Y-%m-%d')
                            
                            mdd_disp['MDD'] = mdd_disp['MDD'].apply(lambda x: floor_6_num(x*100))
                            
                            st.markdown(f'<p class="unit-label">단위: % (MDD)</p>', unsafe_allow_html=True)
                            render_html_table(mdd_disp)
                        else:
                            st.write("기록 없음")
                            
                    with c3_2:
                        st.markdown("##### 🌊 Underwater 상태")
                        curr_stat = pd.DataFrame({
                            'Current MDD': drawdown.iloc[-1],
                            'Days to Recovery': days_to_rec.iloc[-1],
                            'Underwater Size': underwater.iloc[-1]
                        }).sort_values(by='Days to Recovery', ascending=False)
                        
                        curr_disp = curr_stat.copy()
                        curr_disp['Current MDD'] = curr_disp['Current MDD'].apply(lambda x: floor_6_num(x*100))
                        curr_disp['Underwater Size'] = curr_disp['Underwater Size'].apply(floor_6_num)
                        
                        st.markdown('<p class="unit-label">단위: % (MDD, Size)</p>', unsafe_allow_html=True)
                        render_html_table(curr_disp)

                    st.markdown("##### 📉 전체 상품 MDD 비교")
                    fig_mdd_all = go.Figure()
                    for c in drawdown.columns:
                        line_style = dict(color=colors.get(c)) if c in colors else dict()
                        fig_mdd_all.add_trace(go.Scatter(x=drawdown.index, y=drawdown[c]*100, name=c, line=line_style))
                    fig_mdd_all.update_layout(height=350, margin=dict(t=30, b=10, l=10, r=10), hovermode='x unified')
                    st.plotly_chart(fig_mdd_all, use_container_width=True)
                    
                    st.markdown("##### 📋 최근 10일 MDD 흐름")
                    st.markdown('<p class="unit-label">단위: %</p>', unsafe_allow_html=True)
                    disp_mdd_flow = transform_df_for_display(drawdown.tail(10), pct_cols='all')
                    render_html_table(disp_mdd_flow)

                with t4:
                    st.markdown(f"##### 🎢 {n_days_input}일 수익률 흐름")
                    fig_n = go.Figure()
                    for col in n_day_df.columns:
                        fig_n.add_trace(go.Scatter(x=n_day_df.index, y=n_day_df[col]*100, name=col))
                    fig_n.update_layout(height=450, hovermode='x unified')
                    st.plotly_chart(fig_n, use_container_width=True)

                with t5:
                    st.markdown("##### 🗓 월별 수익률")
                    st.markdown('<p class="unit-label">단위: %</p>', unsafe_allow_html=True)
                    sorted_monthly = monthly_ret_df.sort_index()
                    disp_monthly = transform_df_for_display(sorted_monthly, pct_cols='all')
                    render_html_table(disp_monthly)
                    
                    buf = io.BytesIO()
                    with pd.ExcelWriter(buf) as writer:
                        (np.floor(cum_ret_df * 1000000)/1000000).to_excel(writer, sheet_name='누적수익률')
                        if not top5_mdd.empty: top5_mdd.to_excel(writer, sheet_name='MDD_Top5')
                        underwater.to_excel(writer, sheet_name='Underwater')
                    st.download_button("📥 전체 분석 리포트 다운로드 (Excel)", buf.getvalue(), "JK_Analysis_Report.xlsx")

    except Exception as e:
        st.error("오류가 발생했습니다. 아래 내용을 확인해주세요.")
        st.error(traceback.format_exc())

else:
    status_area.empty()
    st.info("👈 왼쪽 사이드바에서 엑셀 파일을 업로드하면 분석이 시작됩니다.")