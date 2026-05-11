#!/usr/bin/env python3
"""
A股技术分析数据采集脚本
从东方财富API获取股票数据并计算技术指标
"""

import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os
from pathlib import Path

# 设置请求头
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

# API端点
CLIST_API = "http://push2.eastmoney.com/api/qt/clist/get"
KLINE_API = "http://push2his.eastmoney.com/api/qt/stock/kline/get"
FFLOW_API = "http://push2.eastmoney.com/api/qt/stock/fflow/kline/get"

class StockAnalyzer:
    def __init__(self):
        self.stocks_data = []
        self.market_index = {}
        
    def fetch_stock_list(self):
        """获取A股所有股票列表"""
        print("正在获取股票列表...")
        try:
            # 获取沪深京A股
            params = {
                'fields': 'f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f12,f13,f14,f15,f16,f17,f18,f20,f21,f23,f24,f25,f26,f27,f28,f29,f30,f31,f32,f33,f34,f35,f36,f37,f38,f39,f40,f41,f42,f43,f44,f45,f46,f47,f48,f49,f50,f51,f52,f53,f54,f55,f56,f57,f58,f84,f85,f86,f87,f88,f89,f90,f91,f92,f93,f94,f95,f96,f97,f98,f99,f100,f101,f102,f103,f104,f105,f106,f107,f108,f109,f110,f111,f112,f113,f114,f115',
                'fid': 'f3',
                'po': '1',
                'pz': '50000',
                'fs': 'm:0 t:6,m:1 t:6,m:0 t:80,m:1 t:80,m:0 t:81,m:1 t:81',
                'v': '09976f41'
            }
            response = requests.get(CLIST_API, params=params, headers=HEADERS, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('data') and data['data'].get('diff'):
                stocks = data['data']['diff']
                print(f"获取到 {len(stocks)} 只股票")
                return stocks
            else:
                print("未获取到股票数据")
                return []
        except Exception as e:
            print(f"获取股票列表失败: {e}")
            return []
    
    def fetch_kline_data(self, code, days=250):
        """获取个股K线数据"""
        try:
            params = {
                'secid': code,
                'ut': '09976f41',
                'fields1': 'f1,f2,f3,f4,f5,f6',
                'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64',
                'klt': '101',  # 日线
                'fqt': '1',
                'end': '20500000',
                'lmt': days,
                'v': '09976f41'
            }
            response = requests.get(KLINE_API, params=params, headers=HEADERS, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('data') and data['data'].get('klines'):
                return data['data']['klines']
            return []
        except Exception as e:
            print(f"获取 {code} K线数据失败: {e}")
            return []
    
    def fetch_fund_flow(self, code):
        """获取资金流向数据"""
        try:
            params = {
                'secid': code,
                'ut': '09976f41',
                'fields1': 'f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13',
                'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61,f62,f63,f64,f65',
                'klt': '101',
                'fqt': '1',
                'end': '20500000',
                'lmt': '1',
                'v': '09976f41'
            }
            response = requests.get(FFLOW_API, params=params, headers=HEADERS, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('data') and data['data'].get('klines'):
                return data['data']['klines'][0]
            return None
        except Exception as e:
            return None
    
    def calculate_ma(self, prices, period):
        """计算移动平均线"""
        if len(prices) < period:
            return None
        return np.mean(prices[-period:])
    
    def calculate_macd(self, prices):
        """计算MACD指标"""
        if len(prices) < 26:
            return None, None, None
        
        prices = np.array(prices, dtype=float)
        ema12 = pd.Series(prices).ewm(span=12).mean().iloc[-1]
        ema26 = pd.Series(prices).ewm(span=26).mean().iloc[-1]
        dif = ema12 - ema26
        
        # 计算DEA（MACD线）
        dif_series = pd.Series(prices).ewm(span=12).mean() - pd.Series(prices).ewm(span=26).mean()
        dea = dif_series.ewm(span=9).mean().iloc[-1]
        macd = 2 * (dif - dea)
        
        return dif, dea, macd
    
    def calculate_kdj(self, highs, lows, closes, period=9):
        """计算KDJ指标"""
        if len(highs) < period:
            return None, None, None
        
        highs = np.array(highs[-period:], dtype=float)
        lows = np.array(lows[-period:], dtype=float)
        closes = np.array(closes[-period:], dtype=float)
        
        hh = np.max(highs)
        ll = np.min(lows)
        
        if hh == ll:
            rsv = 50
        else:
            rsv = 100 * (closes[-1] - ll) / (hh - ll)
        
        # 简化计算，使用当前RSV作为K值
        k = rsv
        d = rsv
        j = 3 * k - 2 * d
        
        return k, d, j
    
    def calculate_rsi(self, prices, period=14):
        """计算RSI指标"""
        if len(prices) < period:
            return None
        
        prices = np.array(prices, dtype=float)
        deltas = np.diff(prices)
        seed = deltas[:period+1]
        up = seed[seed >= 0].sum() / period
        down = -seed[seed < 0].sum() / period
        
        rs = up / down if down != 0 else 0
        rsi = 100 - 100 / (1 + rs)
        
        return rsi
    
    def calculate_boll(self, prices, period=20):
        """计算布林带"""
        if len(prices) < period:
            return None, None, None
        
        prices = np.array(prices[-period:], dtype=float)
        mid = np.mean(prices)
        std = np.std(prices)
        upper = mid + 2 * std
        lower = mid - 2 * std
        
        return upper, mid, lower
    
    def calculate_volume_ratio(self, volumes):
        """计算量比"""
        if len(volumes) < 6:
            return None
        
        volumes = np.array(volumes, dtype=float)
        current_vol = volumes[-1]
        avg_vol = np.mean(volumes[-6:-1])
        
        if avg_vol == 0:
            return 1
        return current_vol / avg_vol
    
    def parse_kline(self, kline_str):
        """解析K线数据字符串"""
        parts = kline_str.split(',')
        if len(parts) < 6:
            return None
        
        return {
            'date': parts[0],
            'open': float(parts[1]),
            'close': float(parts[2]),
            'high': float(parts[3]),
            'low': float(parts[4]),
            'volume': float(parts[5]),
            'turnover': float(parts[6]) if len(parts) > 6 else 0
        }
    
    def analyze_stock(self, stock_info, klines):
        """分析单只股票"""
        if not klines or len(klines) < 20:
            return None
        
        # 解析K线数据
        parsed_klines = []
        for kline in klines:
            parsed = self.parse_kline(kline)
            if parsed:
                parsed_klines.append(parsed)
        
        if len(parsed_klines) < 20:
            return None
        
        closes = [k['close'] for k in parsed_klines]
        highs = [k['high'] for k in parsed_klines]
        lows = [k['low'] for k in parsed_klines]
        volumes = [k['volume'] for k in parsed_klines]
        
        # 计算技术指标
        ma5 = self.calculate_ma(closes, 5)
        ma10 = self.calculate_ma(closes, 10)
        ma20 = self.calculate_ma(closes, 20)
        ma60 = self.calculate_ma(closes, 60)
        ma120 = self.calculate_ma(closes, 120)
        ma250 = self.calculate_ma(closes, 250)
        
        dif, dea, macd = self.calculate_macd(closes)
        k, d, j = self.calculate_kdj(highs, lows, closes)
        rsi = self.calculate_rsi(closes, 14)
        rsi6 = self.calculate_rsi(closes, 6)
        rsi12 = self.calculate_rsi(closes, 12)
        
        upper, mid, lower = self.calculate_boll(closes, 20)
        volume_ratio = self.calculate_volume_ratio(volumes)
        
        current_price = closes[-1]
        change_pct = ((current_price - closes[-2]) / closes[-2] * 100) if len(closes) > 1 else 0
        
        # 判断技术形态
        signals = []
        
        # 均线多头排列
        if ma5 and ma10 and ma20 and ma60:
            if ma5 > ma10 > ma20 > ma60:
                signals.append('ma_bullish')
        
        # MACD金叉
        if dif and dea and len(parsed_klines) > 1:
            prev_dif = None
            try:
                prev_kline = self.parse_kline(klines[-2])
                if prev_kline:
                    prev_closes = closes[:-1]
                    prev_dif, prev_dea, _ = self.calculate_macd(prev_closes)
                    if prev_dif and prev_dea:
                        if prev_dif <= prev_dea and dif > dea:
                            signals.append('macd_cross_up')
            except:
                pass
        
        # KDJ金叉
        if k and d and k > d:
            signals.append('kdj_cross_up')
        
        # RSI超卖
        if rsi and 30 < rsi < 70:
            signals.append('rsi_normal')
        
        # 布林带突破
        if upper and lower and current_price > mid:
            signals.append('boll_upper')
        
        # 放量
        if volume_ratio and volume_ratio > 1.5:
            signals.append('volume_increase')
        
        return {
            'code': stock_info.get('f12', ''),
            'name': stock_info.get('f14', ''),
            'price': current_price,
            'change_pct': change_pct,
            'ma5': ma5,
            'ma10': ma10,
            'ma20': ma20,
            'ma60': ma60,
            'ma120': ma120,
            'ma250': ma250,
            'dif': dif,
            'dea': dea,
            'macd': macd,
            'k': k,
            'd': d,
            'j': j,
            'rsi': rsi,
            'rsi6': rsi6,
            'rsi12': rsi12,
            'boll_upper': upper,
            'boll_mid': mid,
            'boll_lower': lower,
            'volume_ratio': volume_ratio,
            'signals': signals,
            'update_time': datetime.now().isoformat()
        }
    
    def run(self):
        """主流程"""
        print(f"开始数据采集 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 获取股票列表
        stocks = self.fetch_stock_list()
        if not stocks:
            print("无法获取股票列表")
            return
        
        results = []
        total = min(len(stocks), 500)  # 限制处理数量以加快速度
        
        for idx, stock in enumerate(stocks[:total]):
            if idx % 50 == 0:
                print(f"处理进度: {idx}/{total}")
            
            code = stock.get('f12', '')
            if not code:
                continue
            
            # 获取K线数据
            klines = self.fetch_kline_data(code)
            if not klines:
                continue
            
            # 分析股票
            analysis = self.analyze_stock(stock, klines)
            if analysis:
                results.append(analysis)
            
            # 避免请求过于频繁
            time.sleep(0.1)
        
        print(f"完成分析，共处理 {len(results)} 只股票")
        return results

def save_data(results, output_file):
    """保存数据到JSON文件"""
    output_data = {
        'timestamp': datetime.now().isoformat(),
        'total': len(results),
        'stocks': results
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"数据已保存到 {output_file}")

if __name__ == '__main__':
    analyzer = StockAnalyzer()
    results = analyzer.run()
    
    if results:
        output_path = os.path.join(
            os.path.dirname(__file__),
            '../data/stocks_analysis.json'
        )
        save_data(results, output_path)
    else:
        print("未获取到任何分析结果")
