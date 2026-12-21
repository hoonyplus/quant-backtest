"""네이버 종목 프로필(업종 분류 포함) 수집 — v4 R3 업종 중립 IC 진단용."""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests
ROOT = Path(__file__).resolve().parents[1]
codes = pd.read_csv(ROOT/"data"/"panel_meta.csv", dtype={"Unnamed: 0": str})["Unnamed: 0"].astype(str).str.zfill(6).tolist()
out = {}
def get(c):
    try:
        r = requests.get(f"https://stock.naver.com/api/stockSecurity/items/v2/domestic/{c}/profile",
                         headers={"User-Agent": "Mozilla/5.0", "Referer": f"https://stock.naver.com/domestic/stock/{c}/investmentinfo"}, timeout=10)
        j = r.json()
        return c, {"industryCode": j.get("industryCode"), "industryName": j.get("industryName"), "marketType": j.get("marketType"), "itemName": j.get("itemName")}
    except Exception as e:
        return c, {"error": str(e)}
t0=time.time()
with ThreadPoolExecutor(max_workers=6) as ex:
    for c, v in ex.map(get, codes):
        out[c] = v
(ROOT/"data"/"naver_industry.json").write_text(json.dumps(out, ensure_ascii=False))
n_ind = len({v.get("industryName") for v in out.values() if v.get("industryName")})
print("codes", len(out), "errors", sum(1 for v in out.values() if "error" in v), "industries", n_ind, "elapsed", round(time.time()-t0,1))
from collections import Counter
print(Counter(v.get("industryName") for v in out.values()).most_common(8))
