"""단위 테스트: engine_v2._cap_weights가 단일종목 상한을 실제로 지키는지 검증.

실행: python3 tests/test_cap_weights.py
배경: v4 R5에서 발견한 버그(상한 루프 무력화 → clip 후 재정규화로 실효 상한 초과)의 재발 방지.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import engine_v2 as E2  # noqa: E402


def _check(w, cap):
    out = E2._cap_weights(w, cap)
    assert abs(out.sum() - 1.0) < 1e-9, f"sum={out.sum()}"
    assert out.max() <= cap + 1e-9, f"max weight {out.max()} > cap {cap}"
    assert (out >= -1e-15).all(), "negative weight"
    return out


def main():
    # 1) 삼성전자 54.5% 같은 지배 종목 1개
    w = pd.Series({"A": 0.545, "B": 0.1, "C": 0.1, "D": 0.1, "E": 0.1, "F": 0.055})
    out = _check(w, 0.30)
    assert abs(out["A"] - 0.30) < 1e-9
    # 2) 상한 이하 가중치는 그대로(비례 자체가 동일)
    w2 = pd.Series({"A": 0.12, "B": 0.1, "C": 0.08, "D": 0.3, "E": 0.2, "F": 0.2})
    out2 = _check(w2, 0.30)
    assert np.allclose(out2.sort_index().values, (w2 / w2.sum()).sort_index().values)
    # 3) 여러 종목이 동시에 상한 초과
    w3 = pd.Series({"A": 0.6, "B": 0.3, "C": 0.05, "D": 0.05})
    out3 = _check(w3, 0.30)
    assert abs(out3["A"] - 0.30) < 1e-9 and abs(out3["B"] - 0.30) < 1e-9
    # 4) cap 20% 이웃
    w4 = pd.Series(np.array([0.4, 0.25, 0.15, 0.05, 0.05, 0.05, 0.03, 0.02]), index=list("ABCDEFGH"))
    out4 = _check(w4, 0.20)
    assert abs(out4["A"] - 0.20) < 1e-9
    # 5) 초과 없음(5종목 균등 20% ≤ 30%)
    w5 = pd.Series({"A": 0.2, "B": 0.2, "C": 0.2, "D": 0.2, "E": 0.2})
    out5 = _check(w5, 0.30)
    assert np.allclose(out5.values, [0.2] * 5)
    # 6) 실측 랜덤 500회
    rng = np.random.default_rng(0)
    for _ in range(500):
        k = rng.integers(5, 60)
        x = rng.pareto(1.5, size=k) + 0.01
        ww = pd.Series(x / x.sum(), index=[f"S{i}" for i in range(k)])
        cap = rng.choice([0.20, 0.25, 0.30, 0.35])
        if k * cap < 1.0:
            continue
        _check(ww, float(cap))
    print("ALL CAP WEIGHT TESTS PASSED")


if __name__ == "__main__":
    main()
