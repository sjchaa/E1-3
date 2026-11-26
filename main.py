"""
Mini NPU Simulator
==================
AI가 패턴을 알아보는 방식(MAC 연산)을 흉내 내는 작은 계산기입니다.

- 모드 1: 3x3 필터 2개(A, B)와 3x3 패턴을 직접 입력해서 판정
- 모드 2: data.json 의 필터/패턴(5x5, 13x13, 25x25)을 불러와 일괄 판정
- 모드 3: (보너스) 패턴 생성기 + 2차원/1차원 배열 성능 비교

외부 라이브러리 없이 파이썬 표준 라이브러리(json, math, os, re, sys, time, unicodedata)만 사용합니다.
Python 3.8 이상에서 동작합니다.
"""

import json
import math
import os
import re
import sys
import time
import unicodedata


# ============================================================
# 0. 설정값 (프로그램 전체에서 공통으로 쓰는 값)
# ============================================================

# 두 점수의 차이가 이 값보다 작으면 "같은 점수(동점)"로 본다.
EPSILON = 1e-9

# 성능 측정 시 MAC 연산을 반복하는 횟수 (최소 기준: 10회)
REPEAT = 10

# 성능 분석 표에 표시할 크기 목록
PERF_SIZES = [3, 5, 13, 25]

# 프로그램 내부에서 사용하는 "표준 라벨"
LABEL_CROSS = "Cross"
LABEL_X = "X"
LABEL_UNDECIDED = "UNDECIDED"

# 여러 가지 모양의 라벨을 표준 라벨로 바꾸기 위한 표
#   - expected 값:  '+'      -> Cross,  'x' -> X
#   - filter 키:    'cross'  -> Cross,  'x' -> X
LABEL_MAP = {
    "+": LABEL_CROSS,
    "cross": LABEL_CROSS,
    "x": LABEL_X,
}

# data.json 기본 위치: main.py 와 같은 폴더
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_JSON_PATH = os.path.join(BASE_DIR, "data.json")

# 패턴 키 형식: size_{N}_{idx}  (예: size_13_2 -> N=13, idx=2)
PATTERN_KEY_RE = re.compile(r"^size_(\d+)_(\d+)$")
# 필터 키 형식: size_{N}       (예: size_25 -> N=25)
FILTER_KEY_RE = re.compile(r"^size_(\d+)$")


# ============================================================
# 1. 화면 출력 도우미
# ============================================================

def print_section(title):
    """구역 제목을 보기 좋게 출력한다."""
    print()
    print("#" + "-" * 40)
    print("# " + title)
    print("#" + "-" * 40)


def display_width(text):
    """화면에 보이는 글자 폭을 센다. (한글처럼 넓은 글자는 2칸으로 계산)"""
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def pad_left(text, width):
    """text 를 왼쪽 정렬하고 남는 칸을 공백으로 채운다. (한글 폭 고려)"""
    text = str(text)
    return text + " " * max(0, width - display_width(text))


def pad_right(text, width):
    """text 를 오른쪽 정렬한다. (한글 폭 고려)"""
    text = str(text)
    return " " * max(0, width - display_width(text)) + text


# ============================================================
# 2. 데이터 구조: N x N 2차원 배열(리스트 안의 리스트)
# ============================================================

def create_matrix(n, fill=0.0):
    """N x N 크기의 2차원 배열을 만든다. (모든 칸을 fill 값으로 채움)"""
    return [[fill for _ in range(n)] for _ in range(n)]


def set_value(matrix, row, col, value):
    """matrix 의 (row, col) 위치에 value 를 저장한다."""
    matrix[row][col] = value


def get_value(matrix, row, col):
    """matrix 의 (row, col) 위치 값을 읽어온다."""
    return matrix[row][col]


def is_number(value):
    """
    value 가 계산에 쓸 수 있는 숫자인지 확인한다.
    True/False, NaN(숫자 아님), 무한대(inf)는 숫자로 보지 않는다.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def check_square_matrix(matrix, n):
    """
    matrix 가 숫자로만 이루어진 n x n 배열인지 검사한다.
    문제가 없으면 None, 문제가 있으면 "무엇이 잘못됐는지" 문자열을 돌려준다.
    """
    if not isinstance(matrix, list):
        return "2차원 배열(리스트)이 아닙니다"
    if len(matrix) != n:
        return "행 개수 불일치 (기대 {}행, 실제 {}행)".format(n, len(matrix))
    for r, row in enumerate(matrix):
        if not isinstance(row, list):
            return "{}번째 행이 리스트가 아닙니다".format(r + 1)
        if len(row) != n:
            return "{}번째 행의 열 개수 불일치 (기대 {}열, 실제 {}열)".format(
                r + 1, n, len(row))
        for c, value in enumerate(row):
            if not is_number(value):
                return "({}, {}) 위치 값이 숫자가 아닙니다: {!r}".format(
                    r + 1, c + 1, value)
    return None


def print_matrix(matrix, indent="  "):
    """2차원 배열을 줄 단위로 출력한다. (입력값 저장 확인용)"""
    for row in matrix:
        print(indent + " ".join(str(v) for v in row))


# ============================================================
# 3. 라벨 정규화 (표준화)
# ============================================================

def normalize_label(raw):
    """
    여러 표기법의 라벨을 표준 라벨(Cross / X)로 바꾼다.
      '+', 'cross', 'Cross', ' CROSS ' -> 'Cross'
      'x', 'X'                         -> 'X'
    해석할 수 없는 라벨이면 None 을 돌려준다.
    """
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower()          # 앞뒤 공백 제거 + 소문자로 통일
    return LABEL_MAP.get(key)


# ============================================================
# 4. MAC 연산 (Multiply-Accumulate: 곱하고 누적해서 더하기)
# ============================================================

def mac(pattern, filt):
    """
    패턴과 필터의 같은 위치 값끼리 곱하고(Multiply), 그 결과를 모두 더한다(Accumulate).
    NumPy 없이 이중 반복문으로 직접 계산한다.
      - 바깥 반복문: 행(row)  0 ~ N-1
      - 안쪽 반복문: 열(col)  0 ~ N-1
      → 곱셈과 덧셈이 정확히 N x N 번 일어난다.
    """
    n = len(pattern)
    total = 0.0
    for row in range(n):
        for col in range(n):
            total += pattern[row][col] * filt[row][col]
    return total


def flatten(matrix):
    """(보너스) N x N 2차원 배열을 길이 N² 의 1차원 배열로 펼친다."""
    flat = []
    for row in matrix:
        for value in row:
            flat.append(value)
    return flat


def mac_flat(pattern_flat, filter_flat):
    """(보너스) 1차원 배열 버전 MAC. 반복문 하나로 N² 번 곱하고 더한다."""
    total = 0.0
    for i in range(len(pattern_flat)):
        total += pattern_flat[i] * filter_flat[i]
    return total


# ============================================================
# 5. 점수 비교 정책 (epsilon 기반)
# ============================================================

def compare_scores(score_a, score_b):
    """
    두 점수를 비교해 'A', 'B', 'TIE' 중 하나를 돌려준다.
    컴퓨터의 소수 계산에는 아주 작은 오차가 생길 수 있으므로
    |A - B| < EPSILON 이면 '같은 점수(동점)'로 본다.
    """
    if abs(score_a - score_b) < EPSILON:
        return "TIE"
    if score_a > score_b:
        return "A"
    return "B"


# ============================================================
# 6. 성능 측정
# ============================================================

def measure_mac_ms(func, pattern, filt, repeat=REPEAT):
    """
    func(pattern, filt) 를 repeat 번 실행하고 1회 평균 시간(ms)을 돌려준다.
    입력/출력/파일 읽기는 이미 끝난 상태에서 호출하므로,
    시간 측정 구간에는 '연산 함수 호출'만 들어간다.
    """
    func(pattern, filt)  # 준비 운동 1회 (첫 실행의 일시적인 지연을 측정에서 제외)
    total_seconds = 0.0
    for _ in range(repeat):
        start = time.perf_counter()          # 측정 시작
        func(pattern, filt)                  # ← 이 줄만 측정 대상
        total_seconds += time.perf_counter() - start   # 측정 끝
    return total_seconds / repeat * 1000.0   # 초 → 밀리초(ms)


# ============================================================
# 7. 패턴 생성기 (보너스 + 성능 분석에 재활용)
# ============================================================

def generate_cross(n):
    """가운데 행과 가운데 열이 1인 N x N 십자가(Cross) 패턴을 만든다."""
    m = create_matrix(n, 0.0)
    mid = n // 2
    for i in range(n):
        set_value(m, mid, i, 1.0)   # 가운데 가로줄
        set_value(m, i, mid, 1.0)   # 가운데 세로줄
    return m


def generate_x(n):
    """두 대각선이 1인 N x N X 패턴을 만든다."""
    m = create_matrix(n, 0.0)
    for i in range(n):
        set_value(m, i, i, 1.0)           # 왼쪽 위 → 오른쪽 아래 대각선
        set_value(m, i, n - 1 - i, 1.0)   # 오른쪽 위 → 왼쪽 아래 대각선
    return m


# ============================================================
# 8. 콘솔 입력 처리 (모드 1)
# ============================================================

def safe_input(prompt=""):
    """input() 과 같지만, 입력이 끊기면(Ctrl+D 등) None 을 돌려준다."""
    try:
        return input(prompt)
    except EOFError:
        return None


def read_matrix(name, n=3):
    """
    콘솔에서 N 줄을 입력받아 N x N 배열로 저장한다.
    한 줄이라도 형식이 틀리면 안내 문구를 보여주고 그 줄을 다시 입력받는다.
    """
    print("{} ({}줄 입력, 공백 구분)".format(name, n))
    matrix = create_matrix(n)
    row = 0
    while row < n:
        line = safe_input()
        if line is None:
            raise EOFError
        parts = line.split()

        # 검증 1: 열(숫자) 개수 확인
        if len(parts) != n:
            print("  입력 형식 오류: 각 줄에 {}개의 숫자를 공백으로 구분해 입력하세요. "
                  "(지금 {}개 입력됨) → {}번째 줄을 다시 입력하세요.".format(
                      n, len(parts), row + 1))
            continue

        # 검증 2: 숫자로 바꿀 수 있는지 확인
        try:
            values = [float(p) for p in parts]
        except ValueError:
            values = None
        # 'nan', 'inf' 도 float() 로 바뀌므로 따로 걸러낸다.
        if values is None or not all(is_number(v) for v in values):
            print("  입력 형식 오류: 숫자만 입력할 수 있습니다. "
                  "→ {}번째 줄을 다시 입력하세요.".format(row + 1))
            continue

        for col in range(n):
            set_value(matrix, row, col, values[col])
        row += 1     # 이 줄은 성공 → 다음 줄로
    return matrix


def run_mode1():
    """모드 1: 사용자 입력(3x3)"""
    n = 3

    print_section("[1] 필터 입력")
    filter_a = read_matrix("필터 A", n)
    print()
    filter_b = read_matrix("필터 B", n)

    print("\n[OK] 필터 저장 완료")
    print("  [필터 A]")
    print_matrix(filter_a, "    ")
    print("  [필터 B]")
    print_matrix(filter_b, "    ")

    print_section("[2] 패턴 입력")
    pattern = read_matrix("패턴", n)

    # --- MAC 연산 + 판정 ---
    score_a = mac(pattern, filter_a)
    score_b = mac(pattern, filter_b)
    result = compare_scores(score_a, score_b)

    # --- 연산 시간 측정 (입력이 모두 끝난 뒤, 연산 함수만 측정) ---
    time_a = measure_mac_ms(mac, pattern, filter_a)
    time_b = measure_mac_ms(mac, pattern, filter_b)
    avg_ms = (time_a + time_b) / 2

    print_section("[3] MAC 결과")
    print("A 점수: {}".format(score_a))
    print("B 점수: {}".format(score_b))
    print("연산 시간(평균/{}회): {:.4f} ms".format(REPEAT, avg_ms))
    if result == "TIE":
        print("판정: 판정 불가 (|A-B| < {})".format(EPSILON))
    else:
        print("판정: {}".format(result))

    print_section("[4] 성능 분석 (3x3, 평균/{}회)".format(REPEAT))
    print_perf_header()
    print_perf_row(n, avg_ms)


# ============================================================
# 9. data.json 분석 (모드 2)
# ============================================================

def load_json(path):
    """JSON 파일을 읽는다. 실패하면 (None, 오류메시지) 를 돌려준다."""
    try:
        # utf-8-sig: 윈도우 메모장이 앞에 붙이는 BOM 표시가 있어도 읽을 수 있게 함
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, "파일을 찾을 수 없습니다: {}".format(path)
    except json.JSONDecodeError as e:
        return None, "JSON 형식 오류: {}".format(e)
    except OSError as e:
        return None, "파일을 읽을 수 없습니다: {}".format(e)


def load_filters(data):
    """
    data['filters'] 에서 크기별 필터를 읽어 아래 모양으로 정리한다.
        { 5: {'Cross': [[...]], 'X': [[...]]}, 13: {...}, 25: {...} }
    필터 키('cross', 'x')는 표준 라벨('Cross', 'X')로 정규화한다.
    문제가 있는 필터는 건너뛰고 이유를 출력한다. (프로그램은 멈추지 않음)
    """
    filters = {}
    raw_filters = data.get("filters")
    if not isinstance(raw_filters, dict):
        print("[오류] 'filters' 항목이 없거나 형식이 잘못되었습니다.")
        return filters

    for size_key, group in raw_filters.items():
        match = FILTER_KEY_RE.match(str(size_key))
        if not match:
            print("[오류] {}: 필터 키 형식 오류 (size_N 형식이어야 함) → 건너뜀".format(size_key))
            continue
        n = int(match.group(1))
        if not isinstance(group, dict):
            print("[오류] {}: 필터 묶음 형식 오류 → 건너뜀".format(size_key))
            continue

        loaded = {}
        for label_key, matrix in group.items():
            label = normalize_label(label_key)
            if label is None:
                print("[오류] {}.{}: 알 수 없는 필터 라벨 → 건너뜀".format(size_key, label_key))
                continue
            error = check_square_matrix(matrix, n)
            if error:
                print("[오류] {}.{}: {} → 건너뜀".format(size_key, label_key, error))
                continue
            loaded[label] = matrix

        if LABEL_CROSS in loaded and LABEL_X in loaded:
            filters[n] = loaded
            print("[OK] {:<8} 필터 로드 완료 (Cross, X)".format(size_key))
        else:
            missing = [lb for lb in (LABEL_CROSS, LABEL_X) if lb not in loaded]
            print("[오류] {:<8} 필터 로드 실패 (없는 필터: {})".format(size_key, ", ".join(missing)))
    return filters


def analyze_one_pattern(key, item, filters):
    """
    패턴 1개를 검증하고 판정한다.
    결과는 사전(dict)으로 돌려준다. 어떤 문제가 있어도 예외를 밖으로 던지지 않고
    'FAIL + 사유' 로 정리한다.
    """
    result = {"key": key, "status": "FAIL", "reason": "",
              "cross": None, "x": None, "verdict": None, "expected": None}

    # (1) 키에서 크기 N 추출: size_{N}_{idx}
    match = PATTERN_KEY_RE.match(str(key))
    if not match:
        result["reason"] = "패턴 키 형식 오류 (size_N_idx 형식이어야 함)"
        return result
    n = int(match.group(1))

    # (2) 항목 구조 확인
    if not isinstance(item, dict) or "input" not in item or "expected" not in item:
        result["reason"] = "스키마 오류: 'input' 또는 'expected' 항목이 없음"
        return result

    # (3) expected 라벨 정규화
    expected = normalize_label(item["expected"])
    result["expected"] = expected
    if expected is None:
        result["reason"] = "expected 라벨 해석 불가: {!r}".format(item["expected"])
        return result

    # (4) 키의 N 에 맞는 필터 선택
    if n not in filters:
        result["reason"] = "size_{} 필터가 없음".format(n)
        return result
    cross_filter = filters[n][LABEL_CROSS]
    x_filter = filters[n][LABEL_X]

    # (5) 패턴 크기 검증 (필터는 N x N 이므로 패턴도 N x N 이어야 함)
    pattern = item["input"]
    error = check_square_matrix(pattern, n)
    if error:
        result["reason"] = "패턴 검증 실패 (필터 {0}x{0} 기준): {1}".format(n, error)
        return result

    # (6) MAC 연산 + 판정
    cross_score = mac(pattern, cross_filter)
    x_score = mac(pattern, x_filter)
    result["cross"] = cross_score
    result["x"] = x_score

    compared = compare_scores(cross_score, x_score)
    if compared == "A":
        verdict = LABEL_CROSS
    elif compared == "B":
        verdict = LABEL_X
    else:
        verdict = LABEL_UNDECIDED
    result["verdict"] = verdict

    # (7) PASS / FAIL 결정
    if verdict == expected:
        result["status"] = "PASS"
    elif verdict == LABEL_UNDECIDED:
        result["reason"] = "동점(UNDECIDED) 처리 규칙에 따라 FAIL (|Cross-X| < {})".format(EPSILON)
    else:
        result["reason"] = "판정 {} ≠ expected {}".format(verdict, expected)
    return result


def print_pattern_result(r):
    """패턴 1개의 분석 결과를 출력한다."""
    print("--- {} ---".format(r["key"]))
    if r["verdict"] is None:   # 연산 전에 검증에서 걸린 경우
        print("FAIL ({})".format(r["reason"]))
        return
    print("Cross 점수: {}".format(r["cross"]))
    print("X 점수: {}".format(r["x"]))
    line = "판정: {} | expected: {} | {}".format(r["verdict"], r["expected"], r["status"])
    if r["status"] == "FAIL":
        if r["verdict"] == LABEL_UNDECIDED:
            line += " (동점 규칙)"
        else:
            line += " (판정 불일치)"
    print(line)


def print_perf_header():
    print(pad_left("크기", 10) + pad_right("평균 시간(ms)", 16) + pad_right("연산 횟수(N²)", 16))
    print("-" * 42)


def print_perf_row(n, avg_ms):
    print(pad_left("{}x{}".format(n, n), 10)
          + pad_right("{:.4f}".format(avg_ms), 16)
          + pad_right(n * n, 16))


def run_performance(filters):
    """
    크기별 MAC 연산 시간을 REPEAT 회 평균으로 측정해 표로 출력한다.
    - 패턴: 패턴 생성기로 만든 N x N 십자가
    - 필터: data.json 의 Cross 필터 (3x3 처럼 data.json 에 없는 크기는 생성기로 만든 필터)
    """
    print_section("[3] 성능 분석 (평균/{}회)".format(REPEAT))
    print_perf_header()
    for n in PERF_SIZES:
        pattern = generate_cross(n)
        if n in filters:
            filt = filters[n][LABEL_CROSS]
        else:
            filt = generate_cross(n)
        avg_ms = measure_mac_ms(mac, pattern, filt)
        print_perf_row(n, avg_ms)


def run_mode2():
    """모드 2: data.json 분석"""
    path_input = safe_input("data.json 경로 (Enter = 기본 위치 사용): ")
    path = path_input.strip() if path_input and path_input.strip() else DEFAULT_JSON_PATH
    # 파일 이름만 입력했는데 현재 폴더에 없으면, main.py 가 있는 폴더에서 찾아본다.
    if not os.path.isabs(path) and not os.path.exists(path):
        candidate = os.path.join(BASE_DIR, path)
        if os.path.exists(candidate):
            path = candidate

    data, error = load_json(path)
    if error:
        print("[오류] " + error)
        print("  main.py 와 같은 폴더에 data.json 이 있는지 확인하세요.")
        return
    if not isinstance(data, dict):
        print("[오류] data.json 최상위 구조가 객체({...})가 아닙니다.")
        return

    # [1] 필터 로드
    print_section("[1] 필터 로드")
    filters = load_filters(data)

    # [2] 패턴 로드 / 검증 / MAC / 판정
    print_section("[2] 패턴 분석 (라벨 정규화 적용)")
    patterns = data.get("patterns")
    results = []
    if not isinstance(patterns, dict):
        print("[오류] 'patterns' 항목이 없거나 형식이 잘못되었습니다.")
    else:
        for key, item in patterns.items():
            try:
                r = analyze_one_pattern(key, item, filters)
            except Exception as e:   # 예상하지 못한 문제가 생겨도 이 케이스만 FAIL 처리
                r = {"key": key, "status": "FAIL", "verdict": None,
                     "reason": "처리 중 예외 발생: {}".format(e)}
            results.append(r)
            print_pattern_result(r)

    # [3] 성능 분석
    run_performance(filters)

    # [4] 결과 요약
    print_section("[4] 결과 요약")
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = total - passed
    print("총 테스트: {}개".format(total))
    print("통과: {}개".format(passed))
    print("실패: {}개".format(failed))
    if failed:
        print("\n실패 케이스:")
        for r in results:
            if r["status"] == "FAIL":
                print("- {}: {}".format(r["key"], r["reason"]))
    print("\n(상세 원인 분석 및 복잡도 설명은 README.md 의 \"결과 리포트\" 섹션 참고)")


# ============================================================
# 10. 보너스 (모드 3): 패턴 생성기 + 1차원 배열 최적화 비교
# ============================================================

def run_mode3():
    """모드 3: 패턴 생성기 + 2차원 vs 1차원 성능 비교"""
    print_section("[1] 패턴 생성기")
    while True:
        text = safe_input("크기 N 입력 (3 이상의 홀수, 예: 5): ")
        if text is None:
            raise EOFError
        try:
            n = int(text.strip())
        except ValueError:
            print("  입력 오류: 정수를 입력하세요.")
            continue
        if n < 3 or n % 2 == 0:
            print("  입력 오류: 가운데 칸이 있어야 하므로 3 이상의 홀수를 입력하세요.")
            continue
        break

    cross = generate_cross(n)
    x_pat = generate_x(n)
    if n <= 13:   # 너무 크면 화면이 복잡해지므로 13 이하만 그림으로 표시
        print("\n[Cross {0}x{0}]".format(n))
        for row in cross:
            print("  " + " ".join("■" if v else "□" for v in row))
        print("\n[X {0}x{0}]".format(n))
        for row in x_pat:
            print("  " + " ".join("■" if v else "□" for v in row))

    # 생성한 패턴을 필터로도 재활용해서 판정해 보기
    print_section("[2] 생성 패턴으로 판정 확인 (필터 A=Cross, B=X)")
    for name, pattern in (("Cross 패턴", cross), ("X 패턴", x_pat)):
        a = mac(pattern, cross)
        b = mac(pattern, x_pat)
        r = compare_scores(a, b)
        verdict = {"A": "A (Cross)", "B": "B (X)", "TIE": "판정 불가"}[r]
        print("{}: A 점수 {} / B 점수 {} → 판정 {}".format(name, a, b, verdict))

    # 2차원 vs 1차원 성능 비교 (같은 입력, 같은 반복 횟수)
    print_section("[3] 최적화 전/후 성능 비교 (평균/{}회)".format(REPEAT))
    sizes = sorted(set(PERF_SIZES + [n]))
    print(pad_left("크기", 10) + pad_right("2차원(ms)", 14)
          + pad_right("1차원(ms)", 14) + pad_right("연산 횟수(N²)", 16))
    print("-" * 54)
    for size in sizes:
        p2 = generate_cross(size)
        f2 = generate_cross(size)
        p1 = flatten(p2)            # 펼치는 시간은 측정에서 제외 (미리 변환)
        f1 = flatten(f2)
        t2 = measure_mac_ms(mac, p2, f2)
        t1 = measure_mac_ms(mac_flat, p1, f1)
        print(pad_left("{}x{}".format(size, size), 10)
              + pad_right("{:.4f}".format(t2), 14)
              + pad_right("{:.4f}".format(t1), 14)
              + pad_right(size * size, 16))
    print("\n※ 아주 작은 시간은 컴퓨터 상태에 따라 매번 조금씩 달라집니다.")


# ============================================================
# 11. 프로그램 시작점
# ============================================================

def setup_console():
    """
    콘솔이 표시할 수 없는 글자가 있어도 프로그램이 멈추지 않도록
    그 글자를 '?' 로 바꿔 출력하게 설정한다. (Python 3.7+ 기능)
    """
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


def main():
    setup_console()
    print("=== Mini NPU Simulator ===")
    while True:
        print("\n[모드 선택]")
        print("1. 사용자 입력 (3x3)")
        print("2. data.json 분석")
        print("3. (보너스) 패턴 생성기 + 성능 비교")
        print("0. 종료")
        choice = safe_input("선택: ")
        if choice is None:
            print("\n입력이 종료되어 프로그램을 마칩니다.")
            return
        choice = choice.strip()

        try:
            if choice == "1":
                run_mode1()
            elif choice == "2":
                run_mode2()
            elif choice == "3":
                run_mode3()
            elif choice == "0":
                print("프로그램을 종료합니다.")
                return
            else:
                print("잘못된 선택입니다. 0, 1, 2, 3 중에서 입력하세요.")
        except EOFError:
            print("\n입력이 종료되어 프로그램을 마칩니다.")
            return
        except KeyboardInterrupt:
            print("\n사용자가 중단했습니다. 프로그램을 마칩니다.")
            return


if __name__ == "__main__":
    main()
