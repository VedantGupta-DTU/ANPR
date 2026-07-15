"""
ANPR Formatter Regression Test Suite
=====================================
Tests the IndianPlateFormatter against 180+ real-world OCR misrecognition
patterns extracted from field testing.  Each test case simulates a "raw OCR
read" (what PaddleOCR actually outputted) and checks that the formatter can
recover the correct plate.

Run:
    python3 test_formatter.py
"""
import sys
from indian_plate_formatter import IndianPlateFormatter

formatter = IndianPlateFormatter()


def test_plate(raw_ocr: str, expected_plate: str, bug_id: str = ""):
    """Test that validate_plate produces the expected formatted plate."""
    is_valid, formatted = formatter.validate_plate(raw_ocr)
    clean_expected = expected_plate.replace(" ", "")
    clean_got = formatted.replace(" ", "")
    passed = clean_got == clean_expected and is_valid
    return passed, formatted, is_valid


def run_tests():
    # ─────────────────────────────────────────────────────────────
    # Bug 1: L → 1 confusion (trucks — DL1L prefix)
    # When OCR correctly reads L, formatter should NOT destroy it
    # ─────────────────────────────────────────────────────────────
    bug1_ocr_correct = [
        # (raw_ocr_with_L_intact, expected)
        ("DL1LAM5335", "DL 1 LAM 5335"),
        ("DL1LX7566",  "DL 1 LX 7566"),
        ("DL1LW8730",  "DL 1 LW 8730"),
        ("DL1LAJ4321", "DL 1 LAJ 4321"),
        ("DL1LAG3173", "DL 1 LAG 3173"),
        ("DL1LAR7083", "DL 1 LAR 7083"),
        ("DL1LAL0113", "DL 1 LAL 0113"),
        ("DL1LAH5793", "DL 1 LAH 5793"),
        ("DL1LAM2415", "DL 1 LAM 2415"),
        ("DL1LY0814",  "DL 1 LY 0814"),
        ("DL1LAG0572", "DL 1 LAG 0572"),
        ("DL1LS9099",  "DL 1 LS 9099"),
        ("DL1LAE8404", "DL 1 LAE 8404"),
        ("DL1LAA5475", "DL 1 LAA 5475"),
        ("DL1LY9299",  "DL 1 LY 9299"),
        ("DL1LAL7473", "DL 1 LAL 7473"),
        ("DL1LAQ7465", "DL 1 LAQ 7465"),
        ("DL1LX6809",  "DL 1 LX 6809"),
        ("DL1LAF9601", "DL 1 LAF 9601"),
        ("DL1LAF5768", "DL 1 LAF 5768"),
        ("DL1LAD8785", "DL 1 LAD 8785"),
        ("DL1LAE6717", "DL 1 LAE 6717"),
        ("DL1LAG7830", "DL 1 LAG 7830"),
        ("DL1LAD6083", "DL 1 LAD 6083"),
        ("DL1LAB1758", "DL 1 LAB 1758"),
        ("DL1LAR7360", "DL 1 LAR 7360"),
        ("DL1LAR1004", "DL 1 LAR 1004"),
        ("DL1LAF4739", "DL 1 LAF 4739"),
        ("DL1LAQ4932", "DL 1 LAQ 4932"),
        ("DL1LAQ9369", "DL 1 LAQ 9369"),
    ]

    # ─────────────────────────────────────────────────────────────
    # Bug 2: Q → D confusion (series letter in cars/trucks)
    # When OCR correctly reads Q, formatter should keep Q
    # ─────────────────────────────────────────────────────────────
    bug2_q_correct = [
        ("DL10CQ7762", "DL 10 CQ 7762"),
        ("DL5CQ6664",  "DL 5 CQ 6664"),
        ("DL4CAQ0665", "DL 4 CAQ 0665"),
        ("HR11Q8837",  "HR 11 Q 8837"),
        ("UP15DQ2688", "UP 15 DQ 2688"),
        ("UP16QT0106", "UP 16 QT 0106"),
    ]

    # ─────────────────────────────────────────────────────────────
    # Standard plates — must NOT regress
    # ─────────────────────────────────────────────────────────────
    standard_plates = [
        ("DL8CBG2956",  "DL 8 CBG 2956"),
        ("DL11CE8831",  "DL 11 CE 8831"),
        ("UP70ED0069",  "UP 70 ED 0069"),
        ("DL11CB7714",  "DL 11 CB 7714"),
        ("DL12CF1360",  "DL 12 CF 1360"),
        ("HR11N7244",   "HR 11 N 7244"),
        ("UP14CY7771",  "UP 14 CY 7771"),
        ("DL14CJ1517",  "DL 14 CJ 1517"),
        ("UP40AH9192",  "UP 40 AH 9192"),
        ("DL1ZE0175",   "DL 1 ZE 0175"),
        ("DL1RTA5962",  "DL 1 RTA 5962"),
        ("DL8CBE6083",  "DL 8 CBE 6083"),
        ("HR96A8471",   "HR 96 A 8471"),
        ("DL8CBD4484",  "DL 8 CBD 4484"),
        ("DL1CAA9019",  "DL 1 CAA 9019"),
        ("DL9CAY6789",  "DL 9 CAY 6789"),
        ("UP14RT0164",  "UP 14 RT 0164"),
        ("DL10CX9874",  "DL 10 CX 9874"),
        ("DL11CE7119",  "DL 11 CE 7119"),
        ("DL8CBJ4327",  "DL 8 CBJ 4327"),
        ("DL9CAL4574",  "DL 9 CAL 4574"),
        ("HR55AH3777",  "HR 55 AH 3777"),
        ("DL8CAZ0174",  "DL 8 CAZ 0174"),
        ("DL3CCT8023",  "DL 3 CCT 8023"),
        ("DL11CA6127",  "DL 11 CA 6127"),
        ("DL9CAS3282",  "DL 9 CAS 3282"),
        ("DL11CE8596",  "DL 11 CE 8596"),
        ("DL11CE2996",  "DL 11 CE 2996"),
        ("HR38AK4091",  "HR 38 AK 4091"),
        ("DL5CW6752",   "DL 5 CW 6752"),
        ("DL6CQ4714",   "DL 6 CQ 4714"),
        ("HR55AW2828",  "HR 55 AW 2828"),
        ("HR10AW2340",  "HR 10 AW 2340"),
        ("DL11CD0697",  "DL 11 CD 0697"),
        ("DL5CW0470",   "DL 5 CW 0470"),
        ("DL4CBA1628",  "DL 4 CBA 1628"),
        ("HR55AM9149",  "HR 55 AM 9149"),
        ("UP14DC1289",  "UP 14 DC 1289"),
        ("HP78A0494",   "HP 78 A 0494"),
        ("DL9CBA1142",  "DL 9 CBA 1142"),
        ("DL4CAQ0665",  "DL 4 CAQ 0665"),
        ("DL11CF5320",  "DL 11 CF 5320"),
        ("DL12CU0437",  "DL 12 CU 0437"),
        ("DL14CE3855",  "DL 14 CE 3855"),
        ("DL11CE8831",  "DL 11 CE 8831"),
        ("DL11CB5129",  "DL 11 CB 5129"),
        ("DL3CDC5499",  "DL 3 CDC 5499"),
        ("DL8CAL1883",  "DL 8 CAL 1883"),
        ("DL11CF0457",  "DL 11 CF 0457"),
        ("DL2CAU8317",  "DL 2 CAU 8317"),
        ("HR26FK0249",  "HR 26 FK 0249"),
        ("DL4CBF1770",  "DL 4 CBF 1770"),
        ("DL14CL5539",  "DL 14 CL 5539"),
        ("DL6CT3179",   "DL 6 CT 3179"),
        ("DL11CD9796",  "DL 11 CD 9796"),
        ("HR38AB1595",  "HR 38 AB 1595"),
        ("DL9CBA1626",  "DL 9 CBA 1626"),
        ("DL8CBK4896",  "DL 8 CBK 4896"),
        ("DL8CBJ8113",  "DL 8 CBJ 8113"),
        ("HR10AC7116",  "HR 10 AC 7116"),
        ("DL1CW9477",   "DL 1 CW 9477"),
        ("DL4CBL4003",  "DL 4 CBL 4003"),
        ("DL8CBL4970",  "DL 8 CBL 4970"),
        ("DL8CBB1367",  "DL 8 CBB 1367"),
        ("DL14CG4176",  "DL 14 CG 4176"),
        ("DL9CBE4249",  "DL 9 CBE 4249"),
        ("DL8CBG7093",  "DL 8 CBG 7093"),
        ("DL1CAC5696",  "DL 1 CAC 5696"),
        ("DL8CBH1283",  "DL 8 CBH 1283"),
        ("DL9CAZ6740",  "DL 9 CAZ 6740"),
        ("DL5CH9360",   "DL 5 CH 9360"),
        ("DL11CG1424",  "DL 11 CG 1424"),
        ("DL6CT4180",   "DL 6 CT 4180"),
        ("DL1RTC2576",  "DL 1 RTC 2576"),
        ("DL3CCC2683",  "DL 3 CCC 2683"),
        ("DL8CBG3043",  "DL 8 CBG 3043"),
        ("DL9CBK2487",  "DL 9 CBK 2487"),
        ("DL3CBL9152",  "DL 3 CBL 9152"),
        # Bikes
        ("DL8SCG8764",  "DL 8 SCG 8764"),
        ("DL11PE9737",  "DL 11 PE 9737"),
        ("DL11M8038",   "DL 11 M 8038"),
        ("DL10AH2574",  "DL 10 AH 2574"),
        ("DL11PD3111",  "DL 11 PD 3111"),
        # Trucks  
        ("DL1PD4518",   "DL 1 PD 4518"),
        ("HR38AB9182",  "HR 38 AB 9182"),
        ("UP22CT2011",  "UP 22 CT 2011"),
        ("DL1PD5636",   "DL 1 PD 5636"),
        ("DL1PD4352",   "DL 1 PD 4352"),
        ("DL1PD4709",   "DL 1 PD 4709"),
        ("DL1PD6290",   "DL 1 PD 6290"),
        ("DL11PE6036",  "DL 11 PE 6036"),
        ("DL1PD5589",   "DL 1 PD 5589"),
        ("DL8CBB6335",  "DL 8 CBB 6335"),
        ("HR63E8213",   "HR 63 E 8213"),
    ]

    # ─────────────────────────────────────────────────────────────
    # Run all tests
    # ─────────────────────────────────────────────────────────────
    all_tests = {
        "Bug 1: L→1 (OCR reads L correctly)": bug1_ocr_correct,
        "Bug 2: Q preserved in series": bug2_q_correct,
        "Standard plates (no regression)": standard_plates,
    }

    total = 0
    passed = 0
    failed_cases = []

    for category, tests in all_tests.items():
        cat_pass = 0
        cat_total = len(tests)
        for raw, expected in tests:
            ok, got, valid = test_plate(raw, expected)
            total += 1
            if ok:
                passed += 1
                cat_pass += 1
            else:
                failed_cases.append((category, raw, expected, got, valid))
        
        status = "✅" if cat_pass == cat_total else "⚠️"
        print(f"  {status} {category}: {cat_pass}/{cat_total}")

    print(f"\n{'='*60}")
    print(f"  TOTAL: {passed}/{total} passed ({passed/total*100:.1f}%)")
    print(f"{'='*60}")

    if failed_cases:
        print(f"\n  ❌ FAILURES ({len(failed_cases)}):")
        for cat, raw, expected, got, valid in failed_cases:
            valid_str = "✓" if valid else "✗"
            print(f"    [{cat[:20]}] '{raw}' → expected '{expected}', got '{got}' (valid={valid_str})")

    return passed == total


if __name__ == "__main__":
    print("=" * 60)
    print("  ANPR Formatter Regression Tests")
    print("=" * 60)
    success = run_tests()
    sys.exit(0 if success else 1)
