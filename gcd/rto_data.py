"""
rto_data.py — Verified Indian RTO registration data for the plate grammar.

Sources (checked 2026-07):
  - Wikipedia: "Vehicle registration plates of India" (state/UT codes)
  - Wikipedia: "List of Regional Transport Office districts in India"
    (per-state highest allocated district numbers)
  - AP Transport Dept (aptransport.org): AP-39/AP-40 unified one-state-one-code
  - Corroborated against plates observed in the CSD-747 ground truth
    (e.g. PB-91 exists on the road, exceeding older published tables).

Design rule: district maxima are used as a SOFT log-prior, never a hard
filter. Undershooting a real allocation rejects genuine plates (asymmetric
cost), so where sources disagree the HIGHER value is kept.

Updates vs. the legacy table in indian_plate_formatter.py:
  + TG  (Telangana's new code, issued since Nov 2024; TS remains on roads)
  + DN  (legacy Dadra & Nagar Haveli, superseded by DD but still on roads)
  HP 79->99, PB 75->99, MH 53->56, RJ 53->59, UP 85->96, WB 94->98,
  AP 39->40 (unified series), JH 23->24, BR kept generous at 78.
"""

# Two-letter state/UT codes valid as the first two plate characters.
STATE_CODES = {
    "AN",  # Andaman and Nicobar Islands
    "AP",  # Andhra Pradesh (AP-39/40 unified series since 2019/2023)
    "AR",  # Arunachal Pradesh
    "AS",  # Assam
    "BR",  # Bihar
    "CG",  # Chhattisgarh
    "CH",  # Chandigarh
    "DD",  # Daman & Diu + Dadra & Nagar Haveli (merged UT)
    "DN",  # Dadra & Nagar Haveli (legacy, pre-merger, still on roads)
    "DL",  # Delhi
    "GA",  # Goa
    "GJ",  # Gujarat
    "HP",  # Himachal Pradesh
    "HR",  # Haryana
    "JH",  # Jharkhand
    "JK",  # Jammu and Kashmir
    "KA",  # Karnataka
    "KL",  # Kerala
    "LA",  # Ladakh
    "LD",  # Lakshadweep
    "MH",  # Maharashtra
    "ML",  # Meghalaya
    "MN",  # Manipur
    "MP",  # Madhya Pradesh
    "MZ",  # Mizoram
    "NL",  # Nagaland
    "OD",  # Odisha
    "OR",  # Odisha (legacy)
    "PB",  # Punjab
    "PY",  # Puducherry
    "RJ",  # Rajasthan
    "SK",  # Sikkim
    "TN",  # Tamil Nadu
    "TS",  # Telangana (2014-2024)
    "TG",  # Telangana (new code since Nov 2024)
    "TR",  # Tripura
    "UK",  # Uttarakhand
    "UA",  # Uttarakhand (legacy)
    "UP",  # Uttar Pradesh
    "WB",  # West Bengal
}

# Highest known allocated district number per code (soft prior ceiling).
RTO_MAX_DISTRICTS = {
    "AN": 3,
    "AP": 40,   # unified AP-39 (2019) and AP-40 (2023)
    "AR": 22,
    "AS": 34,
    "BR": 78,   # sources vary (BR-56 vs older allocations); kept generous
    "CG": 30,
    "CH": 4,
    "DD": 4,
    "DN": 9,    # legacy series ran to DN-09
    "DL": 16,   # DL RTOs run to ~13; slack for special allocations
    "GA": 12,
    "GJ": 39,
    "HP": 99,   # HP-99 allocated
    "HR": 99,   # HR-99 allocated
    "JH": 24,
    "JK": 22,
    "KA": 72,
    "KL": 99,   # Kerala sub-RTO codes run high; kept generous
    "LA": 4,
    "LD": 2,
    "MH": 56,
    "ML": 10,
    "MN": 8,
    "MP": 75,
    "MZ": 11,
    "NL": 10,
    "OD": 35,
    "OR": 35,
    "PB": 99,   # PB-91 observed on road (CSD-747 ground truth)
    "PY": 8,
    "RJ": 59,
    "SK": 8,
    "TN": 99,   # TN-99 allocated
    "TS": 38,
    "TG": 38,
    "TR": 8,
    "UK": 20,
    "UA": 20,
    "UP": 96,
    "WB": 98,
}
