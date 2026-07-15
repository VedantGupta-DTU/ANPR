"""
Indian License Plate Formatter
Validates and formats OCR output to match Indian license plate standards

Indian License Plate Format:
- State Code: 2 letters (e.g., MH, DL, KA, HR, PB, UP, TN, GJ, RJ)
- District Code: 2 digits (01-99)
- Series: 1-3 letters (A, AB, ABC)
- Number: 1-4 digits (1-9999)

Examples:
- MH 12 AB 1234
- DL 7C Q 1939
- KA 51 N 0099
"""
import re
from itertools import product as _product
from typing import Optional, Tuple, List, Dict

# Valid Indian state codes
INDIAN_STATE_CODES = [
    "AN",  # Andaman and Nicobar Islands
    "AP",  # Andhra Pradesh
    "AR",  # Arunachal Pradesh
    "AS",  # Assam
    "BR",  # Bihar
    "CH",  # Chandigarh
    "CG",  # Chhattisgarh
    "DD",  # Daman and Diu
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
    "OD",  # Odisha (also OR)
    "OR",  # Odisha (old code)
    "PB",  # Punjab
    "PY",  # Puducherry
    "RJ",  # Rajasthan
    "SK",  # Sikkim
    "TN",  # Tamil Nadu
    "TS",  # Telangana
    "TR",  # Tripura
    "UK",  # Uttarakhand (also UA)
    "UA",  # Uttarakhand (old code)
    "UP",  # Uttar Pradesh
    "WB",  # West Bengal
]

# ---------------------------------------------------------------------------
# RTO District Lookup — maximum known district code per state
# Source: Indian Ministry of Road Transport & Highways RTO database
# Used as a SOFT scoring signal, NOT a hard filter — unknown districts
# still pass validation.
# ---------------------------------------------------------------------------
RTO_MAX_DISTRICTS: Dict[str, int] = {
    "AN": 2,   # Andaman and Nicobar Islands (AN-01 to AN-02)
    "AP": 39,  # Andhra Pradesh (AP-01 to AP-39)
    "AR": 22,  # Arunachal Pradesh (AR-01 to AR-22)
    "AS": 34,  # Assam (AS-01 to AS-34)
    "BR": 78,  # Bihar (BR-01 to BR-78)
    "CH": 4,   # Chandigarh (CH-01 to CH-04)
    "CG": 30,  # Chhattisgarh (CG-01 to CG-30)
    "DD": 4,   # Daman and Diu / Dadra and Nagar Haveli (DD-01 to DD-04)
    "DL": 16,  # Delhi (DL-01 to DL-16)
    "GA": 12,  # Goa (GA-01 to GA-12)
    "GJ": 39,  # Gujarat (GJ-01 to GJ-39)
    "HP": 79,  # Himachal Pradesh (HP-01 to HP-79)
    "HR": 99,  # Haryana (HR-01 to HR-99)
    "JH": 23,  # Jharkhand (JH-01 to JH-23)
    "JK": 22,  # Jammu and Kashmir (JK-01 to JK-22)
    "KA": 72,  # Karnataka (KA-01 to KA-72)
    "KL": 99,  # Kerala (KL-01 to KL-99)
    "LA": 4,   # Ladakh (LA-01 to LA-04)
    "LD": 1,   # Lakshadweep (LD-01)
    "MH": 53,  # Maharashtra (MH-01 to MH-53)
    "ML": 10,  # Meghalaya (ML-01 to ML-10)
    "MN": 7,   # Manipur (MN-01 to MN-07)
    "MP": 75,  # Madhya Pradesh (MP-01 to MP-75)
    "MZ": 9,   # Mizoram (MZ-01 to MZ-09)
    "NL": 10,  # Nagaland (NL-01 to NL-10)
    "OD": 34,  # Odisha (OD-01 to OD-34)
    "OR": 34,  # Odisha old code (OR-01 to OR-34)
    "PB": 75,  # Punjab (PB-01 to PB-75)
    "PY": 8,   # Puducherry (PY-01 to PY-08)
    "RJ": 53,  # Rajasthan (RJ-01 to RJ-53)
    "SK": 8,   # Sikkim (SK-01 to SK-08)
    "TN": 99,  # Tamil Nadu (TN-01 to TN-99)
    "TS": 38,  # Telangana (TS-01 to TS-38)
    "TR": 8,   # Tripura (TR-01 to TR-08)
    "UK": 20,  # Uttarakhand (UK-01 to UK-20)
    "UA": 20,  # Uttarakhand old code (UA-01 to UA-20)
    "UP": 85,  # Uttar Pradesh (UP-01 to UP-85)
    "WB": 94,  # West Bengal (WB-01 to WB-94)
}

# ---------------------------------------------------------------------------
# OCR Confusion Maps — position-aware corrections
# ---------------------------------------------------------------------------

# When a position MUST be a letter, try these digit→letter conversions.
# Multiple options listed from most to least likely.
DIGIT_TO_LETTER_OPTIONS: Dict[str, List[str]] = {
    '0': ['O', 'D', 'Q'],    # 0 can look like O, D, or Q
    '1': ['L', 'I'],          # 1 can look like L or I (L FIRST — Bug 1 fix)
    '2': ['Z'],               # 2 ↔ Z
    '4': ['A'],               # 4 ↔ A
    '5': ['S'],               # 5 ↔ S
    '6': ['G'],               # 6 ↔ G
    '7': ['T'],               # 7 ↔ T
    '8': ['B'],               # 8 ↔ B
    '9': ['G'],               # 9 can look like G in some fonts
}

# When a position MUST be a digit, try these letter→digit conversions.
LETTER_TO_DIGIT: Dict[str, str] = {
    'O': '0', 'D': '0', 'Q': '0',
    'I': '1', 'L': '1',
    'Z': '2',
    'A': '4',
    'S': '5',
    'G': '6',
    'T': '7',
    'B': '8',
}

# Letter-to-letter visual confusions for series positions.
# OCR frequently swaps these because the glyphs are nearly identical
# on license plates.  Used by _correct_to_letters to generate
# alternative hypotheses even when the raw character is already a letter.
LETTER_CONFUSIONS: Dict[str, List[str]] = {
    'D': ['Q', 'O'],   # D ↔ Q (tail missed), D ↔ O
    'Q': ['D', 'O'],   # Q tail misread as D; Q circle misread as O
    'O': ['D', 'Q'],   # O ↔ D / Q
}

# Common OCR misreadings and corrections
OCR_CORRECTIONS = {
    # Numbers misread as letters
    '0': 'O',  # Can be either
    'O': '0',  # Can be either
    '1': 'I',  # Can be either
    'I': '1',  # Can be either
    '5': 'S',
    'S': '5',
    '8': 'B',
    'B': '8',
    '6': 'G',
    'G': '6',
    '2': 'Z',
    'Z': '2',
    # Special characters to remove
    '@': 'A',
    '#': 'H',
    '$': 'S',
    '&': '8',
}


class IndianPlateFormatter:
    """Formats and validates Indian license plate numbers"""
    
    def __init__(self):
        self.state_codes = set(INDIAN_STATE_CODES)
        self.rto_max = RTO_MAX_DISTRICTS
        
        # Pattern for Indian license plate
        # Format: SS DD SSS NNNN (State-District-Series-Number)
        # The series can be 1-3 letters, number can be 1-4 digits
        self.plate_pattern = re.compile(
            r'^([A-Z]{2})\s*(\d{1,2})\s*([A-Z]{1,3})\s*(\d{1,4})$'
        )
        
        # Alternative pattern for BH (Bharat) series plates
        self.bh_pattern = re.compile(
            r'^(\d{2})\s*BH\s*(\d{4})\s*([A-Z]{1,2})$'
        )
    
    def clean_text(self, text: str) -> str:
        """
        Clean OCR output text
        
        Args:
            text: Raw OCR output
            
        Returns:
            Cleaned text with only alphanumeric characters
        """
        # Convert to uppercase
        text = text.upper()
        
        # Collapse newlines and multi-line OCR output into a single line
        text = text.replace('\n', ' ').replace('\r', ' ')
        
        # Remove common prefixes that might be detected
        prefixes_to_remove = ['IND', 'INDIA', 'AND', 'NON']
        for prefix in prefixes_to_remove:
            if text.startswith(prefix + ' '):
                text = text[len(prefix):].strip()
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        
        # Also remove these prefixes if they appear after the plate text (trailing junk)
        for suffix in ['NON', 'IND', 'INDIA']:
            if text.endswith(' ' + suffix):
                text = text[:-(len(suffix) + 1)].strip()
        
        # Replace common OCR errors
        for wrong, right in [('@', 'A'), ('#', 'H'), ('$', 'S'), ('/', ''), ('\\', ''), ('|', '1'), ('~', ''), ('`', '')]:
            text = text.replace(wrong, right)
        
        # Remove all non-alphanumeric characters except spaces
        text = re.sub(r'[^A-Z0-9\s]', '', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text
    
    # ------------------------------------------------------------------
    # Multi-Hypothesis Extraction (replaces blind positional correction)
    # ------------------------------------------------------------------

    def extract_components(self, text: str) -> Optional[Tuple[str, str, str, str]]:
        """
        Extract license plate components from text using multi-hypothesis
        parsing. Tries both 1-digit and 2-digit district code splits and
        picks the hypothesis that requires the fewest character corrections
        while producing a structurally valid Indian plate.

        Args:
            text: Cleaned text
            
        Returns:
            Tuple of (state_code, district_code, series, number) or None
        """
        text = self.clean_text(text)
        
        # Remove all spaces for pattern matching
        compact = text.replace(' ', '')
        
        if len(compact) < 5:
            return None
        
        # --- Primary path: multi-hypothesis parsing ---
        hypotheses = self._generate_hypotheses(compact)
        
        if hypotheses:
            # Sort by score (highest first), then fewest corrections as tiebreaker
            hypotheses.sort(
                key=lambda h: (h['score'], -h['corrections']),
                reverse=True,
            )
            best = hypotheses[0]
            return (best['state'], best['district'],
                    best['series'], best['number'])
        
        # --- Fallback: legacy regex on corrected text ---
        corrected = self._apply_ocr_corrections(compact)
        match = re.match(
            r'^([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})$', corrected)
        if match:
            return match.groups()
        
        # Fallback: search (not anchored) in corrected text
        match = re.search(
            r'([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})', corrected)
        if match:
            return match.groups()
        
        # Fallback: search in raw compact text
        match = re.search(
            r'([A-Z]{2})(\d{1,2})([A-Z]{1,3})(\d{1,4})', compact)
        if match:
            return match.groups()
        
        return None

    def _generate_hypotheses(self, compact: str) -> List[Dict]:
        """Generate multiple structural parse hypotheses for a compact plate
        string by trying both 1-digit and 2-digit district codes, and all
        plausible character corrections at each position.
        
        Returns a list of hypothesis dicts with keys:
            state, district, series, number, corrections, score
        """
        if len(compact) < 5:
            return []
        
        hypotheses: List[Dict] = []
        
        # Fix state code first (always positions 0-1)
        state_candidates = self._correct_state(compact[:2])
        
        for state in state_candidates:
            # Try 1-digit district (position 2 only)
            self._try_district_parse(compact, state, 1, hypotheses)
            # Try 2-digit district (positions 2-3)
            self._try_district_parse(compact, state, 2, hypotheses)
        
        return hypotheses

    def _correct_state(self, raw_state: str) -> List[str]:
        """Generate possible state codes from raw 2-character input."""
        candidates: List[str] = []
        
        # Try the raw state as-is
        if raw_state.isalpha() and raw_state in self.state_codes:
            candidates.append(raw_state)
        
        # Try with digit→letter correction
        corrected = ''
        for ch in raw_state:
            if ch.isdigit() and ch in DIGIT_TO_LETTER_OPTIONS:
                corrected += DIGIT_TO_LETTER_OPTIONS[ch][0]
            else:
                corrected += ch
        if corrected != raw_state and corrected in self.state_codes:
            candidates.append(corrected)
        
        # Known state-code OCR errors
        state_corrections: Dict[str, str] = {
            'NH': 'MH', 'OK': 'DL', 'KK': 'KA', 'RI': 'RJ', 'OL': 'DL',
        }
        for src in (raw_state, corrected):
            if src in state_corrections:
                candidates.append(state_corrections[src])
        
        # If nothing matched, include the corrected version anyway so
        # downstream scoring can still evaluate it
        if not candidates:
            candidates.append(corrected if corrected.isalpha() else raw_state)
        
        # Deduplicate while preserving order
        seen = set()
        result = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                result.append(c)
        return result

    def _try_district_parse(self, compact: str, state: str,
                            dist_len: int,
                            hypotheses: List[Dict]) -> None:
        """Try parsing with a specific district code length (1 or 2)."""
        # Minimum: state(2) + district(dist_len) + series(1) + number(1)
        min_len = 2 + dist_len + 2
        if len(compact) < min_len:
            return
        
        dist_start = 2
        dist_end = 2 + dist_len
        
        # --- Correct district characters → must be digits ---
        raw_dist = compact[dist_start:dist_end]
        dist_str = ''
        dist_corrections = 0
        for ch in raw_dist:
            if ch.isalpha():
                if ch in LETTER_TO_DIGIT:
                    dist_str += LETTER_TO_DIGIT[ch]
                    dist_corrections += 1
                else:
                    return  # Unmappable letter in digit position → hypothesis fails
            else:
                dist_str += ch
        
        try:
            dist_num = int(dist_str)
            if dist_num < 1 or dist_num > 99:
                return
        except ValueError:
            return
        
        # --- Parse series + number from remaining characters ---
        remaining = compact[dist_end:]
        
        # Try different number lengths (4 digits preferred, then 3, 2, 1)
        for num_len in range(4, 0, -1):
            if num_len >= len(remaining):
                continue
            
            series_raw = remaining[:len(remaining) - num_len]
            number_raw = remaining[len(remaining) - num_len:]
            
            if not series_raw or len(series_raw) > 3:
                continue
            
            # --- Correct number characters → must be digits ---
            number_str = ''
            num_corrections = 0
            valid_number = True
            for ch in number_raw:
                if ch.isalpha():
                    if ch in LETTER_TO_DIGIT:
                        number_str += LETTER_TO_DIGIT[ch]
                        num_corrections += 1
                    else:
                        valid_number = False
                        break
                else:
                    number_str += ch
            
            if not valid_number:
                continue
            try:
                num_val = int(number_str)
                if num_val < 1 or num_val > 9999:
                    continue
            except ValueError:
                continue
            
            # --- Correct series characters → must be letters ---
            # For ambiguous digits (1→L|I, 0→O|D|Q), generate
            # multiple candidates to pick the best one.
            series_candidates = self._correct_to_letters(series_raw)
            
            for series_str, series_corrections in series_candidates:
                if not series_str or not series_str.isalpha():
                    continue
                
                total_corrections = (dist_corrections
                                     + series_corrections
                                     + num_corrections)
                
                score = self._score_hypothesis(
                    state, dist_str, series_str, number_str,
                    total_corrections, compact,
                )
                
                hypotheses.append({
                    'state': state,
                    'district': dist_str,
                    'series': series_str,
                    'number': number_str,
                    'corrections': total_corrections,
                    'score': score,
                })

    def _correct_to_letters(self, raw: str) -> List[Tuple[str, int]]:
        """Convert a raw string to all-letter candidates.
        
        For digits that have a unique letter mapping (e.g. 2→Z), applies
        the mapping directly.  For ambiguous digits (1→L|I, 0→O|D|Q),
        generates all plausible alternatives via combinatorial expansion.
        
        Also generates alternatives for visually confusable letter pairs
        (D↔Q, O↔Q, etc.) with a fractional correction cost (0.3) so
        these score nearly as high as the unchanged candidate.
        
        Returns:
            List of (corrected_string, num_corrections_applied).
            Capped at 20 candidates to avoid blowup.
        """
        if not raw:
            return []
        
        fixed_chars = list(raw)
        corrections = 0
        ambiguous_positions: List[Tuple[int, List[str]]] = []
        
        for i, ch in enumerate(raw):
            if ch.isdigit():
                options = DIGIT_TO_LETTER_OPTIONS.get(ch, [])
                if not options:
                    return []  # Unmappable digit → no valid correction
                if len(options) == 1:
                    fixed_chars[i] = options[0]
                    corrections += 1
                else:
                    ambiguous_positions.append((i, options))
                    corrections += 1
        
        # --- Phase 1: expand digit→letter ambiguities ---
        if not ambiguous_positions:
            base_candidates = [(''.join(fixed_chars), corrections)]
        else:
            option_lists = [opts for _, opts in ambiguous_positions]
            base_candidates: List[Tuple[str, int]] = []
            for combo in _product(*option_lists):
                result = list(fixed_chars)
                for (pos, _), letter in zip(ambiguous_positions, combo):
                    result[pos] = letter
                base_candidates.append((''.join(result), corrections))
                if len(base_candidates) >= 12:
                    break
        
        # --- Phase 2: expand letter↔letter confusions (D↔Q, O↔Q, etc.) ---
        # For each base candidate, generate single-swap alternatives using
        # LETTER_CONFUSIONS.  Uses a fractional cost (0.3) so these compete
        # closely with the unmodified candidate.
        CONF_COST = 0.3  # fractional correction cost for letter swaps
        all_candidates: List[Tuple[str, int]] = list(base_candidates)
        seen = {c[0] for c in base_candidates}
        
        for base_str, base_corr in base_candidates:
            for i, ch in enumerate(base_str):
                if ch in LETTER_CONFUSIONS:
                    for alt in LETTER_CONFUSIONS[ch]:
                        swapped = base_str[:i] + alt + base_str[i + 1:]
                        if swapped not in seen:
                            seen.add(swapped)
                            # Use base_corr + CONF_COST as the correction count
                            all_candidates.append((swapped, base_corr + CONF_COST))
                            if len(all_candidates) >= 20:
                                return all_candidates
        
        return all_candidates

    def _score_hypothesis(self, state: str, district: str,
                          series: str, number: str,
                          corrections: int,
                          raw_compact: str) -> float:
        """Score a parsed hypothesis.  Higher = better.
        
        Scoring factors (in priority order):
        1. State code validity          (+100)
        2. District within known RTO range (+20)
        3. Plate total length normality  (+10)
        4. Number length (4 preferred)   (+5)
        5. Series length (2 preferred)   (+3)
        6. Raw-match bonus: chars that needed no correction (+2 each)
        7. Correction penalty            (−8 per correction)
        """
        score = 0.0
        
        # 1. Valid state
        if state in self.state_codes:
            score += 100.0
        
        # 2. District within known RTO range for this state
        max_dist = self.rto_max.get(state, 99)
        try:
            dist_num = int(district)
            if 1 <= dist_num <= max_dist:
                score += 20.0   # known RTO
            elif 1 <= dist_num <= 99:
                score += 5.0    # valid range but unrecognised RTO
        except ValueError:
            pass
        
        # 3. Standard plate length (9 or 10 chars is typical)
        total_len = len(state) + len(district) + len(series) + len(number)
        if 9 <= total_len <= 10:
            score += 10.0
        elif 8 <= total_len <= 11:
            score += 5.0
        
        # 4. Number length (4-digit most common in India)
        if len(number) == 4:
            score += 5.0
        elif len(number) == 3:
            score += 2.0
        
        # 5. Series length (2-letter most common)
        if len(series) == 2:
            score += 3.0
        elif len(series) in (1, 3):
            score += 1.0
        
        # 6. Raw-match bonus: reward hypotheses that preserve the original
        #    OCR characters (fewer corrections = OCR already agreed).
        formatted_compact = state + district + series + number
        if len(raw_compact) == len(formatted_compact):
            matching = sum(
                1 for a, b in zip(raw_compact, formatted_compact) if a == b
            )
            score += matching * 2.0
        
        # 7. Penalty for corrections
        score -= corrections * 8.0
        
        return score

    # ------------------------------------------------------------------
    # Legacy correction methods (kept for backward compatibility)
    # ------------------------------------------------------------------

    def _apply_ocr_corrections_alt(self, text: str) -> str:
        """
        Alternative OCR corrections are no longer used since we rely on the
        strict user-defined positional logic and the advanced candidate ranking
        in video_pipeline.py. We simply return the primary strict corrections.
        """
        return self._apply_ocr_corrections(text)
    
    def _apply_ocr_corrections(self, text: str) -> str:
        """
        Apply strict positional OCR corrections based on user logic:
        - First 2 characters must be letters
        - 3rd character must be a number
        - Last 4 characters must be numbers
        - 5th character from last must be a letter
        - Middle characters left ambiguous
        """
        if len(text) < 7:
            return text
            
        result = list(text)
        
        digit_to_letter = {'0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '7': 'T', '8': 'B'}
        letter_to_digit = {'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'B': '8', 'T': '7', 'D': '0', 'Q': '0'}
        
        # 1. First 2 characters must be letters
        for i in range(2):
            if result[i] in digit_to_letter:
                result[i] = digit_to_letter[result[i]]
                
        # 2a. 3rd character must be a number
        if result[2] in letter_to_digit:
            result[2] = letter_to_digit[result[2]]
            
        # 2b. 4th character heuristic: if it strongly resembles a digit, assume it's
        # the second half of a 2-digit district code. (Fixes HR 2S -> HR 25).
        # Otherwise, if it resembles a letter, it must be the start of the series.
        if len(result) > 3:
            if result[3] in letter_to_digit:
                result[3] = letter_to_digit[result[3]]
            elif result[3] in digit_to_letter:
                result[3] = digit_to_letter[result[3]]
                
        # 2c. Middle characters (index 4 up to the padding) MUST be letters (Series region)
        for i in range(4, len(result) - 5):
            if result[i] in digit_to_letter:
                result[i] = digit_to_letter[result[i]]
            
        # 3. Last 4 characters must be numbers
        for i in range(len(result) - 4, len(result)):
            if result[i] in letter_to_digit:
                result[i] = letter_to_digit[result[i]]
                
        # 4. 5th character from last must be a letter
        if len(result) >= 5:
            if result[-5] in digit_to_letter:
                result[-5] = digit_to_letter[result[-5]]
                
        return ''.join(result)
    
    def format_plate(self, text: str) -> str:
        """
        Format text as a standard Indian license plate
        
        Args:
            text: OCR output text
            
        Returns:
            Formatted plate number (e.g., "MH 12 AB 1234")
        """
        components = self.extract_components(text)
        
        if components:
            state, district, series, number = components
            
            # Validate state code
            if state not in self.state_codes and state != 'BH':
                # Try to find closest match
                state = self._find_closest_state(state)
            
            # Keep district and number as-is (no zero padding)
            
            return f"{state} {district} {series} {number}"
        
        # If pattern matching failed, just clean and return
        return self.clean_text(text)
    
    def _find_closest_state(self, code: str) -> str:
        """Find the closest matching state code"""
        if len(code) != 2:
            return code
        
        # Check for common OCR errors in state codes
        corrections = {
            'NH': 'MH',  # Maharashtra
            'OK': 'DL',  # Delhi
            'KK': 'KA',  # Karnataka
            'RI': 'RJ',  # Rajasthan
            'OL': 'DL',  # Delhi
        }
        
        if code in corrections:
            return corrections[code]
        
        return code
    
    def validate_plate(self, text: str) -> Tuple[bool, str]:
        """
        Validate if text is a valid Indian license plate
        
        Args:
            text: Plate text to validate
            
        Returns:
            Tuple of (is_valid, formatted_plate)
        """
        components = self.extract_components(text)
        
        if not components:
            return False, self.clean_text(text)
        
        state, district, series, number = components
        
        # Validate state code
        is_valid_state = state in self.state_codes or state == 'BH'
        
        # Validate district (1-99)
        try:
            dist_num = int(district)
            is_valid_district = 1 <= dist_num <= 99
        except ValueError:
            is_valid_district = False
        
        # Validate number (1-9999)
        try:
            num = int(number)
            is_valid_number = 1 <= num <= 9999
        except ValueError:
            is_valid_number = False
        
        is_valid = is_valid_state and is_valid_district and is_valid_number
        formatted = self.format_plate(text)
        
        return is_valid, formatted


def format_indian_plate(text: str) -> str:
    """
    Convenience function to format an Indian license plate
    
    Args:
        text: Raw OCR output
        
    Returns:
        Formatted Indian license plate
    """
    formatter = IndianPlateFormatter()
    return formatter.format_plate(text)


def validate_indian_plate(text: str) -> Tuple[bool, str]:
    """
    Convenience function to validate an Indian license plate
    
    Args:
        text: Raw OCR output
        
    Returns:
        Tuple of (is_valid, formatted_plate)
    """
    formatter = IndianPlateFormatter()
    return formatter.validate_plate(text)


# Test the formatter
if __name__ == "__main__":
    formatter = IndianPlateFormatter()
    
    test_cases = [
        "IND MH 12 AB 3456",
        "AND DL 7CQ 1939",
        "MH43CC1745/",
        "KA 64 N 0099",
        "MH20 DV2363",
        "PB46 DZ687",
        "MHG7AG4423",
        "WP53@VGOOD",
        "#R123C0547 1",
        # --- Bug 1 regression tests (L→1 in trucks) ---
        "DL1LAM5335",       # should → DL 1 LAM 5335
        "DL11AM5335",       # ambiguous: could be DL 11 AM or DL 1 LAM
        "DL1LAG3173",       # should → DL 1 LAG 3173
        "DL1LY0814",        # should → DL 1 LY 0814
        # --- Bug 2 regression tests (Q→D) ---
        "DL10CQ7762",       # should → DL 10 CQ 7762
        "DL5CQ6664",        # should → DL 5 CQ 6664
        # --- Bug 2b: OCR reads Q as D in series position ---
        "DL1LAD7465",       # should → DL 1 LAQ 7465 (Q misread as D)
        # --- Standard plates ---
        "DL8CBG2956",       # should → DL 8 CBG 2956
        "HR96A8471",        # should → HR 96 A 8471
        "UP14CY7771",       # should → UP 14 CY 7771
    ]
    
    print("Indian License Plate Formatter Test")
    print("=" * 60)
    
    for test in test_cases:
        is_valid, formatted = formatter.validate_plate(test)
        status = "✓" if is_valid else "✗"
        print(f"{status} '{test}' -> '{formatted}'")
