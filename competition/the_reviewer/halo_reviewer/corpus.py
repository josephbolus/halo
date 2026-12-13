"""Seed corpus: small, clean, original Python functions with unit tests.

Every function here was written for this project (no third-party code, no
license encumbrance). Each entry carries assert-based tests; the dataset
builder requires the clean version to pass all of them and only keeps a
mutation when it breaks at least one.

Entry shape: {"source_id", "domain", "code", "tests": [assert strings]}.
"""

CORPUS: list[dict] = [
    # ------------------------------------------------------------- strings
    {
        "source_id": "str_reverse_words",
        "domain": "string processing",
        "code": '''def reverse_words(sentence):
    words = sentence.split(" ")
    result = []
    for i in range(len(words) - 1, -1, -1):
        result.append(words[i])
    return " ".join(result)
''',
        "tests": [
            'assert reverse_words("one two three") == "three two one"',
            'assert reverse_words("hello") == "hello"',
            'assert reverse_words("a b") == "b a"',
        ],
    },
    {
        "source_id": "str_is_palindrome",
        "domain": "string processing",
        "code": '''def is_palindrome(text):
    cleaned = text.lower()
    left = 0
    right = len(cleaned) - 1
    while left < right:
        if cleaned[left] != cleaned[right]:
            return False
        left = left + 1
        right = right - 1
    return True
''',
        "tests": [
            'assert is_palindrome("Racecar") == True',
            'assert is_palindrome("hello") == False',
            'assert is_palindrome("abba") == True',
            'assert is_palindrome("abc") == False',
        ],
    },
    {
        "source_id": "str_count_vowels",
        "domain": "string processing",
        "code": '''def count_vowels(text):
    vowels = "aeiou"
    count = 0
    for ch in text.lower():
        if ch in vowels:
            count = count + 1
    return count
''',
        "tests": [
            'assert count_vowels("hello") == 2',
            'assert count_vowels("xyz") == 0',
            'assert count_vowels("AEIOU") == 5',
            'assert count_vowels("banana") == 3',
        ],
    },
    {
        "source_id": "str_truncate",
        "domain": "string processing",
        "code": '''def truncate(text, max_len):
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."
''',
        "tests": [
            'assert truncate("short", 10) == "short"',
            'assert truncate("a very long string", 10) == "a very ..."',
            'assert truncate("exactlyten", 10) == "exactlyten"',
        ],
    },
    {
        "source_id": "str_camel_to_snake",
        "domain": "string processing",
        "code": '''def camel_to_snake(name):
    result = ""
    for ch in name:
        if ch.isupper():
            result = result + "_" + ch.lower()
        else:
            result = result + ch
    if result.startswith("_"):
        result = result[1:]
    return result
''',
        "tests": [
            'assert camel_to_snake("camelCase") == "camel_case"',
            'assert camel_to_snake("simple") == "simple"',
            'assert camel_to_snake("MyName") == "my_name"',
        ],
    },
    {
        "source_id": "str_count_words",
        "domain": "string processing",
        "code": '''def count_words(text):
    if text.strip() == "":
        return 0
    count = 1
    in_space = False
    for ch in text.strip():
        if ch == " " and not in_space:
            count = count + 1
            in_space = True
        elif ch != " ":
            in_space = False
    return count
''',
        "tests": [
            'assert count_words("one two three") == 3',
            'assert count_words("") == 0',
            'assert count_words("hello") == 1',
            'assert count_words("a  b") == 2',
        ],
    },
    {
        "source_id": "str_is_anagram",
        "domain": "string processing",
        "code": '''def is_anagram(first, second):
    if len(first) != len(second):
        return False
    counts = {}
    for ch in first:
        counts[ch] = counts.get(ch, 0) + 1
    for ch in second:
        if ch not in counts or counts[ch] == 0:
            return False
        counts[ch] = counts[ch] - 1
    return True
''',
        "tests": [
            'assert is_anagram("listen", "silent") == True',
            'assert is_anagram("hello", "world") == False',
            'assert is_anagram("aab", "aba") == True',
            'assert is_anagram("aab", "abb") == False',
        ],
    },
    {
        "source_id": "str_dedupe_chars",
        "domain": "string processing",
        "code": '''def dedupe_chars(text):
    seen = []
    result = ""
    for ch in text:
        if ch not in seen:
            seen.append(ch)
            result = result + ch
    return result
''',
        "tests": [
            'assert dedupe_chars("banana") == "ban"',
            'assert dedupe_chars("abc") == "abc"',
            'assert dedupe_chars("aabbcc") == "abc"',
            'assert dedupe_chars("") == ""',
        ],
    },
    # ---------------------------------------------------------------- math
    {
        "source_id": "math_clamp",
        "domain": "math",
        "code": '''def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value
''',
        "tests": [
            "assert clamp(5, 0, 10) == 5",
            "assert clamp(-3, 0, 10) == 0",
            "assert clamp(99, 0, 10) == 10",
            "assert clamp(0, 0, 10) == 0",
        ],
    },
    {
        "source_id": "math_is_prime",
        "domain": "math",
        "code": '''def is_prime(n):
    if n < 2:
        return False
    divisor = 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor = divisor + 1
    return True
''',
        "tests": [
            "assert is_prime(7) == True",
            "assert is_prime(10) == False",
            "assert is_prime(2) == True",
            "assert is_prime(1) == False",
            "assert is_prime(29) == True",
        ],
    },
    {
        "source_id": "math_gcd",
        "domain": "math",
        "code": '''def gcd(a, b):
    while b != 0:
        remainder = a % b
        a = b
        b = remainder
    return a
''',
        "tests": [
            "assert gcd(12, 8) == 4",
            "assert gcd(17, 5) == 1",
            "assert gcd(100, 25) == 25",
            "assert gcd(7, 7) == 7",
        ],
    },
    {
        "source_id": "math_factorial",
        "domain": "math",
        "code": '''def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result = result * i
    return result
''',
        "tests": [
            "assert factorial(0) == 1",
            "assert factorial(5) == 120",
            "assert factorial(3) == 6",
        ],
    },
    {
        "source_id": "math_average",
        "domain": "math",
        "code": '''def average(numbers):
    total = 0
    for value in numbers:
        total = total + value
    return total / len(numbers)
''',
        "tests": [
            "assert average([2, 4, 6]) == 4.0",
            "assert average([10]) == 10.0",
            "assert average([1, 2]) == 1.5",
        ],
    },
    {
        "source_id": "math_median",
        "domain": "math",
        "code": '''def median(numbers):
    ordered = sorted(numbers)
    n = len(ordered)
    middle = n // 2
    if n % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2
''',
        "tests": [
            "assert median([3, 1, 2]) == 2",
            "assert median([1, 2, 3, 4]) == 2.5",
            "assert median([5]) == 5",
            "assert median([10, 20]) == 15.0",
        ],
    },
    {
        "source_id": "math_percentage",
        "domain": "math",
        "code": '''def percentage(part, whole):
    if whole == 0:
        return 0.0
    return part * 100 / whole
''',
        "tests": [
            "assert percentage(25, 200) == 12.5",
            "assert percentage(1, 4) == 25.0",
            "assert percentage(0, 10) == 0.0",
            "assert percentage(5, 0) == 0.0",
        ],
    },
    {
        "source_id": "math_sum_of_squares",
        "domain": "math",
        "code": '''def sum_of_squares(n):
    total = 0
    for i in range(1, n + 1):
        total = total + i * i
    return total
''',
        "tests": [
            "assert sum_of_squares(1) == 1",
            "assert sum_of_squares(3) == 14",
            "assert sum_of_squares(4) == 30",
        ],
    },
    # ------------------------------------------------------- data structures
    {
        "source_id": "ds_dedupe_preserve_order",
        "domain": "data structures",
        "code": '''def dedupe_preserve_order(items):
    seen = []
    result = []
    for item in items:
        if item not in seen:
            seen.append(item)
            result.append(item)
    return result
''',
        "tests": [
            "assert dedupe_preserve_order([3, 1, 3, 2, 1]) == [3, 1, 2]",
            "assert dedupe_preserve_order([]) == []",
            "assert dedupe_preserve_order([7, 7, 7]) == [7]",
        ],
    },
    {
        "source_id": "ds_find_max_index",
        "domain": "data structures",
        "code": '''def find_max_index(values):
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best
''',
        "tests": [
            "assert find_max_index([1, 9, 3]) == 1",
            "assert find_max_index([5, 2, 8, 1]) == 2",
            "assert find_max_index([4]) == 0",
        ],
    },
    {
        "source_id": "ds_merge_sorted",
        "domain": "data structures",
        "code": '''def merge_sorted(left, right):
    merged = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i = i + 1
        else:
            merged.append(right[j])
            j = j + 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged
''',
        "tests": [
            "assert merge_sorted([1, 3, 5], [2, 4]) == [1, 2, 3, 4, 5]",
            "assert merge_sorted([], [1]) == [1]",
            "assert merge_sorted([2], []) == [2]",
            "assert merge_sorted([1, 2], [3, 4]) == [1, 2, 3, 4]",
        ],
    },
    {
        "source_id": "ds_count_frequency",
        "domain": "data structures",
        "code": '''def count_frequency(items):
    counts = {}
    for item in items:
        if item in counts:
            counts[item] = counts[item] + 1
        else:
            counts[item] = 1
    return counts
''',
        "tests": [
            'assert count_frequency(["a", "b", "a"]) == {"a": 2, "b": 1}',
            "assert count_frequency([]) == {}",
            "assert count_frequency([1, 1, 1]) == {1: 3}",
        ],
    },
    {
        "source_id": "ds_second_largest",
        "domain": "data structures",
        "code": '''def second_largest(values):
    largest = values[0]
    runner_up = None
    for value in values[1:]:
        if value > largest:
            runner_up = largest
            largest = value
        elif runner_up is None or value > runner_up:
            if value < largest:
                runner_up = value
    return runner_up
''',
        "tests": [
            "assert second_largest([1, 5, 3]) == 3",
            "assert second_largest([10, 20, 30]) == 20",
            "assert second_largest([30, 20, 10]) == 20",
        ],
    },
    {
        "source_id": "ds_rotate_left",
        "domain": "data structures",
        "code": '''def rotate_left(items, positions):
    if len(items) == 0:
        return []
    shift = positions % len(items)
    return items[shift:] + items[:shift]
''',
        "tests": [
            "assert rotate_left([1, 2, 3, 4], 1) == [2, 3, 4, 1]",
            "assert rotate_left([1, 2, 3], 3) == [1, 2, 3]",
            "assert rotate_left([1, 2, 3], 4) == [2, 3, 1]",
            "assert rotate_left([], 2) == []",
        ],
    },
    {
        "source_id": "ds_binary_search",
        "domain": "data structures",
        "code": '''def binary_search(values, target):
    low = 0
    high = len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        elif values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
''',
        "tests": [
            "assert binary_search([1, 3, 5, 7], 5) == 2",
            "assert binary_search([1, 3, 5, 7], 4) == -1",
            "assert binary_search([2, 4, 6], 2) == 0",
            "assert binary_search([2, 4, 6], 6) == 2",
        ],
    },
    {
        "source_id": "ds_flatten_once",
        "domain": "data structures",
        "code": '''def flatten_once(nested):
    flat = []
    for inner in nested:
        for item in inner:
            flat.append(item)
    return flat
''',
        "tests": [
            "assert flatten_once([[1, 2], [3], []]) == [1, 2, 3]",
            "assert flatten_once([]) == []",
            "assert flatten_once([[5]]) == [5]",
        ],
    },
    # -------------------------------------------------------------- parsing
    {
        "source_id": "parse_int_or_default",
        "domain": "parsing",
        "code": '''def parse_int_or_default(text, default):
    stripped = text.strip()
    if stripped == "":
        return default
    sign = 1
    digits = stripped
    if stripped[0] == "-":
        sign = -1
        digits = stripped[1:]
    if not digits.isdigit():
        return default
    return sign * int(digits)
''',
        "tests": [
            'assert parse_int_or_default("42", 0) == 42',
            'assert parse_int_or_default("abc", -1) == -1',
            'assert parse_int_or_default("-7", 0) == -7',
            'assert parse_int_or_default("  ", 9) == 9',
        ],
    },
    {
        "source_id": "parse_extract_numbers",
        "domain": "parsing",
        "code": '''def extract_numbers(text):
    numbers = []
    current = ""
    for ch in text:
        if ch.isdigit():
            current = current + ch
        elif current != "":
            numbers.append(int(current))
            current = ""
    if current != "":
        numbers.append(int(current))
    return numbers
''',
        "tests": [
            'assert extract_numbers("a12b3") == [12, 3]',
            'assert extract_numbers("no digits") == []',
            'assert extract_numbers("100 and 200") == [100, 200]',
            'assert extract_numbers("7") == [7]',
        ],
    },
    {
        "source_id": "parse_split_csv_line",
        "domain": "parsing",
        "code": '''def split_csv_line(line):
    fields = []
    current = ""
    for ch in line:
        if ch == ",":
            fields.append(current)
            current = ""
        else:
            current = current + ch
    fields.append(current)
    return fields
''',
        "tests": [
            'assert split_csv_line("a,b,c") == ["a", "b", "c"]',
            'assert split_csv_line("single") == ["single"]',
            'assert split_csv_line("a,,c") == ["a", "", "c"]',
            'assert split_csv_line("") == [""]',
        ],
    },
    {
        "source_id": "parse_count_lines",
        "domain": "parsing",
        "code": '''def count_nonempty_lines(text):
    count = 0
    for line in text.split("\\n"):
        if line.strip() != "":
            count = count + 1
    return count
''',
        "tests": [
            'assert count_nonempty_lines("a\\nb\\nc") == 3',
            'assert count_nonempty_lines("a\\n\\nb") == 2',
            'assert count_nonempty_lines("") == 0',
        ],
    },
    # ----------------------------------------------------------- date logic
    {
        "source_id": "date_is_leap_year",
        "domain": "date logic",
        "code": '''def is_leap_year(year):
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
''',
        "tests": [
            "assert is_leap_year(2000) == True",
            "assert is_leap_year(1900) == False",
            "assert is_leap_year(2024) == True",
            "assert is_leap_year(2023) == False",
        ],
    },
    {
        "source_id": "date_days_in_month",
        "domain": "date logic",
        "code": '''def days_in_month(year, month):
    lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if month == 2 and is_leap_year(year):
        return 29
    return lengths[month - 1]


def is_leap_year(year):
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0
''',
        "tests": [
            "assert days_in_month(2024, 2) == 29",
            "assert days_in_month(2023, 2) == 28",
            "assert days_in_month(2023, 1) == 31",
            "assert days_in_month(2023, 4) == 30",
        ],
    },
    {
        "source_id": "date_day_of_year_offset",
        "domain": "date logic",
        "code": '''def days_before_month(month):
    lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    total = 0
    for m in range(1, month):
        total = total + lengths[m - 1]
    return total
''',
        "tests": [
            "assert days_before_month(1) == 0",
            "assert days_before_month(2) == 31",
            "assert days_before_month(3) == 59",
            "assert days_before_month(12) == 334",
        ],
    },
    {
        "source_id": "date_minutes_to_clock",
        "domain": "date logic",
        "code": '''def minutes_to_clock(total_minutes):
    hours = total_minutes // 60
    minutes = total_minutes % 60
    if minutes < 10:
        return str(hours) + ":0" + str(minutes)
    return str(hours) + ":" + str(minutes)
''',
        "tests": [
            'assert minutes_to_clock(0) == "0:00"',
            'assert minutes_to_clock(75) == "1:15"',
            'assert minutes_to_clock(605) == "10:05"',
            'assert minutes_to_clock(60) == "1:00"',
        ],
    },
    # --------------------------------------- scale-up batch (Dec 1, run 2)
    # Loop/slice-rich, docstringed functions: feeds the starved off_by_one
    # operator and breaks the no-docstring toy-corpus pattern.
    {
        "source_id": "arr_window_sum",
        "domain": "data structures",
        "code": '''def window_sum(values, size):
    """Sum of the first window of `size` elements."""
    total = 0
    for i in range(size):
        total = total + values[i]
    return total
''',
        "tests": [
            "assert window_sum([1, 2, 3, 4], 2) == 3",
            "assert window_sum([5, 5, 5], 3) == 15",
            "assert window_sum([7], 1) == 7",
        ],
    },
    {
        "source_id": "arr_every_other",
        "domain": "data structures",
        "code": '''def every_other(values):
    """Elements at even indices, in order."""
    result = []
    for i in range(0, len(values), 2):
        result.append(values[i])
    return result
''',
        "tests": [
            "assert every_other([1, 2, 3, 4, 5]) == [1, 3, 5]",
            "assert every_other([9]) == [9]",
            "assert every_other([]) == []",
        ],
    },
    {
        "source_id": "str_last_n",
        "domain": "string processing",
        "code": '''def last_n(text, n):
    """The last n characters of text."""
    if n >= len(text):
        return text
    return text[len(text) - n:]
''',
        "tests": [
            'assert last_n("hello", 2) == "lo"',
            'assert last_n("abc", 5) == "abc"',
            'assert last_n("abcdef", 3) == "def"',
        ],
    },
    {
        "source_id": "arr_count_greater",
        "domain": "data structures",
        "code": '''def count_greater(values, threshold):
    """How many values are strictly greater than threshold."""
    count = 0
    for i in range(len(values)):
        if values[i] > threshold:
            count = count + 1
    return count
''',
        "tests": [
            "assert count_greater([1, 5, 3, 9], 4) == 2",
            "assert count_greater([1, 2], 5) == 0",
            "assert count_greater([10, 10], 9) == 2",
        ],
    },
    {
        "source_id": "math_sum_to_n",
        "domain": "math",
        "code": '''def sum_to_n(n):
    """1 + 2 + ... + n."""
    total = 0
    for i in range(1, n + 1):
        total = total + i
    return total
''',
        "tests": [
            "assert sum_to_n(3) == 6",
            "assert sum_to_n(1) == 1",
            "assert sum_to_n(10) == 55",
        ],
    },
    {
        "source_id": "arr_drop_first",
        "domain": "data structures",
        "code": '''def drop_first(values, k):
    """Values with the first k elements removed."""
    result = []
    for i in range(k, len(values)):
        result.append(values[i])
    return result
''',
        "tests": [
            "assert drop_first([1, 2, 3, 4], 2) == [3, 4]",
            "assert drop_first([1, 2], 0) == [1, 2]",
            "assert drop_first([1, 2], 2) == []",
        ],
    },
    {
        "source_id": "str_interleave_take",
        "domain": "string processing",
        "code": '''def take_chars(text, start, stop):
    """Characters text[start:stop]."""
    return text[start:stop]
''',
        "tests": [
            'assert take_chars("abcdef", 1, 4) == "bcd"',
            'assert take_chars("hello", 0, 5) == "hello"',
            'assert take_chars("hello", 2, 3) == "l"',
        ],
    },
    {
        "source_id": "arr_prefix_sums",
        "domain": "data structures",
        "code": '''def prefix_sums(values):
    """Running totals: out[i] is sum of values[:i+1]."""
    result = []
    total = 0
    for i in range(len(values)):
        total = total + values[i]
        result.append(total)
    return result
''',
        "tests": [
            "assert prefix_sums([1, 2, 3]) == [1, 3, 6]",
            "assert prefix_sums([]) == []",
            "assert prefix_sums([5]) == [5]",
        ],
    },
    {
        "source_id": "math_countdown_sum",
        "domain": "math",
        "code": '''def countdown_sum(n):
    """Sum n + (n-1) + ... + 1 using a while loop."""
    total = 0
    while n > 0:
        total = total + n
        n = n - 1
    return total
''',
        "tests": [
            "assert countdown_sum(3) == 6",
            "assert countdown_sum(0) == 0",
            "assert countdown_sum(5) == 15",
        ],
    },
    {
        "source_id": "arr_find_last_index",
        "domain": "data structures",
        "code": '''def find_last_index(values, target):
    """Index of the last occurrence of target, or -1."""
    found = -1
    for i in range(len(values)):
        if values[i] == target:
            found = i
    return found
''',
        "tests": [
            "assert find_last_index([1, 2, 1, 3], 1) == 2",
            "assert find_last_index([1, 2], 9) == -1",
            "assert find_last_index([7, 7], 7) == 1",
        ],
    },
    {
        "source_id": "str_repeat_join",
        "domain": "string processing",
        "code": '''def repeat_join(word, times, sep):
    """word repeated `times`, joined by sep."""
    parts = []
    for i in range(times):
        parts.append(word)
    return sep.join(parts)
''',
        "tests": [
            'assert repeat_join("ab", 3, "-") == "ab-ab-ab"',
            'assert repeat_join("x", 1, "-") == "x"',
            'assert repeat_join("x", 0, "-") == ""',
        ],
    },
    {
        "source_id": "arr_clamp_all",
        "domain": "data structures",
        "code": '''def clamp_all(values, low, high):
    """Each value clamped into [low, high]."""
    result = []
    for i in range(len(values)):
        v = values[i]
        if v < low:
            v = low
        if v > high:
            v = high
        result.append(v)
    return result
''',
        "tests": [
            "assert clamp_all([1, 5, 9], 2, 6) == [2, 5, 6]",
            "assert clamp_all([3], 0, 10) == [3]",
            "assert clamp_all([], 0, 1) == []",
        ],
    },
]
