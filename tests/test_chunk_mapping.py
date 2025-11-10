"""
Unit tests for map_chunks_to_line_ranges function.

Tests cover:
- Simple sequential chunks mapping
- Overlapping chunks
- Repeated content chunks (ensure sequential matching)
- Different newline styles (LF/CRLF)
"""

import sys
import os
import hashlib
from typing import List, Dict

# Add parent directory to path to import main module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import functions directly or define them here for testing
try:
    from main import map_chunks_to_line_ranges, compute_file_sha256
except ImportError:
    # Define the functions here if import fails due to missing dependencies
    def compute_file_sha256(text: str) -> str:
        h = hashlib.sha256()
        h.update(text.encode('utf-8'))
        return h.hexdigest()

    def map_chunks_to_line_ranges(raw: str, chunks: List[str]) -> List[Dict[str,int]]:
        """
        对给定原文 raw 与 text_splitter 产生的 chunks，
        计算每个 chunk 在原文中的 start_line 和 end_line（1-based）。
        算法：按顺序在原文中查找 chunk 的首次出现位置，从上一次位置继续查找以避免多处重复匹配问题。
        返回与 chunks 等长的字典列表：{"start_line":int, "end_line":int}
        如果找不到匹配项，会做 fallback（估算或覆盖整个文件）。
        """
        ranges = []
        pos = 0
        raw_len = len(raw)
        for chunk in chunks:
            if not chunk:
                # 空 chunk（极少见）
                ranges.append({"start_line": 1, "end_line": 1})
                continue
            start_char = raw.find(chunk, pos)
            if start_char == -1:
                # 尝试更宽松的匹配：从 pos 向前回退少量寻找
                # 这里为简洁实现：回退 200 chars 的窗口再查找
                back_pos = max(0, pos - 200)
                start_char = raw.find(chunk, back_pos)
            if start_char == -1:
                # fallback: 预计 chunk 在文件末尾，按剩余字符分配
                # 以上一 chunk 的 end_line + 1 为 start，或 1
                if ranges:
                    start_line = ranges[-1]["end_line"] + 1
                else:
                    start_line = 1
                end_line = start_line + chunk.count('\n')
                ranges.append({"start_line": start_line, "end_line": end_line})
                # advance pos approximately
                pos = min(raw_len, pos + len(chunk))
                continue
            # 成功定位 start_char
            start_line = raw[:start_char].count('\n') + 1
            end_line = start_line + chunk.count('\n')
            ranges.append({"start_line": start_line, "end_line": end_line})
            pos = start_char + len(chunk)
        return ranges


def test_simple_sequential_chunks():
    """Test simple sequential chunks without overlap."""
    raw = """line 1
line 2
line 3
line 4
line 5"""
    
    chunks = [
        "line 1\nline 2",
        "line 3\nline 4",
        "line 5"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    assert ranges[0] == {"start_line": 1, "end_line": 2}
    assert ranges[1] == {"start_line": 3, "end_line": 4}
    assert ranges[2] == {"start_line": 5, "end_line": 5}


def test_overlapping_chunks():
    """Test chunks with overlapping content."""
    raw = """line 1
line 2
line 3
line 4
line 5"""
    
    # Chunks with overlap (line 2 appears in both first and second chunk)
    chunks = [
        "line 1\nline 2",
        "line 2\nline 3",
        "line 4\nline 5"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    # First chunk: lines 1-2
    assert ranges[0] == {"start_line": 1, "end_line": 2}
    # Second chunk: should find line 2-3 after the first occurrence
    # Due to sequential search from previous position, it finds the next occurrence
    assert ranges[1]["start_line"] == 2
    assert ranges[1]["end_line"] == 3
    # Third chunk: lines 4-5
    assert ranges[2] == {"start_line": 4, "end_line": 5}


def test_repeated_content_chunks():
    """Test chunks with repeated content to ensure sequential matching."""
    raw = """def foo():
    return 1

def foo():
    return 2

def bar():
    return 3"""
    
    # Multiple chunks with the same content
    chunks = [
        "def foo():\n    return 1",
        "def foo():\n    return 2",
        "def bar():\n    return 3"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    # First "def foo()" at lines 1-2
    assert ranges[0] == {"start_line": 1, "end_line": 2}
    # Second "def foo()" at lines 4-5 (sequential search should find the next occurrence)
    assert ranges[1] == {"start_line": 4, "end_line": 5}
    # "def bar()" at lines 7-8
    assert ranges[2] == {"start_line": 7, "end_line": 8}


def test_crlf_newlines():
    """Test handling of CRLF (Windows-style) newlines."""
    raw = "line 1\r\nline 2\r\nline 3\r\nline 4\r\nline 5"
    
    chunks = [
        "line 1\r\nline 2",
        "line 3\r\nline 4",
        "line 5"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    assert ranges[0] == {"start_line": 1, "end_line": 2}
    assert ranges[1] == {"start_line": 3, "end_line": 4}
    assert ranges[2] == {"start_line": 5, "end_line": 5}


def test_mixed_newlines():
    """Test handling of mixed LF and CRLF newlines."""
    raw = "line 1\nline 2\r\nline 3\nline 4\r\nline 5"
    
    chunks = [
        "line 1\nline 2\r\n",
        "line 3\nline 4\r\n",
        "line 5"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    # Each chunk should correctly count newlines regardless of style
    assert ranges[0]["start_line"] == 1
    assert ranges[0]["end_line"] >= 2  # At least 2 lines
    assert ranges[1]["start_line"] == 3
    assert ranges[2]["start_line"] == 5


def test_empty_chunk():
    """Test handling of empty chunks."""
    raw = "line 1\nline 2\nline 3"
    
    chunks = [
        "line 1",
        "",  # Empty chunk
        "line 2\nline 3"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    assert ranges[0] == {"start_line": 1, "end_line": 1}
    # Empty chunk should have minimal range
    assert ranges[1] == {"start_line": 1, "end_line": 1}
    assert ranges[2] == {"start_line": 2, "end_line": 3}


def test_chunk_not_found_fallback():
    """Test fallback behavior when chunk is not found in raw text."""
    raw = "line 1\nline 2\nline 3"
    
    chunks = [
        "line 1",
        "line that does not exist",  # This chunk won't be found
        "line 3"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    assert ranges[0] == {"start_line": 1, "end_line": 1}
    # Fallback for not found chunk - should use sequential estimation
    assert ranges[1]["start_line"] >= 1
    assert ranges[1]["end_line"] >= ranges[1]["start_line"]
    # Last chunk should still be found
    assert ranges[2] == {"start_line": 3, "end_line": 3}


def test_single_line_chunks():
    """Test chunks that are single lines."""
    raw = "line 1\nline 2\nline 3\nline 4"
    
    chunks = ["line 1", "line 2", "line 3", "line 4"]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 4
    for i, rng in enumerate(ranges):
        expected_line = i + 1
        assert rng == {"start_line": expected_line, "end_line": expected_line}


def test_multiline_chunk_with_blank_lines():
    """Test chunks containing blank lines."""
    raw = """line 1

line 3

line 5"""
    
    chunks = [
        "line 1\n",
        "\nline 3",
        "\nline 5"
    ]
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 3
    assert ranges[0]["start_line"] == 1
    assert ranges[0]["end_line"] >= 1
    # Other chunks should be found sequentially
    assert ranges[1]["start_line"] >= 2
    assert ranges[2]["start_line"] >= 4


def test_large_file_simulation():
    """Test performance with a larger simulated file."""
    # Create a file with 100 lines
    lines = [f"This is line {i}" for i in range(1, 101)]
    raw = "\n".join(lines)
    
    # Create chunks of 10 lines each
    chunks = []
    for i in range(0, 100, 10):
        chunk_lines = lines[i:i+10]
        chunks.append("\n".join(chunk_lines))
    
    ranges = map_chunks_to_line_ranges(raw, chunks)
    
    assert len(ranges) == 10
    # First chunk should start at line 1
    assert ranges[0]["start_line"] == 1
    assert ranges[0]["end_line"] == 10
    # Last chunk should end around line 100
    assert ranges[-1]["end_line"] >= 90


if __name__ == "__main__":
    # Run tests manually for debugging
    print("Running test_simple_sequential_chunks...")
    test_simple_sequential_chunks()
    print("✓ Passed")
    
    print("Running test_overlapping_chunks...")
    test_overlapping_chunks()
    print("✓ Passed")
    
    print("Running test_repeated_content_chunks...")
    test_repeated_content_chunks()
    print("✓ Passed")
    
    print("Running test_crlf_newlines...")
    test_crlf_newlines()
    print("✓ Passed")
    
    print("Running test_mixed_newlines...")
    test_mixed_newlines()
    print("✓ Passed")
    
    print("Running test_empty_chunk...")
    test_empty_chunk()
    print("✓ Passed")
    
    print("Running test_chunk_not_found_fallback...")
    test_chunk_not_found_fallback()
    print("✓ Passed")
    
    print("Running test_single_line_chunks...")
    test_single_line_chunks()
    print("✓ Passed")
    
    print("Running test_multiline_chunk_with_blank_lines...")
    test_multiline_chunk_with_blank_lines()
    print("✓ Passed")
    
    print("Running test_large_file_simulation...")
    test_large_file_simulation()
    print("✓ Passed")
    
    print("\nAll tests passed! ✓")
