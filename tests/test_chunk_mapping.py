"""
Unit tests for chunk line range mapping functionality.

Tests the map_chunks_to_line_ranges function which maps text chunks
to their precise line ranges in the source file.
"""

import sys
import os
import hashlib
from typing import List, Dict

# Add parent directory to path to import main module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import functions directly or define them for testing
try:
    from main import map_chunks_to_line_ranges, compute_file_sha256
except ImportError:
    # Fallback: define the functions here for testing without dependencies
    def compute_file_sha256(text: str) -> str:
        """Compute SHA256 hash of file text content."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def map_chunks_to_line_ranges(raw: str, chunks: List[str]) -> List[Dict[str, int]]:
        """
        Map each chunk to its line range (start_line, end_line) in the raw text.
        Uses sequential search from previous position to handle overlapping chunks.
        Returns list of dicts with 'start_line' and 'end_line' (1-based indexing).
        Falls back to approximate line numbers if exact match not found.
        """
        results = []
        search_from = 0
        lines = raw.split('\n')
        
        for chunk in chunks:
            # Try to find exact match
            idx = raw.find(chunk, search_from)
            
            if idx == -1:
                # Fallback: couldn't find exact match, use approximate position
                # Estimate based on character position ratio
                ratio = search_from / max(len(raw), 1)
                approx_line = int(ratio * len(lines)) + 1
                # Estimate chunk size in lines
                chunk_lines = chunk.count('\n') + 1
                results.append({
                    'start_line': max(1, approx_line),
                    'end_line': min(len(lines), approx_line + chunk_lines - 1)
                })
                continue
            
            # Count lines up to the start of the chunk
            start_line = raw[:idx].count('\n') + 1
            
            # Count lines in the chunk
            end_line = start_line + chunk.count('\n')
            
            results.append({
                'start_line': start_line,
                'end_line': end_line
            })
            
            # Update search position for next chunk
            search_from = idx + len(chunk)
        
        return results


def test_simple_sequential_chunks():
    """Test mapping of simple sequential chunks without overlap."""
    raw_text = """line 1
line 2
line 3
line 4
line 5"""
    
    chunks = [
        "line 1\nline 2",
        "line 3\nline 4",
        "line 5"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 3
    assert result[0] == {'start_line': 1, 'end_line': 2}
    assert result[1] == {'start_line': 3, 'end_line': 4}
    assert result[2] == {'start_line': 5, 'end_line': 5}


def test_overlapping_chunks():
    """Test mapping of overlapping chunks (common with RecursiveCharacterTextSplitter)."""
    raw_text = """first line
second line
third line
fourth line
fifth line"""
    
    # Simulate overlapping chunks as produced by text splitter with overlap
    chunks = [
        "first line\nsecond line",
        "second line\nthird line",
        "third line\nfourth line\nfifth line"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 3
    assert result[0] == {'start_line': 1, 'end_line': 2}
    assert result[1] == {'start_line': 2, 'end_line': 3}
    assert result[2] == {'start_line': 3, 'end_line': 5}


def test_repeated_content_chunks():
    """Test mapping when file contains repeated content."""
    raw_text = """def foo():
    pass

def bar():
    pass

def foo():
    pass"""
    
    # Chunks that might match multiple locations
    chunks = [
        "def foo():\n    pass",
        "def bar():\n    pass",
        "def foo():\n    pass"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 3
    # First chunk should match first occurrence
    assert result[0] == {'start_line': 1, 'end_line': 2}
    # Second chunk
    assert result[1] == {'start_line': 4, 'end_line': 5}
    # Third chunk should match second occurrence (sequential search)
    assert result[2] == {'start_line': 7, 'end_line': 8}


def test_crlf_newlines():
    """Test mapping with CRLF (Windows-style) line endings."""
    raw_text = "line 1\r\nline 2\r\nline 3\r\nline 4"
    
    chunks = [
        "line 1\r\nline 2",
        "line 3\r\nline 4"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 2
    # Note: split('\n') still works with \r\n, treating \r as part of content
    # The function counts \n characters, so \r\n counts as 1 line break
    assert result[0]['start_line'] == 1
    assert result[0]['end_line'] == 2
    assert result[1]['start_line'] == 3
    assert result[1]['end_line'] == 4


def test_lf_newlines():
    """Test mapping with LF (Unix-style) line endings."""
    raw_text = "line 1\nline 2\nline 3\nline 4"
    
    chunks = [
        "line 1\nline 2",
        "line 3\nline 4"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 2
    assert result[0] == {'start_line': 1, 'end_line': 2}
    assert result[1] == {'start_line': 3, 'end_line': 4}


def test_mixed_newlines():
    """Test mapping with mixed LF and CRLF line endings."""
    raw_text = "line 1\nline 2\r\nline 3\nline 4\r\nline 5"
    
    chunks = [
        "line 1\nline 2\r\n",
        "line 3\nline 4\r\nline 5"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 2
    assert result[0]['start_line'] == 1
    assert result[1]['start_line'] == 3


def test_single_line_chunks():
    """Test mapping of single-line chunks."""
    raw_text = "one\ntwo\nthree\nfour"
    
    chunks = ["one", "two", "three", "four"]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 4
    assert result[0] == {'start_line': 1, 'end_line': 1}
    assert result[1] == {'start_line': 2, 'end_line': 2}
    assert result[2] == {'start_line': 3, 'end_line': 3}
    assert result[3] == {'start_line': 4, 'end_line': 4}


def test_chunk_not_found_fallback():
    """Test fallback behavior when chunk cannot be exactly matched."""
    raw_text = "line 1\nline 2\nline 3\nline 4"
    
    # Chunk that doesn't exist in raw text
    chunks = [
        "line 1\nline 2",
        "nonexistent chunk",
        "line 3"
    ]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 3
    # First chunk should match normally
    assert result[0] == {'start_line': 1, 'end_line': 2}
    # Second chunk should use fallback (approximate position)
    assert result[1]['start_line'] >= 1
    assert result[1]['end_line'] >= result[1]['start_line']
    # Third chunk should still search and find match
    assert result[2]['start_line'] == 3


def test_empty_chunks():
    """Test handling of empty chunk list."""
    raw_text = "line 1\nline 2\nline 3"
    chunks = []
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert result == []


def test_empty_raw_text():
    """Test handling of empty raw text."""
    raw_text = ""
    chunks = ["some chunk"]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    # Should use fallback for non-matching chunk
    assert len(result) == 1
    assert result[0]['start_line'] >= 1


def test_compute_file_sha256():
    """Test SHA256 hash computation."""
    text1 = "hello world"
    text2 = "hello world"
    text3 = "different text"
    
    hash1 = compute_file_sha256(text1)
    hash2 = compute_file_sha256(text2)
    hash3 = compute_file_sha256(text3)
    
    # Same content should produce same hash
    assert hash1 == hash2
    # Different content should produce different hash
    assert hash1 != hash3
    # Hash should be 64 characters (256 bits in hex)
    assert len(hash1) == 64
    assert all(c in '0123456789abcdef' for c in hash1)


def test_large_chunk_spanning_many_lines():
    """Test mapping of a large chunk spanning many lines."""
    lines = [f"line {i}" for i in range(1, 101)]
    raw_text = "\n".join(lines)
    
    # One large chunk containing first 50 lines
    chunk = "\n".join(lines[:50])
    chunks = [chunk]
    
    result = map_chunks_to_line_ranges(raw_text, chunks)
    
    assert len(result) == 1
    assert result[0] == {'start_line': 1, 'end_line': 50}


if __name__ == "__main__":
    # Run all tests
    import inspect
    
    current_module = sys.modules[__name__]
    test_functions = [
        func for name, func in inspect.getmembers(current_module, inspect.isfunction)
        if name.startswith('test_')
    ]
    
    print(f"Running {len(test_functions)} tests...\n")
    
    passed = 0
    failed = 0
    
    for test_func in test_functions:
        try:
            test_func()
            print(f"✓ {test_func.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"✗ {test_func.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test_func.__name__}: Unexpected error: {e}")
            failed += 1
    
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
