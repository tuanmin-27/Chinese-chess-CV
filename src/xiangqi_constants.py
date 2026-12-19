"""Xiangqi (Chinese Chess) constants, board geometry, FEN conversion, and legal-position rules."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

BOARD_ROWS = 10  # Row 0 = top (Black side), Row 9 = bottom (Red side)
BOARD_COLS = 9   # Col 0 = left, Col 8 = right

# Standard Xiangqi FEN piece codes (14 classes: 7 Red uppercase + 7 Black lowercase)
PIECE_CLASSES: List[str] = [
    "K", "A", "B", "R", "N", "C", "P",  # Red
    "k", "a", "b", "r", "n", "c", "p",  # Black
]

CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(PIECE_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: c for i, c in enumerate(PIECE_CLASSES)}

# Traditional Chinese characters printed on standard Cờ Tướng pieces
PIECE_CHARS: Dict[str, str] = {
    "K": "帥", "A": "仕", "B": "相", "R": "俥", "N": "傌", "C": "炮", "P": "兵",
    "k": "將", "a": "士", "b": "象", "r": "車", "n": "馬", "c": "砲", "p": "卒",
}

PIECE_NAMES_EN: Dict[str, str] = {
    "K": "Red General",  "A": "Red Advisor",  "B": "Red Elephant",
    "R": "Red Chariot",  "N": "Red Horse",    "C": "Red Cannon",  "P": "Red Soldier",
    "k": "Black General", "a": "Black Advisor", "b": "Black Elephant",
    "r": "Black Chariot", "n": "Black Horse",   "c": "Black Cannon", "p": "Black Soldier",
}

MAX_PIECE_COUNTS: Dict[str, int] = {
    "K": 1, "A": 2, "B": 2, "R": 2, "N": 2, "C": 2, "P": 5,
    "k": 1, "a": 2, "b": 2, "r": 2, "n": 2, "c": 2, "p": 5,
}

# Standard starting position FEN
INITIAL_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR"

# Legal intersection sets (assuming Black at rows 0..4, Red at rows 5..9)
BLACK_PALACE: Set[Tuple[int, int]] = {(r, c) for r in range(0, 3) for c in range(3, 6)}
RED_PALACE: Set[Tuple[int, int]] = {(r, c) for r in range(7, 10) for c in range(3, 6)}

BLACK_ADVISOR_SQS: Set[Tuple[int, int]] = {(0, 3), (0, 5), (1, 4), (2, 3), (2, 5)}
RED_ADVISOR_SQS: Set[Tuple[int, int]] = {(7, 3), (7, 5), (8, 4), (9, 3), (9, 5)}

BLACK_ELEPHANT_SQS: Set[Tuple[int, int]] = {(0, 2), (0, 6), (2, 0), (2, 4), (2, 8), (4, 2), (4, 6)}
RED_ELEPHANT_SQS: Set[Tuple[int, int]] = {(5, 2), (5, 6), (7, 0), (7, 4), (7, 8), (9, 2), (9, 6)}

BLACK_PAWN_SQS: Set[Tuple[int, int]] = (
    {(r, c) for r in (3, 4) for c in (0, 2, 4, 6, 8)}
    | {(r, c) for r in range(5, 10) for c in range(9)}
)
RED_PAWN_SQS: Set[Tuple[int, int]] = (
    {(r, c) for r in (5, 6) for c in (0, 2, 4, 6, 8)}
    | {(r, c) for r in range(0, 5) for c in range(9)}
)


def piece_color(code: str) -> str:
    """Return 'red' for uppercase piece codes and 'black' for lowercase."""
    return "red" if code.isupper() else "black"


def piece_folder_name(code: str) -> str:
    """Windows-safe (case-insensitive filesystem) directory name for a piece class, e.g. 'red_K' / 'black_k'."""
    return f"{piece_color(code)}_{code}"


def is_legal_position(code: str, row: int, col: int, strict_pawn: bool = True) -> bool:
    """Check whether placing `code` at `(row, col)` satisfies Xiangqi positional rules."""
    if not (0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS):
        return False
    pos = (row, col)
    if code == "k":
        return pos in BLACK_PALACE
    if code == "K":
        return pos in RED_PALACE
    if code == "a":
        return pos in BLACK_ADVISOR_SQS
    if code == "A":
        return pos in RED_ADVISOR_SQS
    if code == "b":
        return pos in BLACK_ELEPHANT_SQS
    if code == "B":
        return pos in RED_ELEPHANT_SQS
    if strict_pawn and code == "p":
        return pos in BLACK_PAWN_SQS
    if strict_pawn and code == "P":
        return pos in RED_PAWN_SQS
    return True


def empty_board() -> List[List[Optional[str]]]:
    """Create an empty 10x9 board matrix."""
    return [[None for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)]


def board_to_fen(board: Sequence[Sequence[Optional[str]]], side_to_move: str = "w") -> str:
    """Convert a 10x9 matrix of piece codes (or None) to a Xiangqi FEN string."""
    rows_str: List[str] = []
    for r in range(BOARD_ROWS):
        empty_run = 0
        parts: List[str] = []
        for c in range(BOARD_COLS):
            cell = board[r][c]
            if cell is None:
                empty_run += 1
            else:
                if empty_run > 0:
                    parts.append(str(empty_run))
                    empty_run = 0
                parts.append(cell)
        if empty_run > 0:
            parts.append(str(empty_run))
        rows_str.append("".join(parts))
    return f"{'/'.join(rows_str)} {side_to_move} - - 0 1"


def fen_to_board(fen: str) -> List[List[Optional[str]]]:
    """Parse a Xiangqi FEN string (placement part or full FEN) into a 10x9 matrix."""
    placement = fen.strip().split()[0]
    rows = placement.split("/")
    if len(rows) != BOARD_ROWS:
        raise ValueError(f"Expected {BOARD_ROWS} FEN rows, got {len(rows)}: {fen}")
    board = empty_board()
    for r, row_str in enumerate(rows):
        c = 0
        for ch in row_str:
            if ch.isdigit():
                c += int(ch)
            elif ch in CLASS_TO_IDX:
                if c >= BOARD_COLS:
                    raise ValueError(f"Row {r} overflows {BOARD_COLS} columns in FEN: {fen}")
                board[r][c] = ch
                c += 1
            else:
                raise ValueError(f"Unknown FEN character '{ch}' in: {fen}")
        if c != BOARD_COLS:
            raise ValueError(f"Row {r} has {c} columns (expected {BOARD_COLS}) in FEN: {fen}")
    return board


def count_pieces(board: Sequence[Sequence[Optional[str]]]) -> Dict[str, int]:
    """Count occurrences of each piece class present on the board."""
    counts: Counter[str] = Counter()
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            cell = board[r][c]
            if cell is not None:
                counts[cell] += 1
    return dict(counts)
