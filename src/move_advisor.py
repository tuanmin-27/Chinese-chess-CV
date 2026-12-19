"""Midgame Best-Move Advisor for Chinese Chess (Xiangqi).

Supports:
  1) External UCI Xiangqi engine (e.g., Pikafish / Fairy-Stockfish) when `--engine` or `engines/pikafish.exe` exists.
  2) Built-in pure-Python Xiangqi legal-move generator + Alpha-Beta Minimax search (zero extra downloads!).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .xiangqi_constants import (
    BOARD_COLS,
    BOARD_ROWS,
    PIECE_NAMES_EN,
    board_to_fen,
    piece_color,
)

# Classical Xiangqi material values (centipawns)
PIECE_VALUES = {
    "K": 10000, "k": 10000,
    "R": 900,   "r": 900,
    "C": 450,   "c": 450,
    "N": 400,   "n": 400,
    "B": 200,   "b": 200,
    "A": 200,   "a": 200,
    "P": 100,   "p": 100,
}

Move = Tuple[Tuple[int, int], Tuple[int, int]]


@dataclass
class MoveAdvice:
    """Recommended best move and position evaluation."""

    from_rc: Tuple[int, int]
    to_rc: Tuple[int, int]
    uci: str
    piece_code: str
    captured_code: Optional[str]
    score_cp: int          # positive = advantage for side_to_move
    engine_name: str

    def describe(self) -> str:
        name = PIECE_NAMES_EN.get(self.piece_code, self.piece_code)
        cap = f" capturing {PIECE_NAMES_EN[self.captured_code]}" if self.captured_code else ""
        return (
            f"{name} {self.from_rc} -> {self.to_rc} ({self.uci}){cap} "
            f"| eval={self.score_cp:+d} cp [{self.engine_name}]"
        )


def rc_to_uci(from_rc: Tuple[int, int], to_rc: Tuple[int, int]) -> str:
    """Convert internal (row, col) with row 0=top(9), row 9=bottom(0) to Xiangqi UCI (e.g. 'h2e2')."""
    r0, c0 = from_rc
    r1, c1 = to_rc
    return f"{chr(ord('a') + c0)}{9 - r0}{chr(ord('a') + c1)}{9 - r1}"


def uci_to_rc(uci: str) -> Move:
    """Convert Xiangqi UCI move string (e.g. 'h2e2') to ((r0, c0), (r1, c1))."""
    uci = uci.strip().lower()
    c0 = ord(uci[0]) - ord("a")
    r0 = 9 - int(uci[1])
    c1 = ord(uci[2]) - ord("a")
    r1 = 9 - int(uci[3])
    return (r0, c0), (r1, c1)


def _in_bounds(r: int, c: int) -> bool:
    return 0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS


def _in_palace(r: int, c: int, side: str) -> bool:
    return (7 <= r <= 9 if side == "red" else 0 <= r <= 2) and (3 <= c <= 5)


def _generals_facing(board: Sequence[Sequence[Optional[str]]]) -> bool:
    """Xiangqi 'Flying General' rule: two Generals cannot face each other on the same file with no piece between."""
    red_k = blk_k = None
    for r in range(BOARD_ROWS):
        for c in range(3, 6):
            cell = board[r][c]
            if cell == "K":
                red_k = (r, c)
            elif cell == "k":
                blk_k = (r, c)
    if red_k is None or blk_k is None or red_k[1] != blk_k[1]:
        return False
    col = red_k[1]
    for r in range(blk_k[0] + 1, red_k[0]):
        if board[r][col] is not None:
            return False
    return True


def generate_pseudo_legal_moves(board: Sequence[Sequence[Optional[str]]], side: str) -> List[Move]:
    """Generate all pseudo-legal Xiangqi moves for `side` ('red' or 'black')."""
    moves: List[Move] = []
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            p = board[r][c]
            if p is None or piece_color(p) != side:
                continue
            pl = p.lower()

            if pl == "k":
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if _in_palace(nr, nc, side):
                        t = board[nr][nc]
                        if t is None or piece_color(t) != side:
                            moves.append(((r, c), (nr, nc)))

            elif pl == "a":
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if _in_palace(nr, nc, side):
                        t = board[nr][nc]
                        if t is None or piece_color(t) != side:
                            moves.append(((r, c), (nr, nc)))

            elif pl == "b":
                for dr, dc in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
                    nr, nc = r + dr, c + dc
                    if not _in_bounds(nr, nc):
                        continue
                    # Elephant cannot cross the River
                    if (side == "red" and nr < 5) or (side == "black" and nr > 4):
                        continue
                    # Blocking elephant eye
                    if board[r + dr // 2][c + dc // 2] is not None:
                        continue
                    t = board[nr][nc]
                    if t is None or piece_color(t) != side:
                        moves.append(((r, c), (nr, nc)))

            elif pl == "n":
                for (lr, lc), (dr, dc) in (
                    ((-1, 0), (-2, -1)), ((-1, 0), (-2, 1)),
                    ((1, 0), (2, -1)),   ((1, 0), (2, 1)),
                    ((0, -1), (-1, -2)), ((0, -1), (1, -2)),
                    ((0, 1), (-1, 2)),   ((0, 1), (1, 2)),
                ):
                    if not _in_bounds(r + lr, c + lc) or board[r + lr][c + lc] is not None:
                        continue  # Hobbled horse leg
                    nr, nc = r + dr, c + dc
                    if _in_bounds(nr, nc):
                        t = board[nr][nc]
                        if t is None or piece_color(t) != side:
                            moves.append(((r, c), (nr, nc)))

            elif pl == "r":
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    while _in_bounds(nr, nc):
                        t = board[nr][nc]
                        if t is None:
                            moves.append(((r, c), (nr, nc)))
                        else:
                            if piece_color(t) != side:
                                moves.append(((r, c), (nr, nc)))
                            break
                        nr += dr
                        nc += dc

            elif pl == "c":
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    jumped = False
                    while _in_bounds(nr, nc):
                        t = board[nr][nc]
                        if not jumped:
                            if t is None:
                                moves.append(((r, c), (nr, nc)))
                            else:
                                jumped = True
                        else:
                            if t is not None:
                                if piece_color(t) != side:
                                    moves.append(((r, c), (nr, nc)))
                                break
                        nr += dr
                        nc += dc

            elif pl == "p":
                fwd = -1 if side == "red" else 1
                crossed = (r <= 4) if side == "red" else (r >= 5)
                dirs = [(fwd, 0)] + ([(0, -1), (0, 1)] if crossed else [])
                for dr, dc in dirs:
                    nr, nc = r + dr, c + dc
                    if _in_bounds(nr, nc):
                        t = board[nr][nc]
                        if t is None or piece_color(t) != side:
                            moves.append(((r, c), (nr, nc)))
    return moves


def _evaluate_board(board: Sequence[Sequence[Optional[str]]], side: str) -> int:
    """Fast static evaluation (material + central/crossed-river bonuses) from `side`'s perspective."""
    score = 0
    for r in range(BOARD_ROWS):
        for c in range(BOARD_COLS):
            p = board[r][c]
            if p is None:
                continue
            val = PIECE_VALUES[p]
            # Reward crossed-river soldiers and central cannons/horses
            pl = p.lower()
            p_side = piece_color(p)
            if pl == "p":
                crossed = (r <= 4) if p_side == "red" else (r >= 5)
                if crossed:
                    val += 80 + (15 if 2 <= c <= 6 else 0)
            elif pl in ("c", "n") and 2 <= c <= 6:
                val += 20
            elif pl == "r" and 1 <= c <= 7:
                val += 15

            score += val if p_side == side else -val
    return score


def _negamax(
    board: List[List[Optional[str]]],
    depth: int,
    alpha: int,
    beta: int,
    side: str,
) -> Tuple[int, Optional[Move]]:
    if depth == 0:
        return _evaluate_board(board, side), None

    moves = generate_pseudo_legal_moves(board, side)
    if not moves:
        return -9999, None

    # Move ordering: search high-value captures first for strong alpha-beta pruning
    moves.sort(key=lambda m: PIECE_VALUES.get(board[m[1][0]][m[1][1]] or "", 0), reverse=True)
    opp = "black" if side == "red" else "red"

    best_score = -100000
    best_move: Optional[Move] = None

    for (r0, c0), (r1, c1) in moves:
        moving = board[r0][c0]
        captured = board[r1][c1]
        board[r1][c1] = moving
        board[r0][c0] = None

        if _generals_facing(board):
            board[r0][c0] = moving
            board[r1][c1] = captured
            continue

        if captured is not None and captured.lower() == "k":
            score = 9500 + depth
        else:
            score, _ = _negamax(board, depth - 1, -beta, -alpha, opp)
            score = -score

        board[r0][c0] = moving
        board[r1][c1] = captured

        if score > best_score:
            best_score = score
            best_move = ((r0, c0), (r1, c1))
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break

    return best_score, best_move


def _suggest_via_uci(
    board: Sequence[Sequence[Optional[str]]],
    side: str,
    engine_path: Path,
    movetime_ms: int = 800,
) -> Optional[MoveAdvice]:
    """Query an external UCI Xiangqi engine (e.g., Pikafish / Fairy-Stockfish)."""
    side_char = "w" if side == "red" else "b"
    fen = board_to_fen(board, side_to_move=side_char)
    cmd = f"uci\nisready\nposition fen {fen}\ngo movetime {movetime_ms}\nquit\n"
    try:
        proc = subprocess.run(
            [str(engine_path)],
            input=cmd,
            text=True,
            capture_output=True,
            timeout=max(5.0, movetime_ms / 1000.0 + 4.0),
        )
    except Exception:
        return None

    best_uci = None
    score_cp = 0
    for line in proc.stdout.splitlines():
        parts = line.split()
        if "score" in parts and "cp" in parts:
            try:
                score_cp = int(parts[parts.index("cp") + 1])
            except (ValueError, IndexError):
                pass
        if parts and parts[0] == "bestmove" and len(parts) >= 2 and parts[1] != "(none)":
            best_uci = parts[1]

    if not best_uci:
        return None
    (r0, c0), (r1, c1) = uci_to_rc(best_uci)
    return MoveAdvice(
        from_rc=(r0, c0),
        to_rc=(r1, c1),
        uci=best_uci,
        piece_code=board[r0][c0] or "?",
        captured_code=board[r1][c1],
        score_cp=score_cp,
        engine_name=engine_path.stem,
    )


def suggest_best_move(
    board: Sequence[Sequence[Optional[str]]],
    side: str = "red",
    depth: int = 3,
    engine_path: Optional[Path] = None,
    movetime_ms: int = 800,
) -> Optional[MoveAdvice]:
    """Suggest the best next move for `side` ('red' or 'black') using Pikafish UCI or built-in Alpha-Beta."""
    side = side.lower()
    if side not in ("red", "black"):
        raise ValueError("side must be 'red' or 'black'")

    # Auto-discover Pikafish if present in engines/
    if engine_path is None:
        default_engine = Path(__file__).resolve().parents[1] / "engines" / "pikafish.exe"
        if default_engine.exists():
            engine_path = default_engine

    if engine_path is not None and engine_path.exists():
        advice = _suggest_via_uci(board, side, engine_path, movetime_ms=movetime_ms)
        if advice is not None:
            return advice

    work = [list(row) for row in board]
    score, move = _negamax(work, depth=depth, alpha=-100000, beta=100000, side=side)
    if move is None:
        return None
    (r0, c0), (r1, c1) = move
    return MoveAdvice(
        from_rc=(r0, c0),
        to_rc=(r1, c1),
        uci=rc_to_uci((r0, c0), (r1, c1)),
        piece_code=board[r0][c0] or "?",
        captured_code=board[r1][c1],
        score_cp=score,
        engine_name=f"Built-in AlphaBeta(d={depth})",
    )
