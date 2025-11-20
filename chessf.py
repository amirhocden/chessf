import pygame
import chess
import chess.pgn
import sys
import math
import time
import datetime
import io
import os

# ---------------- Improved Engine Code ----------------

# Piece values (centipawns)
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

# Piece-square tables (white perspective)
PST_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0
]

PST_KNIGHT = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50
]

PST_BISHOP = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -20,-10,-10,-10,-10,-10,-10,-20
]

PST_ROOK = [
     0,  0,  5, 10, 10,  5,  0,  0,
     0,  0,  5, 10, 10,  5,  0,  0,
     0,  0,  5, 10, 10,  5,  0,  0,
     0,  0,  5, 10, 10,  5,  0,  0,
     0,  0,  5, 10, 10,  5,  0,  0,
     0,  0,  5, 10, 10,  5,  0,  0,
    25, 25, 25, 25, 25, 25, 25, 25,
     0,  0,  5, 10, 10,  5,  0,  0
]

PST_QUEEN = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20
]

PST_KING = [
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20
]

PST = {
    chess.PAWN: PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK: PST_ROOK,
    chess.QUEEN: PST_QUEEN,
    chess.KING: PST_KING
}

# Evaluate board from White perspective (positive => White better)
def evaluate_board(board):
    if board.is_checkmate():
        return -999999 if board.turn == chess.WHITE else 999999
    if board.is_stalemate() or board.is_insufficient_material() or board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return 0

    material = 0
    pst_score = 0

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            val = PIECE_VALUES[piece.piece_type]
            if piece.color == chess.WHITE:
                material += val
                pst_score += PST[piece.piece_type][square]
            else:
                material -= val
                pst_score -= PST[piece.piece_type][chess.square_mirror(square)]

    # mobility bonus
    mobility_white = 0
    mobility_black = 0
    if board.turn == chess.WHITE:
        mobility_white = len(list(board.legal_moves))
        board.push(chess.Move.null())
        mobility_black = len(list(board.legal_moves))
        board.pop()
    else:
        mobility_black = len(list(board.legal_moves))
        board.push(chess.Move.null())
        mobility_white = len(list(board.legal_moves))
        board.pop()

    mobility = (mobility_white - mobility_black) * 10

    eval_score = material + pst_score + mobility
    return eval_score / 100.0

# Negamax with alpha-beta and simple move ordering
nodes_searched = 0
def negamax(board, depth, alpha, beta):
    global nodes_searched
    nodes_searched += 1

    if depth == 0 or board.is_game_over():
        return evaluate_board(board)

    max_eval = -math.inf
    moves = list(board.legal_moves)

    def move_order_key(m):
        score = 0
        if board.is_capture(m):
            victim = board.piece_at(m.to_square)
            attacker = board.piece_at(m.from_square)
            if victim:
                score += PIECE_VALUES[victim.piece_type]
            if attacker:
                score -= PIECE_VALUES[attacker.piece_type]
        if m.promotion:
            score += 900
        return -score

    moves.sort(key=move_order_key)

    for move in moves:
        board.push(move)
        val = -negamax(board, depth-1, -beta, -alpha)
        board.pop()

        if val > max_eval:
            max_eval = val
        alpha = max(alpha, val)
        if alpha >= beta:
            break
    return max_eval

def best_move(board, depth=3):
    global nodes_searched
    nodes_searched = 0
    best_val = -math.inf
    best_mv = None
    alpha = -math.inf
    beta = math.inf

    moves = list(board.legal_moves)
    moves.sort(key=lambda m: (not board.is_capture(m), 0 if m.promotion else 1))

    for mv in moves:
        board.push(mv)
        val = -negamax(board, depth-1, -beta, -alpha)
        board.pop()
        if val > best_val:
            best_val = val
            best_mv = mv
        alpha = max(alpha, val)
    return best_mv

# ---------------- Pygame GUI ----------------
pygame.init()
# Make the window the same size as the board so no extra background shows
BOARD_SIZE = 480
WIDTH, HEIGHT = BOARD_SIZE, BOARD_SIZE
ROWS, COLS = 8, 8
SQUARE_SIZE = BOARD_SIZE // COLS
MARGIN_TOP = 0
MARGIN_LEFT = 0

# Colors
LIGHT_GREEN = (240, 240, 200)
DARK_GREEN = (118, 150, 86)
HIGHLIGHT = (186, 202, 68)
LAST_MOVE_HIGHLIGHT = (246, 246, 105)
LEGAL_MOVE_HIGHLIGHT = (100, 200, 255, 140)

# Emoji pieces
EMOJIS = {
    "P": "♙", "R": "♖", "N": "♘", "B": "♗", "Q": "♕", "K": "♔",
    "p": "♟", "r": "♜", "n": "♞", "b": "♝", "q": "♛", "k": "♚"
}

# --- PGN tracking helpers ---
def make_pgn_game():
    game = chess.pgn.Game()
    # header defaults — you can change these later
    game.headers["Event"] = "LocalEngineGame"
    game.headers["White"] = "Human"
    game.headers["Black"] = "Engine"
    game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
    return game

def pgn_add_move(game_node, move):
    """Add a move (chess.Move) to the PGN Game node and return the new node."""
    return game_node.add_variation(move)

def save_pgn_to_file(game, filename="last_game.pgn"):
    exporter = chess.pgn.FileExporter(open(filename, "w", encoding="utf-8"))
    game.accept(exporter)
    return os.path.abspath(filename)

def pgn_to_string(game):
    sio = io.StringIO()
    chess.pgn.write_game(sio, game)
    return sio.getvalue()

# Draw board (no background outside board)
def draw_board(win, board, selected_square=None, last_move=None):
    # Fill exactly with light square color so nothing else shows
    win.fill(LIGHT_GREEN)
    font = pygame.font.SysFont("Segoe UI Symbol", SQUARE_SIZE - 10)
    legal_moves_squares = []

    if selected_square:
        start_square = chess.square(selected_square[1], 7-selected_square[0])
        legal_moves_squares = [move.to_square for move in board.legal_moves if move.from_square == start_square]

    for r in range(ROWS):
        for c in range(COLS):
            rect = pygame.Rect(MARGIN_LEFT + c*SQUARE_SIZE, MARGIN_TOP + r*SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE)
            color = LIGHT_GREEN if (r+c)%2==0 else DARK_GREEN
            pygame.draw.rect(win, color, rect)

            if last_move:
                start_square_l, end_square_l = last_move
                start_row, start_col = 7 - chess.square_rank(start_square_l), chess.square_file(start_square_l)
                end_row, end_col = 7 - chess.square_rank(end_square_l), chess.square_file(end_square_l)
                if (r,c) in [(start_row,start_col),(end_row,end_col)]:
                    pygame.draw.rect(win, LAST_MOVE_HIGHLIGHT, rect)

            if selected_square == (r,c):
                pygame.draw.rect(win, HIGHLIGHT, rect)

            if chess.square(c, 7-r) in legal_moves_squares:
                s = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
                s.fill(LEGAL_MOVE_HIGHLIGHT)
                win.blit(s, rect.topleft)

            square = chess.square(c, 7-r)
            piece = board.piece_at(square)
            if piece:
                piece_text = EMOJIS[piece.symbol()]
                text_surface = font.render(piece_text, True, (0,0,0))
                text_rect = text_surface.get_rect(center=rect.center)
                win.blit(text_surface, text_rect)

def mouse_to_square(pos):
    x, y = pos
    col = (x - MARGIN_LEFT) // SQUARE_SIZE
    row = (y - MARGIN_TOP) // SQUARE_SIZE
    return (row, col)

# ---------------- Main (with PGN logging) ----------------
def main():
    win = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Emoji Chess Engine (PGN Logging)")
    board = chess.Board()
    clock = pygame.time.Clock()
    selected = None
    player_color = chess.WHITE
    last_move = None
    engine_depth = 3

    # Prepare PGN Game and node
    pgn_game = make_pgn_game()
    pgn_node = pgn_game  # start node; add variations to this

    running = True
    while running:
        draw_board(win, board, selected, last_move)
        pygame.display.flip()
        clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                pygame.quit()
                sys.exit()

            # PLAYER MOVE (click-to-click)
            if board.turn == player_color and not board.is_game_over():
                if event.type == pygame.MOUSEBUTTONDOWN:
                    row, col = mouse_to_square(event.pos)
                    if 0 <= row < 8 and 0 <= col < 8:
                        square = chess.square(col, 7-row)
                        if selected is None:
                            piece = board.piece_at(square)
                            if piece and piece.color == player_color:
                                selected = (row, col)
                        else:
                            start_square = chess.square(selected[1], 7-selected[0])
                            mv = chess.Move(start_square, square)
                            # handle pawn promotion automatically to queen if omitted
                            if mv not in board.legal_moves:
                                if board.piece_at(start_square) and board.piece_at(start_square).piece_type == chess.PAWN:
                                    if chess.square_rank(square) in (0,7):
                                        mv = chess.Move(start_square, square, promotion=chess.QUEEN)
                            if mv in board.legal_moves:
                                # Print SAN and push
                                try:
                                    san = board.san(mv)
                                except Exception:
                                    san = mv.uci()
                                print(f"Player move: {san}", flush=True)

                                # Add to PGN BEFORE pushing (PGN node expects the move as played)
                                pgn_node = pgn_add_move(pgn_node, mv)

                                board.push(mv)
                                last_move = (start_square, square)
                                selected = None

                                # Immediate render before engine thinks
                                draw_board(win, board, None, last_move)
                                pygame.display.flip()
                                pygame.event.pump()
                            else:
                                selected = None

        # ENGINE MOVE (after player's move has been drawn)
        if board.turn != player_color and not board.is_game_over():
            print("[engine] thinking...", flush=True)
            start_time = time.time()
            mv = best_move(board, depth=engine_depth)
            elapsed = time.time() - start_time
            if mv:
                try:
                    san = board.san(mv)
                except Exception:
                    san = mv.uci()
                print(f"Engine move: {san}  (depth={engine_depth}, time={elapsed:.2f}s)", flush=True)

                # Add engine move to PGN before pushing
                pgn_node = pgn_add_move(pgn_node, mv)

                board.push(mv)
                last_move = (mv.from_square, mv.to_square)

                # render engine move immediately
                draw_board(win, board, None, last_move)
                pygame.display.flip()
                pygame.event.pump()

        if board.is_game_over():
            result = board.result()  # "1-0", "0-1", or "1/2-1/2"
            print("Game over! Result:", result, flush=True)
            break

            # finish PGN: set result and optional headers
            # pgn_game.headers["Result"] = result
            # pgn_game.headers["White"] = "Human"
            # pgn_game.headers["Black"] = "Engine"
            # pgn_game.headers["Event"] = "LocalEngineGame"
            # pgn_game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")

            # # Save PGN to file
            # saved_path = save_pgn_to_file(pgn_game, "last_game.pgn")
            # print("Saved PGN to:", saved_path, flush=True)

            # # Print PGN string to terminal so you can copy/paste into websites
            # pgn_text = pgn_to_string(pgn_game)
            # print("\n--- PGN ---\n")
            # print(pgn_text)
            # print("\n--- End PGN ---\n")
            # running = False

    # # Optionally return the PGN string for further automation
    # return pgn_text

if __name__ == "__main__":
    main()
