"""
TASK 2: TIC-TAC-TOE AI (MINIMAX WITH ALPHA-BETA PRUNING)
CodSoft AI Internship Project
Author: Akshay Raj
"""

import math
import os


# ─────────────────────────────────────────────
#  Board Utilities
# ─────────────────────────────────────────────

def create_board():
    return [' '] * 9


def print_board(board):
    os.system('cls' if os.name == 'nt' else 'clear')
    print("\n  Tic-Tac-Toe  |  AI vs Human")
    print(" ─────────────────────────── ")
    for row in range(3):
        cells = board[row * 3: row * 3 + 3]
        display = []
        for i, cell in enumerate(cells):
            pos = row * 3 + i + 1
            if cell == ' ':
                display.append(f'\033[90m{pos}\033[0m')   # grey hint
            elif cell == 'X':
                display.append(f'\033[94mX\033[0m')        # blue X
            else:
                display.append(f'\033[91mO\033[0m')        # red O
        print(f"  {display[0]} | {display[1]} | {display[2]}")
        if row < 2:
            print(" ───┼───┼───")
    print()


def get_available_moves(board):
    return [i for i, cell in enumerate(board) if cell == ' ']


def is_winner(board, player):
    wins = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],  # rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],  # cols
        [0, 4, 8], [2, 4, 6]               # diagonals
    ]
    return any(board[a] == board[b] == board[c] == player for a, b, c in wins)


def is_draw(board):
    return ' ' not in board


def game_over(board):
    return is_winner(board, 'X') or is_winner(board, 'O') or is_draw(board)


# ─────────────────────────────────────────────
#  Minimax with Alpha-Beta Pruning
# ─────────────────────────────────────────────

def minimax(board, depth, is_maximizing, alpha, beta):
    if is_winner(board, 'O'):   # AI wins
        return 10 - depth
    if is_winner(board, 'X'):   # Human wins
        return depth - 10
    if is_draw(board):
        return 0

    if is_maximizing:
        best = -math.inf
        for move in get_available_moves(board):
            board[move] = 'O'
            score = minimax(board, depth + 1, False, alpha, beta)
            board[move] = ' '
            best = max(best, score)
            alpha = max(alpha, best)
            if beta <= alpha:
                break   # β cut-off
        return best
    else:
        best = math.inf
        for move in get_available_moves(board):
            board[move] = 'X'
            score = minimax(board, depth + 1, True, alpha, beta)
            board[move] = ' '
            best = min(best, score)
            beta = min(beta, best)
            if beta <= alpha:
                break   # α cut-off
        return best


def best_move(board):
    best_score = -math.inf
    move = None
    for m in get_available_moves(board):
        board[m] = 'O'
        score = minimax(board, 0, False, -math.inf, math.inf)
        board[m] = ' '
        if score > best_score:
            best_score = score
            move = m
    return move


# ─────────────────────────────────────────────
#  Human Input
# ─────────────────────────────────────────────

def human_move(board):
    while True:
        try:
            pos = int(input("  Your move (1-9): ")) - 1
            if pos in get_available_moves(board):
                return pos
            print("  ⚠️  Cell taken or invalid. Try again.")
        except ValueError:
            print("  ⚠️  Enter a number between 1 and 9.")


# ─────────────────────────────────────────────
#  Main Game Loop
# ─────────────────────────────────────────────

def play_game():
    print("\n  🎮  Welcome to Tic-Tac-Toe!")
    print("  You are \033[94mX\033[0m  |  AI is \033[91mO\033[0m")

    choice = input("\n  Do you want to go first? (y/n): ").strip().lower()
    human_first = choice == 'y'

    board = create_board()

    # Alternate turns based on who goes first
    turn = 'X' if human_first else 'O'

    while not game_over(board):
        print_board(board)

        if turn == 'X':
            print("  \033[94m[YOUR TURN]\033[0m")
            move = human_move(board)
            board[move] = 'X'
            turn = 'O'
        else:
            print("  \033[91m[AI THINKING...]\033[0m")
            move = best_move(board)
            board[move] = 'O'
            print(f"  AI chose position {move + 1}")
            input("  Press Enter to continue...")
            turn = 'X'

    print_board(board)

    if is_winner(board, 'X'):
        print("  🎉  Congratulations! You WIN!\n")
    elif is_winner(board, 'O'):
        print("  🤖  AI WINS! Better luck next time.\n")
    else:
        print("  🤝  It's a DRAW! Well played!\n")


def main():
    while True:
        play_game()
        again = input("  Play again? (y/n): ").strip().lower()
        if again != 'y':
            print("\n  Thanks for playing! 👋\n")
            break


if __name__ == "__main__":
    main()
