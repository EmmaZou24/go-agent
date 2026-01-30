import matplotlib.pyplot as plt
import numpy as np
import random

from agents import MCTSNode, MCTSAgent
from go_search_problem import GoProblem, GoState, Action, HeuristicGoProblem

print("MCTS Performance Graphic")

game = GoProblem(size=5)
state = game.start_state

#get a later state
for _ in range(10):
    if state.is_terminal():
        break
    actions = state.legal_actions()
    random.shuffle(actions)
    rand_act = actions[0]
    state.apply_action(rand_act)


#run MCTS
agent = MCTSAgent()
act = agent.get_move(state, 15, True)

#plot the state itself
state_matrix = np.zeros((state.size, state.size))
white_coords = state.get_pieces_coordinates(1)
black_coords = state.get_pieces_coordinates(0)
for wc in white_coords:
    state_matrix[wc[0], wc[1]] = -1
for bc in black_coords:
    state_matrix[bc[0], bc[1]] = 1

plt.imshow(state_matrix, cmap='RdGy_r')
player = 'white' if state.player_to_move()==1 else 'black'
plt.title(f'State (current player = {player})')

#cell values
# for i in range(state_matrix.shape[0]):
#     for j in range(state_matrix.shape[1]):
#         plt.text(j, i, "black" if state_matrix[i,j]==0 else "white", ha="center", va="center", color="white", fontsize=10)

plt.savefig("state_figure.png")