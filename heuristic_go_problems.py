from typing import Optional, Any, Union
import numpy as np
from go_search_problem import GoState, HeuristicGoProblem
BLACK = 0
WHITE = 1

import torch
from torch import nn

class GoProblemSimpleHeuristic(HeuristicGoProblem):
    def __init__(self, size: int = 5, state=None, player_to_move: int = 0):
        super().__init__(size=size, state=state, player_to_move=player_to_move)

    def heuristic(self, state, player_index):
        """
        Very simple heuristic that just compares the number of pieces for each player
        
        Having more pieces than the opponent means that some were captured, capturing is generally good.
        Returns value from BLACK's perspective: positive = good for BLACK, negative = good for WHITE.
        """
        black_stones = len(state.get_pieces_coordinates(BLACK))
        white_stones = len(state.get_pieces_coordinates(WHITE))

        return black_stones - white_stones

    def __str__(self) -> str:
        return "Simple Heuristic"


def get_features(game_state: GoState):
    """
    Map a game state to a list of features.

    Some useful functions from game_state include:
        game_state.size: size of the board
        get_pieces_coordinates(player_index): get coordinates of all pieces of a player (0 or 1)
        get_pieces_array(player_index): get a 2D array of pieces of a player (0 or 1)
        
        get_board(): get a 2D array of the board with 4 channels (player 0, player 1, empty, and player to move). 4 channels means the array will be of size 4 x n x n
    
        Descriptions of these methods can be found in the GoState

    Input:
        game_state: GoState to encode into a fixed size list of features
    Output:
        features: list of features
    """
    if type(game_state)==GoState:
        board_size = game_state.size
    else: board_size = game_state["size"]
    
    # TODO: Encode game_state into a list of features
    features = [0 for _ in range(2*(board_size**2) + 3)] #length = 2*(board_size**2) + 1 for player to move + 1 for pieces of player 0 + 1 for pieces of player 1

    if type(game_state)==GoState:
        curr_player = game_state.player_to_move()
    else: curr_player = game_state["player_to_move"]

    player_pieces = [0,0]

    for player in [0,1]:
        # coords = []
        if type(game_state)==GoState:
            coords = game_state.get_pieces_coordinates(player)
        else:
            if player==0:
                coords = game_state["black_pieces"]
            else:
                coords = game_state["white_pieces"]
        for coord in coords:
            index = coord[0]*board_size + coord[1] #index from 0 to board_size, not accounting for player number
            features[(player)*board_size + index] = 1 #marking the player as having a piece
            other_player = -(player-1)
            features[(other_player)*board_size + index] = 0 #marking the OTHER player as not having a piece
            player_pieces[player] +=1 #increment number of pieces of the player

    features[2*(board_size**2)] = curr_player
    features[2*(board_size**2)+1] = player_pieces[0]
    features[2*(board_size**2)+2] = player_pieces[1]

    return features

class GoProblemLearnedHeuristic(HeuristicGoProblem):
    def __init__(self, model=None, state=None):
        super().__init__(state=state)
        self.model = model

    def encoding(self, state):
        """
        Get encoding of state (convert state to features)
        Note, this may call get_features() from Task 1. 

        Input:
            state: GoState to encode into a fixed size list of features
        Output:
            features: list of features
        """
        # TODO: get encoding of state (convert state to features)
        features = get_features(state)

        return features

    def heuristic(self, state, player_index):
        """
        Return heuristic (value) of current state

        Input:
            state: GoState to encode into a fixed size list of features
            player_index: index of player to evaluate heuristic for
        Output:
            value: heuristic (value) of current state
        """
        # TODO: Compute heuristic (value) of current state
        features = self.encoding(state)
        features_tensor = torch.tensor(features, dtype=torch.float32)
        value = self.model.forward(features_tensor)


        # Note, your agent may perform better if you force it not to pass
        # (i.e., don't select action #25 on a 5x5 board unless necessary)
        return value

    def __str__(self) -> str:
        return "Learned Heuristic"

class GoProblemSkibletHeuristic(HeuristicGoProblem):
    def __init__(self, model=None, size: int = 5, state=None, player_to_move: int = 0):
        super().__init__(size=size, state=state, player_to_move=player_to_move)
        # for the learned heuristic
        self.model = model
        self.learnedHeuristic = GoProblemLearnedHeuristic(model)
    
    def heuristic(self, state, player_index):
        """
        Combines four different heuristics with different weights into one value
        """
        capture_heuristic = self.captureHeuristic(state, player_index)
        proximity_heuristic = self.proximityHeuristic(state, player_index)
        territory_heuristic = self.territoryHeuristic(state, player_index)
        learned_heuristic = self.learnedHeuristic.heuristic(state, player_index).item()
        border_heuristic = self.borderHeuristic(state, player_index)
        
        weighted_combo = 2*(0.1*capture_heuristic + 0.1*proximity_heuristic + 0.1*border_heuristic
                            + 0.3*territory_heuristic + 0.4*learned_heuristic)
        # print('combo value', weighted_combo)
        return weighted_combo

    def captureHeuristic(self, state, player_index):
        """
        Rewards a state based on how many opponent's stones the current player has captured,
        which is represented as the player's number of stones minus their opponent's number.
        """
        black_stones = len(state.get_pieces_coordinates(0))
        white_stones = len(state.get_pieces_coordinates(1))

        if player_index==0: #black player
            return black_stones - white_stones
        return white_stones - black_stones #white player

    def proximityHeuristic(self, state, player_index):
        """
        Rewards a state based on how adjacent the pieces of the current player are, which is 
        represented as the number of adjacent pieces of the same color.
        """
        nd_coords = state.get_pieces_coordinates(player_index) #all stones of the player
        coords = [tuple(coord) for coord in nd_coords]
        if len(coords) <= 1:
            return 0.0
        adjacencies = 0
        
        for coord in coords:
            row = coord[0]
            col = coord[1]
            #check 4-connected neighbors
            for r, c in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                neighbor = (row + r, col + c)
                if neighbor in coords: #if there is an adjacent piece, add to score
                    adjacencies += 1
        
        #account for overcounting
        return adjacencies / 2.0

    def territoryHeuristic(self, state, player_index):
        """
        Rewards states based on their amount of territory for the player to move. Uses 
        the get_scores() method in the Game class on the input state.
        """
        game = state.internal_state.game #type = Game
        scores = game.get_scores() #dictionary of scores based on territory
        return scores[player_index+1] #get_scores uses black=1, white=2
    
    def borderHeuristic(self, state, player_index):
        """
        Rewards states based on their distance from the border (calculated as the minimum distance
        from the border)
        """
        player_coords = state.get_pieces_coordinates(player_index)
    
        if len(player_coords) == 0:
            return 0.0
        
        board_size = state.size
        score = 0.0
        
        for coord in player_coords:
            row, col = coord[0], coord[1]
            # minimum distance to any border
            border_distance = min(row, col, board_size - 1 - row, board_size - 1 - col)
            score += border_distance*2 #scaled up
        
        return score