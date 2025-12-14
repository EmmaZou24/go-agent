import random
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Any, List

import numpy as np
import torch
from torch import nn

from go_search_problem import GoProblem, GoState, Action, HeuristicGoProblem
from heuristic_go_problems import GoProblemSimpleHeuristic, GoProblemSkibletHeuristic
from models import ValueNetwork, load_model

import matplotlib.pyplot as plt

MAXIMIZER = 0
MIMIZER = 1

class GameAgent(ABC):
    """Abstract base class for all Go game agents."""
    
    @abstractmethod
    def get_move(self, state: GoState, time_limit: float) -> Action:
        """Get the best move for the given state within the time limit.
        
        Args:
            state: Current game state
            time_limit: Maximum time in seconds to spend on this move
            
        Returns:
            Action index representing the chosen move
        """
        pass

    def reset(self):
        """Reset any internal state of the agent if necessary.
            Called after a new game is started.
        """
        pass


class RandomAgent(GameAgent):
    # An Agent that makes random moves

    def __init__(self):
        self.search_problem = GoProblem()

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        get random move for a given state
        """
        actions = self.search_problem.get_available_actions(game_state)
        return random.choice(actions)

    def __str__(self):
        return "RandomAgent"


class GreedyAgent(GameAgent):
    def __init__(self, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        get move of agent for given game state.
        Greedy agent looks one step ahead with the provided heuristic and chooses the best available action
        (Greedy agent does not consider remaining time)

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        """
        # Create new GoSearchProblem with provided heuristic
        search_problem = self.search_problem

        # Player 0 is maximizing
        if game_state.player_to_move() == MAXIMIZER:
            best_value = -float('inf')
        else:
            best_value = float('inf')
        best_action = None

        # Get Available actions
        actions = search_problem.get_available_actions(game_state)

        # Compare heuristic of every reachable next state
        for action in actions:
            new_state = search_problem.transition(game_state, action)
            value = search_problem.heuristic(new_state, new_state.player_to_move())
            if game_state.player_to_move() == MAXIMIZER:
                if value > best_value:
                    best_value = value
                    best_action = action
            else:
                if value < best_value:
                    best_value = value
                    best_action = action

        # Return best available action
        return best_action

    def __str__(self):
        """
        Description of agent (Greedy + heuristic/search problem used)
        """
        return "GreedyAgent + " + str(self.search_problem)

#############################################
# 
#
# Part 1: Basic Adversarial Search Algorithms
#
#
#############################################

class MinimaxAgent(GameAgent):
    def __init__(self, depth_cutoff=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.depth = depth_cutoff
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using minimax algorithm

        MinimaxAgents should not consider time limit, they simply search to their specified depth_cutoff
        If your agent is running out of time, you should use a shorter cutoff depth
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 1: implement get_move method of MinimaxAgent

        ## MAX VALUE HELPER METHOD
        def max_value(state: GoState, curr_depth: int) -> Tuple[float, int, Action]:
            """
            Returns the maximum of the minimum values of neighboring states, given a state.
            Args:
                asp: A HeuristicAdversarialSearchProblem representing the game.
                state: A GameState representing the current state.
                curr_depth: An int representing the current depth (counting backward from the initial
                cutoff) that the algorithm is at
            Returns:
                Tuple containing:
                    - Maximized minimum value of the current state
                    - Number of states expanded during the call (including from any functions called within)
                    - Action representing the best action corresponding to the maximized minimum value
            """
            state_count = 0
            
            if self.search_problem.is_terminal_state(state):
                return (10000*self.search_problem.get_result(state), state_count, None)
            if curr_depth <= 0: #when depth limit is reached
                return (self.search_problem.heuristic(state,0), state_count, None)
            # curr_depth -= 1 #one more depth

            maxi = float('-inf')
            best_action = None
            neighbor_actions = self.search_problem.get_available_actions(state)
            state_count += 1
            for neighbor_act in neighbor_actions:
                neighbor = self.search_problem.transition(state, neighbor_act)
                # val, states, action = minimax_value(asp, neighbor, curr_depth)
                val, states, action = min_value(neighbor, curr_depth-1)
                if val>maxi:
                    maxi = val
                    best_action = neighbor_act
                # print(maxi)
                state_count += states
            return (maxi, state_count, best_action)
        
        ## MIN VALUE HELPER
        def min_value(state: GoState, curr_depth: int) -> Tuple[float, int, Action]:
            state_count = 0
            if self.search_problem.is_terminal_state(state):
                return (10000*self.search_problem.get_result(state), state_count, None)
            if curr_depth <= 0: #when depth limit is reached
                return (self.search_problem.heuristic(state,0), state_count, None)
            # curr_depth -= 1 #one more depth

            
            mini = float('inf')
            best_action = None
            neighbor_actions = self.search_problem.get_available_actions(state)
            state_count += 1
            for neighbor_act in neighbor_actions:
                neighbor = self.search_problem.transition(state, neighbor_act)
                # val, states, action = minimax_value(asp, neighbor, curr_depth)
                val, states, action = max_value(neighbor, curr_depth-1)
                if val<mini:
                    mini = val
                    best_action = neighbor_act
                # print(mini)
                state_count += states
            return (mini, state_count, best_action)

        start = game_state

        if self.search_problem.is_terminal_state(start):
            return None
        
        if self.depth <= 0:
            return None

        player = start.player_to_move()

        # player turn
        if player==0:
            val, states, action = max_value(start, self.depth)
            return action
        else:
            val, states, action = min_value(start, self.depth)
            return action
        # pass

    def __str__(self):
        return f"MinimaxAgent w/ depth {self.depth} + " + str(self.search_problem)


class AlphaBetaAgent(GameAgent):
    def __init__(self, depth_cutoff=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.depth = depth_cutoff
        self.search_problem = search_problem

    def get_move(self, game_state: GoState, time_limit: float) -> Action:
        """
        Get move of agent for given game state using alpha-beta algorithm

        AlphaBetaAgents should not consider time limit, they simply search to their specified depth_cutoff
        If your agent is running out of time, you should use a shorter cutoff depth

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 1: implement get_move algorithm of AlphaBeta Agent
        ## MAXVALUE HELPER
        def ab_max_value(state: GoState, curr_depth: int, alpha: float, beta: float) -> Tuple[float, int, Action]:
            state_count = 0
            if self.search_problem.is_terminal_state(state):
                return (self.search_problem.get_result(state), 0, None)
            if curr_depth <= 0: #when depth limit is reached
                return (self.search_problem.heuristic(state,0), state_count, None)
            # curr_depth -= 1 #one more depth

            maxi = float('-inf')
            best_action = None
            neighbor_actions = self.search_problem.get_available_actions(state)
            state_count += 1
            for neighbor_act in neighbor_actions:
                neighbor = self.search_problem.transition(state, neighbor_act)
                # val, states, action = alpha_beta_help(asp, neighbor, alpha, beta, curr_depth)
                val, states, action = ab_min_value(neighbor, curr_depth-1, alpha, beta)
                if val>maxi:
                    maxi = val
                    best_action = neighbor_act
                state_count += states
                #pruning
                if maxi>=beta:
                    return (maxi, state_count, best_action)
                alpha = max(alpha, maxi)
            return (maxi, state_count, best_action)
        
        ## MINVALUE HELPER

        def ab_min_value(state: GoState, curr_depth: int, alpha: float, beta: float) -> Tuple[float, int, Action]:
            state_count = 0
            if self.search_problem.is_terminal_state(state):
                return (self.search_problem.get_result(state), 0, None)
            if curr_depth <= 0: #when depth limit is reached
                return (self.search_problem.heuristic(state,0), state_count, None)
            # curr_depth -= 1 #one more depth

            mini = float('inf')
            best_action = None
            neighbor_actions = self.search_problem.get_available_actions(state)
            state_count += 1
            for neighbor_act in neighbor_actions:
                neighbor = self.search_problem.transition(state, neighbor_act)
                # val, states, action = alpha_beta_help(asp, neighbor, alpha, beta, curr_depth)
                val, states, action = ab_max_value(neighbor, curr_depth-1, alpha, beta)
                if val<mini:
                    mini = val
                    best_action = neighbor_act
                state_count += states
                if mini<=alpha:
                    return (mini, state_count, best_action)
                beta = min(beta, mini)
            return (mini, state_count, best_action)

        start = game_state

        alpha = float('-inf')
        beta = float('inf')

        if self.search_problem.is_terminal_state(start):
            return None
        
        if self.depth <= 0:
            return None

        player = start.player_to_move()

        # player turn
        if player==0:
            val, states, action = ab_max_value(start, self.depth, alpha, beta)
            return action
        else:
            val, states, action = ab_min_value(start, self.depth, alpha, beta)
            return action
        

    def __str__(self):
        return f"AlphaBeta w/ depth {self.depth} + " + str(self.search_problem)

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

class GoProblemLearnedHeuristic(GoProblem):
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


def create_value_agent_from_model():
    """
    Create agent object from saved model. This (or other methods like this) will be how your agents will be created in gradescope and in the final tournament.
    """

    model_path = "value_model.pt"
    # TODO: Update number of features for your own encoding size
    feature_size = 53
    model = load_model(model_path, ValueNetwork(feature_size))
    heuristic_search_problem = GoProblemLearnedHeuristic(model)

    # TODO: Try with other heuristic agents (IDS/AB/Minimax)
    learned_agent = AlphaBetaAgent(2, heuristic_search_problem)

    return learned_agent


# def create_value_agent_from_model():
#     """
#     Create agent object from saved model. 
#     This (or other methods like this) will be how your agents will be created in gradescope and in the final tournament.

#     In the game_runner file, there is a factory function that will call this function to create an agent.
#     You can run games with your agent against other agents by running game_runner.py with the appropriate command line arguments.
#     """
#     # TODO: Update model path to your saved model
#     model_path = "value_model.pt"

#     # TODO: Update number of features for your own encoding size
#     feature_size = 0
#     model = load_model(model_path, ValueNetwork(feature_size))
#     heuristic_search_problem = GoProblemLearnedHeuristic(model)

#     # TODO: Try with other heuristic agents (IDS/AB/Minimax)
#     learned_agent = GreedyAgent(heuristic_search_problem)

#     return learned_agent


################################################
#
# Part 2: Advanced Adversarial Search Algorithms
#
################################################

class IterativeDeepeningAgent(GameAgent):
    def __init__(self, cutoff_time=1, search_problem=GoProblemSimpleHeuristic()):
        super().__init__()
        self.cutoff_time = cutoff_time
        self.search_problem = search_problem

    def get_move(self, game_state, time_limit):
        """
        Get move of agent for given game state using iterative deepening algorithm (+ alpha-beta).
        Iterative deepening is a search algorithm that repeatedly searches for a solution to a problem,
        increasing the depth of the search with each iteration.

        The advantage of iterative deepening is that you can stop the search based on the time limit, rather than depth.
        The recommended approach is to modify your implementation of Alpha-beta to stop when the time limit is reached
        and run IDS on that modified version.

        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 2: implement get_move algorithm of IterativeDeepeningAgent
        # TIME
        start_time = time.perf_counter() #seconds
        
        best_move = None
        depth = 1
        while time.perf_counter()-start_time < self.cutoff_time*0.75:
            # move = self.alpha_beta_helper(game_state, start_time, self.cutoff_time*0.95, depth)
            ########################## ALPHA BETA
            start = game_state

            alpha = float('-inf')
            beta = float('inf')

            if self.search_problem.is_terminal_state(start):
                # return None
                best_move = None
            
            if depth <= 0:
                # return None
                best_move = None

            player = start.player_to_move()

            # player turn
            if player==0:
                val, states, action = self.ab_max_value(start, depth, alpha, beta, start_time, self.cutoff_time*1)
                # return action
                best_move = action
                
            else:
                val, states, action = self.ab_min_value(start, depth, alpha, beta, start_time, self.cutoff_time*1)
                # return action
                best_move = action
            ##########################
            depth += 1
        # print("Time:", time.perf_counter()-start_time)
        # print("Depth:", depth-1)
        return best_move
    
    def ab_max_value(self, state: GoState, curr_depth: int, alpha: float, beta: float, start_time: int, time_limit: int) -> Tuple[float, int, Action]:
        if time.perf_counter()-start_time > time_limit*0.8:
            return (0, 0, state.legal_actions()[0]) if state.legal_actions() else (0,0,None)
        state_count = 0
        if self.search_problem.is_terminal_state(state):
            return (self.search_problem.get_result(state), 0, None)
        if curr_depth <= 0: #when depth limit is reached
            return (self.search_problem.heuristic(state,0), state_count, None)
        # curr_depth -= 1 #one more depth

        maxi = float('-inf')
        best_action = None
        neighbor_actions = self.search_problem.get_available_actions(state)
        state_count += 1
        for neighbor_act in neighbor_actions:
            neighbor = self.search_problem.transition(state, neighbor_act)
            # val, states, action = alpha_beta_help(asp, neighbor, alpha, beta, curr_depth)
            val, states, action = self.ab_min_value(neighbor, curr_depth-1, alpha, beta, start_time, time_limit)
            if val>maxi:
                maxi = val
                best_action = neighbor_act
            state_count += states
            #pruning
            if maxi>=beta:
                return (maxi, state_count, best_action)
            alpha = max(alpha, maxi)
        return (maxi, state_count, best_action)
    
    ## MINVALUE HELPER

    def ab_min_value(self, state: GoState, curr_depth: int, alpha: float, beta: float, start_time: int, time_limit: int) -> Tuple[float, int, Action]:
        if time.perf_counter()-start_time > time_limit*0.8:
            return (0, 0, state.legal_actions()[0]) if state.legal_actions() else (0,0,None)
        state_count = 0
        if self.search_problem.is_terminal_state(state):
            return (self.search_problem.get_result(state), 0, None)
        if curr_depth <= 0: #when depth limit is reached
            return (self.search_problem.heuristic(state,0), state_count, None)
        # curr_depth -= 1 #one more depth

        mini = float('inf')
        best_action = None
        neighbor_actions = self.search_problem.get_available_actions(state)
        state_count += 1
        for neighbor_act in neighbor_actions:
            neighbor = self.search_problem.transition(state, neighbor_act)
            # val, states, action = alpha_beta_help(asp, neighbor, alpha, beta, curr_depth)
            val, states, action = self.ab_max_value(neighbor, curr_depth-1, alpha, beta, start_time, time_limit)
            if val<mini:
                mini = val
                best_action = neighbor_act
            state_count += states
            if mini<=alpha:
                return (mini, state_count, best_action)
            beta = min(beta, mini)
        return (mini, state_count, best_action)
    
    def __str__(self):
        return f"IterativeDeepening + " + str(self.search_problem)
    

class MCTSNode:
    def __init__(self, state, parent=None, children=None, action=None):
        # GameState for Node
        self.state = state

        # Parent (MCTSNode)
        self.parent = parent
        
        # Children List of MCTSNodes
        if children is None:
            children = []
        self.children = children
        
        # Number of times this node has been visited in tree search
        self.visits = 0
        
        # Value of node (number of times simulations from children results in black win)
        self.value = 0
        
        # Action that led to this node
        self.action = action

    def __hash__(self):
        """
        Hash function for MCTSNode is hash of state
        """
        return hash(self.state)
    
class MCTSAgent(GameAgent):
    def __init__(self, c=np.sqrt(2)):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c

        # Initialize Search problem
        self.search_problem = GoProblem()

    def get_move(self, game_state: GoState, time_limit: float, create_plot: bool = False) -> Action:
        """
        Get move of agent for given game state using MCTS algorithm
        
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 2: Implement MCTS
        #time
        start_time = time.perf_counter() #seconds
        cutoff_time = 1 
        # if not create_plot else 30 # 1 second!!

        #initialization
        head = MCTSNode(game_state)

        num_iterations = 0
        #loop
        while time.perf_counter()-start_time < cutoff_time*0.25:
            #SELECT
            leaf = self.select(head)
            children = self.expand(leaf)
            #SIMULATE
            results = self.simulate(children)
            #BACKPROPAGATE
            self.backpropagate(results, children)
            num_iterations += 1
        
        if not head.children:
            return self.search_problem.get_available_actions(head.state)[0]
        best_child_ind = np.argmax([child.visits for child in head.children])
        best_action = head.children[best_child_ind].action
        # print(time.perf_counter()-start_time)
        # print(num_iterations)

        ##### PLOT
        if create_plot:
            # action_visits = dict()
            action_matrix = np.zeros((game_state.size,game_state.size))
            for child in head.children:
                #coordinates (including pass)
                if child.action == child.state.size**2:
                    continue
                else:
                    i, j = child.state.action_index_to_coord(child.action)
                action_matrix[i,j] = child.visits
            plt.imshow(action_matrix, cmap='hot_r')

            #labels in cells
            for i in range(action_matrix.shape[0]):
                for j in range(action_matrix.shape[1]):
                    plt.text(j, i, str(action_matrix[i,j]), ha="center", va="center", color="white" if action_matrix[i,j] > 5 else "black", fontsize=10)
            plt.savefig("mcts_figure.png")
                
        return best_action

    
    def select(self, node: MCTSNode) -> MCTSNode:
        curr_node = node
        while curr_node.children:
            if curr_node.state.is_terminal():
                return curr_node
            #uct calculations
            if not curr_node.state.legal_actions():
                return curr_node
            if len(curr_node.children) < len(curr_node.state.legal_actions()):
                return curr_node
            uct_scores = []
            for child in curr_node.children:
                if child.visits==0:
                    uct_scores.append(float('inf')) #greatly prioritize unvisited children??
                    # return child #automatically return an unvisited child
                else:
                    value_term = child.value / child.visits
                    explore_term = self.c * np.sqrt(np.log(curr_node.visits) / child.visits)
                    uct_scores.append(value_term + explore_term)
            curr_node = curr_node.children[np.argmax(uct_scores)] #best child
        return curr_node

    def expand(self, leaf: MCTSNode) -> List[MCTSNode]:
        #SINGLE EXPANSION
        #set of actions
        #set of already explored actions from existing children
        #set of not explored actions
        #randomly select one unexplored action -> node
        #add to tree
        if leaf.state.is_terminal():
            return [leaf]
        
        # all_actions = set(leaf.state.legal_actions())
        # if not all_actions:
        #     return leaf
        # explored_actions = set([child.action for child in leaf.children]) if leaf.children else set()
        # not_explored = list(all_actions - explored_actions)
        # rand_int = int(random.random()*len(not_explored))
        # action = not_explored[rand_int]

        # child = MCTSNode(self.search_problem.transition(leaf.state, action), leaf, None, action)
        # leaf.children.append(child)
        # return child

        children = []
        for action in leaf.state.legal_actions():
            child = MCTSNode(self.search_problem.transition(leaf.state, action), leaf, None, action)
            children.append(child)
        
        leaf.children = children
        return children

    def simulate(self, children: List[MCTSNode]) -> List[int]:
        # curr_state = node.state
        # while not curr_state.is_terminal():
        #     actions = self.search_problem.get_available_actions(curr_state)
        #     rand_ind = int(random.random() * len(actions))
        #     act = actions[rand_ind]
        #     curr_state = self.search_problem.transition(curr_state, act)
        # return self.search_problem.get_result(curr_state)
        results = []
        for child in children:
            results.append(self.random_rollout(child)) # +1 for black win, -1 for white win
        return results
    
    # uniform rollout helper function
    # lowkey cannot implement time limit here
    def random_rollout(self, node: MCTSNode) -> int:
        curr_state = node.state
        while not curr_state.is_terminal():
            actions = self.search_problem.get_available_actions(curr_state)
            rand_ind = int(random.random() * len(actions))
            act = actions[rand_ind]
            curr_state = self.search_problem.transition(curr_state, act)
        return self.search_problem.get_result(curr_state)
                

    # also lowkey cannot have time limit here?
    def backpropagate(self, results: List[int], children: List[MCTSNode]):
        for child, result in zip(children, results):
            curr_node = child
            while curr_node:
                curr_node.visits = curr_node.visits+1
                if result==-1 and curr_node.state.player_to_move()==0:
                    curr_node.value = curr_node.value+1
                elif result==1 and curr_node.state.player_to_move()==1:
                    curr_node.value = curr_node.value+1
                #go backwards!
                curr_node = curr_node.parent

    def __str__(self):
        return "MCTS"
    

###################################################
#
# Part 3: Final Agent
#
###################################################

class FinalAgent(GameAgent):
    def __init__(self, c=np.sqrt(2), cutoff_time=1):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c
        self.cutoff_time = cutoff_time

        # Initialize Search problem
        # self.search_problem = GoProblem()
        feature_size = 53
        model_path = "value_model.pt"
        model = load_model(model_path, ValueNetwork(feature_size))

        # Initialize Search problem
        self.search_problem = GoProblemSkibletHeuristic(model)

        # Information saving
        self.searched = dict() #dict[GoState, Action]

        #Agents
        self.mcts = MCTSFinalAgent(self.c)
        self.ids = IterativeDeepeningAgent(self.cutoff_time, self.search_problem)

    def get_move(self, game_state: GoState, time_limit: float, create_plot: bool = False) -> Action:
        if game_state in self.searched: #if the state has been searched already
            #small probability of redoing get_move anyways!
            rand = random.random()
            if rand>0.2:
                return self.searched[game_state]
        
        #accounting for the stage of the game
        num_stones = game_state.get_pieces_coordinates(0).shape[0] + game_state.get_pieces_coordinates(1).shape[0]
        if num_stones >= 20:
            agent = self.ids #late game uses ids
        else:
            agent = self.mcts
        
        #MCTS
        move = agent.get_move(game_state, time_limit)
        self.searched[game_state] = move
        return move

    def __str__(self):
        return "Skiblet"


class MCTSFinalAgent(GameAgent):
    """
    MCTS agent to be called in the final agent
    """
    def __init__(self, c=np.sqrt(2)):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c

        # initialize model for learned heuristic
        #getting the model
        feature_size = 53
        model_path = "value_model.pt"
        model = load_model(model_path, ValueNetwork(feature_size))

        # Initialize Search problem
        self.search_problem = GoProblemSkibletHeuristic(model) #GoProblem()

        

        #heuristic object
        # self.heuristic_search_problem = GoProblemSkibletHeuristic(model)

        #selection tree saving information
        self.select_dict = dict() #dict[MCTSNode, MCTSNode] where the key is the current state and the value is the best leaf

    def get_move(self, game_state: GoState, time_limit: float, create_plot: bool = False) -> Action:
        """
        Get move of agent for given game state using MCTS algorithm
        
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 2: Implement MCTS
        #time
        start_time = time.perf_counter() #seconds
        cutoff_time = 1 if not create_plot else 30 # 1 second!!
        multiplier = 0.84

        #initialization
        head = MCTSNode(game_state)

        num_iterations = 0

        #calculating the "stage" of the game
        num_stones = game_state.get_pieces_coordinates(0).shape[0] + game_state.get_pieces_coordinates(1).shape[0]
        if num_stones < 8 or num_stones >= 18:
            multiplier = 0.48

        #loop
        while time.perf_counter()-start_time < cutoff_time*multiplier:
            #SELECT
            leaf = self.select(head)
            children = self.expand(leaf)
            #SIMULATE
            results = self.simulate(children)
            #BACKPROPAGATE
            self.backpropagate(results, children)
            num_iterations += 1
        
        if not head.children:
            return self.search_problem.get_available_actions(head.state)[0]
        best_child_ind = np.argmax([child.visits for child in head.children])
        best_action = head.children[best_child_ind].action
        print(time.perf_counter()-start_time)
        print(num_iterations)

        ##### PLOT
        if create_plot:
            # action_visits = dict()
            action_matrix = np.zeros((game_state.size,game_state.size))
            for child in head.children:
                #coordinates (including pass)
                if child.action == child.state.size**2:
                    continue
                else:
                    i, j = child.state.action_index_to_coord(child.action)
                action_matrix[i,j] = child.visits
            plt.imshow(action_matrix, cmap='hot_r')

            #labels in cells
            for i in range(action_matrix.shape[0]):
                for j in range(action_matrix.shape[1]):
                    plt.text(j, i, str(action_matrix[i,j]), ha="center", va="center", color="white" if action_matrix[i,j] > 5 else "black", fontsize=10)
            plt.savefig("mcts_figure.png")
                
        return best_action

    
    def select(self, node: MCTSNode) -> MCTSNode:
        curr_node = node
        #check saved information
        if curr_node in self.select_dict:
            rand = random.random()
            if rand>0.2:
                return self.select_dict[curr_node]
            
        #regular select method
        while curr_node.children:
            if curr_node.state.is_terminal():
                return curr_node
            #uct calculations
            if not curr_node.state.legal_actions():
                return curr_node
            if len(curr_node.children) < len(curr_node.state.legal_actions()):
                return curr_node
            uct_scores = []
            for child in curr_node.children:
                if child.visits==0:
                    uct_scores.append(float('inf')) #greatly prioritize unvisited children??
                    # return child #automatically return an unvisited child
                else:
                    value_term = child.value / child.visits
                    explore_term = self.c * np.sqrt(np.log(curr_node.visits) / child.visits)
                    uct_scores.append(value_term + explore_term)
            curr_node = curr_node.children[np.argmax(uct_scores)] #best child
        
        self.select_dict[node] = curr_node #add to saved information
        return curr_node

    def expand(self, leaf: MCTSNode) -> List[MCTSNode]:
        if leaf.state.is_terminal():
            return [leaf]

        children = []
        for action in leaf.state.legal_actions():
            child = MCTSNode(self.search_problem.transition(leaf.state, action), leaf, None, action)
            children.append(child)
        
        leaf.children = children
        return children

    def simulate(self, children: List[MCTSNode]) -> List[int]:
        results = []
        for child in children:
            results.append(self.heuristic_rollout(child)) # +1 for black win, -1 for white win
        return results
    
    # uniform rollout helper function
    def random_rollout(self, node: MCTSNode) -> int:
        curr_state = node.state
        while not curr_state.is_terminal():
            actions = self.search_problem.get_available_actions(curr_state)
            rand_ind = int(random.random() * len(actions))
            act = actions[rand_ind]
            curr_state = self.search_problem.transition(curr_state, act)
        return self.search_problem.get_result(curr_state)
    
    def heuristic_rollout(self, node: MCTSNode) -> int:
        curr_state = node.state
        rand = random.random()
        if rand<0.2: #to avoid it being completely deterministic
            return self.random_rollout(node)
        # actual heuristic rollout!
        while not curr_state.is_terminal():
            actions = self.search_problem.get_available_actions(curr_state)
            # randomization
            rand = random.random()
            if rand<0.3:
                rand_ind = int(random.random() * len(actions))
                act = actions[rand_ind]
                curr_state = self.search_problem.transition(curr_state, act)
                break

            action_vals = []
            for act in actions:
                # print('action done')
                next_state = self.search_problem.transition(curr_state, act)
                #using our heuristic combination
                heur = self.search_problem.heuristic(next_state, curr_state.player_to_move())
                action_vals.append(heur) #use current player
            best_act = actions[np.argmax(action_vals)]
            curr_state = self.search_problem.transition(curr_state, best_act)
        
        return self.search_problem.get_result(curr_state)
                

    # also lowkey cannot have time limit here?
    def backpropagate(self, results: List[int], children: List[MCTSNode]):
        for child, result in zip(children, results):
            curr_node = child
            while curr_node:
                curr_node.visits = curr_node.visits+1
                if result==-1 and curr_node.state.player_to_move()==0:
                    curr_node.value = curr_node.value+1
                elif result==1 and curr_node.state.player_to_move()==1:
                    curr_node.value = curr_node.value+1
                #go backwards!
                curr_node = curr_node.parent
    
    ############## HEURISTICS

    # def heuristic_combo(self, state, player_index):
    #     """
    #     Combines four different heuristics with different weights into one value
    #     """
    #     capture_heuristic = self.captureHeuristic(state, player_index)
    #     proximity_heuristic = self.proximityHeuristic(state, player_index)
    #     territory_heuristic = self.territoryHeuristic(state, player_index)
    #     learned_heuristic = self.heuristic_search_problem.heuristic(state, player_index).item()
    #     border_heuristic = self.borderHeuristic(state, player_index)
        
    #     weighted_combo = 2*(0.1*capture_heuristic + 0.1*proximity_heuristic + 0.1*border_heuristic
    #                         + 0.3*territory_heuristic + 0.4*learned_heuristic)
    #     # print('combo value', weighted_combo)
    #     return weighted_combo

    # def captureHeuristic(self, state, player_index):
    #     """
    #     Rewards a state based on how many opponent's stones the current player has captured,
    #     which is represented as the player's number of stones minus their opponent's number.
    #     """
    #     black_stones = len(state.get_pieces_coordinates(0))
    #     white_stones = len(state.get_pieces_coordinates(1))

    #     if player_index==0: #black player
    #         return black_stones - white_stones
    #     return white_stones - black_stones #white player

    # def proximityHeuristic(self, state, player_index):
    #     """
    #     Rewards a state based on how adjacent the pieces of the current player are, which is 
    #     represented as the number of adjacent pieces of the same color.
    #     """
    #     nd_coords = state.get_pieces_coordinates(player_index) #all stones of the player
    #     coords = [tuple(coord) for coord in nd_coords]
    #     if len(coords) <= 1:
    #         return 0.0
    #     adjacencies = 0
        
    #     for coord in coords:
    #         row = coord[0]
    #         col = coord[1]
    #         #check 4-connected neighbors
    #         for r, c in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
    #             neighbor = (row + r, col + c)
    #             if neighbor in coords: #if there is an adjacent piece, add to score
    #                 adjacencies += 1
        
    #     #account for overcounting
    #     return adjacencies / 2.0

    # def territoryHeuristic(self, state, player_index):
    #     """
    #     Rewards states based on their amount of territory for the player to move. Uses 
    #     the get_scores() method in the Game class on the input state.
    #     """
    #     game = state.internal_state.game #type = Game
    #     scores = game.get_scores() #dictionary of scores based on territory
    #     return scores[player_index+1] #get_scores uses black=1, white=2
    
    # def borderHeuristic(self, state, player_index):
    #     """
    #     Rewards states based on their distance from the border (calculated as the minimum distance
    #     from the border)
    #     """
    #     player_coords = state.get_pieces_coordinates(player_index)
    
    #     if len(player_coords) == 0:
    #         return 0.0
        
    #     board_size = state.size
    #     score = 0.0
        
    #     for coord in player_coords:
    #         row, col = coord[0], coord[1]
    #         # minimum distance to any border
    #         border_distance = min(row, col, board_size - 1 - row, board_size - 1 - col)
    #         score += border_distance*2 #scaled up
        
    #     return score


    def __str__(self):
        return "Skiblet"

class MCTSBetterAgent(GameAgent):
    def __init__(self, c=np.sqrt(2)):
        """
        Args: 
            c (float): exploration constant of UCT algorithm
        """
        super().__init__()
        self.c = c

        # Initialize Search problem
        self.search_problem = GoProblem()

        # initialize model for learned heuristic
        #getting the model
        feature_size = 53
        model_path = "value_model.pt"
        model = load_model(model_path, ValueNetwork(feature_size))

        #heuristic object
        self.heuristic_search_problem = GoProblemLearnedHeuristic(model)

        #selection tree saving information
        self.select_dict = dict() #dict[MCTSNode, MCTSNode] where the key is the current state and the value is the best leaf

    def get_move(self, game_state: GoState, time_limit: float, create_plot: bool = False) -> Action:
        """
        Get move of agent for given game state using MCTS algorithm
        
        Args:
            game_state (GameState): current game state
            time_limit (float): time limit for agent to return a move
        Returns:
            best_action (Action): best action for current game state
        """
        # TODO Part 2: Implement MCTS
        #time
        start_time = time.perf_counter() #seconds
        cutoff_time = 1 if not create_plot else 30 # 1 second!!
        multiplier = 0.84

        #initialization
        head = MCTSNode(game_state)

        num_iterations = 0

        #calculating the "stage" of the game
        num_stones = game_state.get_pieces_coordinates(0).shape[0] + game_state.get_pieces_coordinates(1).shape[0]
        if num_stones < 8 or num_stones >= 18:
            multiplier = 0.48

        #loop
        while time.perf_counter()-start_time < cutoff_time*multiplier:
            #SELECT
            leaf = self.select(head)
            children = self.expand(leaf)
            #SIMULATE
            results = self.simulate(children)
            #BACKPROPAGATE
            self.backpropagate(results, children)
            num_iterations += 1
        
        if not head.children:
            return self.search_problem.get_available_actions(head.state)[0]
        best_child_ind = np.argmax([child.visits for child in head.children])
        best_action = head.children[best_child_ind].action
        print(time.perf_counter()-start_time)
        print(num_iterations)

        ##### PLOT
        if create_plot:
            # action_visits = dict()
            action_matrix = np.zeros((game_state.size,game_state.size))
            for child in head.children:
                #coordinates (including pass)
                if child.action == child.state.size**2:
                    continue
                else:
                    i, j = child.state.action_index_to_coord(child.action)
                action_matrix[i,j] = child.visits
            plt.imshow(action_matrix, cmap='hot_r')

            #labels in cells
            for i in range(action_matrix.shape[0]):
                for j in range(action_matrix.shape[1]):
                    plt.text(j, i, str(action_matrix[i,j]), ha="center", va="center", color="white" if action_matrix[i,j] > 5 else "black", fontsize=10)
            plt.savefig("mcts_figure.png")
                
        return best_action

    
    def select(self, node: MCTSNode) -> MCTSNode:
        curr_node = node
        #check saved information
        if curr_node in self.select_dict:
            rand = random.random()
            if rand>0.2:
                return self.select_dict[curr_node]
            
        #regular select method
        while curr_node.children:
            if curr_node.state.is_terminal():
                return curr_node
            #uct calculations
            if not curr_node.state.legal_actions():
                return curr_node
            if len(curr_node.children) < len(curr_node.state.legal_actions()):
                return curr_node
            uct_scores = []
            for child in curr_node.children:
                if child.visits==0:
                    uct_scores.append(float('inf')) #greatly prioritize unvisited children??
                    # return child #automatically return an unvisited child
                else:
                    value_term = child.value / child.visits
                    explore_term = self.c * np.sqrt(np.log(curr_node.visits) / child.visits)
                    uct_scores.append(value_term + explore_term)
            curr_node = curr_node.children[np.argmax(uct_scores)] #best child
        
        self.select_dict[node] = curr_node #add to saved information
        return curr_node

    def expand(self, leaf: MCTSNode) -> List[MCTSNode]:
        if leaf.state.is_terminal():
            return [leaf]

        children = []
        for action in leaf.state.legal_actions():
            child = MCTSNode(self.search_problem.transition(leaf.state, action), leaf, None, action)
            children.append(child)
        
        leaf.children = children
        return children

    def simulate(self, children: List[MCTSNode]) -> List[int]:
        results = []
        for child in children:
            results.append(self.heuristic_rollout(child)) # +1 for black win, -1 for white win
        return results
    
    # uniform rollout helper function
    def random_rollout(self, node: MCTSNode) -> int:
        curr_state = node.state
        while not curr_state.is_terminal():
            actions = self.search_problem.get_available_actions(curr_state)
            rand_ind = int(random.random() * len(actions))
            act = actions[rand_ind]
            curr_state = self.search_problem.transition(curr_state, act)
        return self.search_problem.get_result(curr_state)
    
    def heuristic_rollout(self, node: MCTSNode) -> int:
        curr_state = node.state
        rand = random.random()
        if rand<0.2: #to avoid it being completely deterministic
            return self.random_rollout(node)
        # actual heuristic rollout!
        while not curr_state.is_terminal():
            actions = self.search_problem.get_available_actions(curr_state)
            # randomization
            rand = random.random()
            if rand<0.3:
                rand_ind = int(random.random() * len(actions))
                act = actions[rand_ind]
                curr_state = self.search_problem.transition(curr_state, act)
                break

            action_vals = []
            for act in actions:
                # print('action done')
                next_state = self.search_problem.transition(curr_state, act)
                #using our heuristic combination
                action_vals.append(self.heuristic_combo(
                    next_state, curr_state.player_to_move())) #use current player
            best_act = actions[np.argmax(action_vals)]
            curr_state = self.search_problem.transition(curr_state, best_act)
        
        return self.search_problem.get_result(curr_state)
                

    # also lowkey cannot have time limit here?
    def backpropagate(self, results: List[int], children: List[MCTSNode]):
        for child, result in zip(children, results):
            curr_node = child
            while curr_node:
                curr_node.visits = curr_node.visits+1
                if result==-1 and curr_node.state.player_to_move()==0:
                    curr_node.value = curr_node.value+1
                elif result==1 and curr_node.state.player_to_move()==1:
                    curr_node.value = curr_node.value+1
                #go backwards!
                curr_node = curr_node.parent
    
    ############## HEURISTICS

    def heuristic_combo(self, state, player_index):
        """
        Combines four different heuristics with different weights into one value
        """
        capture_heuristic = self.captureHeuristic(state, player_index)
        proximity_heuristic = self.proximityHeuristic(state, player_index)
        territory_heuristic = self.territoryHeuristic(state, player_index)
        learned_heuristic = self.heuristic_search_problem.heuristic(state, player_index).item()
        border_heuristic = self.borderHeuristic(state, player_index)
        
        weighted_combo = 2*(0.15*capture_heuristic + 0.15*proximity_heuristic + 0.1*border_heuristic
                            + 0.2*territory_heuristic + 0.4*learned_heuristic)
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

    def __str__(self):
        return "MCTS base"


def get_final_agent_5x5():
    """Called to construct agent for final submission for 5x5 board"""
    return FinalAgent()

def get_final_agent_9x9():
    """Called to construct agent for final submission for 9x9 board"""
    return None
