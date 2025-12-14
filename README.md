[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/zZXfiJny)
# README

# Tell us about your implementation!

## Part 3

### Better Playout with Heuristics (MCTS)
I read the thesis by Petr Baudis to get some ideas on heuristics and/or policies for better rollout simulations in MCTS. In their agent, Pachi, they use a rule-based policy and a combination of different heuristics to select the next state at each node, rather than using uniform random rollout. I decided to use a similar approach of defining several different heuristics that evaluate a state based on different criteria. Instead of applying each heuristic in a fixed order and picking only one heuristic to use at a time (like they do in the paper), however, I add the returned values and weighted them.

Additionally, each of these heuristics takes in TWO states rather than just one: the current state, and the potential next state being evaluated. This is so that the agent can choose a step based on its properties relative to another state. For example, we could calculate captured stones as simply num_black_pieces - num_white_pieces (or vice versa). However, if this results in a positive number but is actually less than the value of the previous state (meaning black overall has more pieces BUT it lost pieces through that move), we don't want to choose it.

The heuristics I implemented (which can be found in MCTSBetterAgent) are as follows:
- CaptureHeuristic: variation on the SimpleHeuristic that accounts for the player to move. Rewards a state based on how many opponent's stones the current player has captured.
- ProximityHeuristic: rewards a state based on how adjacent the pieces of the current player are
- TerritoryHeuristic: uses the get_scores() method in the Game class on an input state, and rewards states based on their amount of territory
- LearnedHeuristic: the heuristic learned from the ValueNetwork. There is no method for this; instead, the model and GoProblemLearnedHeuristic is initialized when the agent is first created, and the .heuristic() function is called directly on the GoProblemLearnedHeuristic.
- BorderHeuristic: rewards a state based on the distance of stones from the borders. More distance (meaning more central) is better.

I also added two layers of randomization. When simulate() is called, there is a 20% chance that random_rollout is used instead of the heuristic combination rollout. Then, even in the heuristic combination rollout, there is a 30% chance in each "step" that a random action will be chosen rather than the best action. This is to prevent the algorithm from becoming too deterministic and getting stuck in a loop.

RESULTS: This MCTS agent (known as MCTSBetter) wins consistently against the default MCTS implementation.

### Information Saving / Transposition Tables

Since there is a possibility that the same state may be achieved by get_move several times, I implemented a dictionary that maps states to their calculated best moves. In the case of a repeated state, the get_move of my final agent has an 80% chance of using the previously calculated best move and a 20% chance of proceeding with the full calculation again (to avoid determinism). This dictionary acts as a transposition table that allows reuse of information for already-visited states.

I also implemented a dictionary that tracks the best leaf node calculated by select() for each state. Similarly to the above approach, I added some degree of randomness that allows for recalculation of select() even if the state has already been visited.

RESULTS: While this didn't have a huge effect on the winrate of my agent, I noticed that it was able to decrease the average move time slightly.

### Stage-Aware Agent (Time Limit / Hybrid Agents)
I noticed that if I am able to make my agent account for what "stage" of the game it is in, then several new opportunities for improvement appear: for example, I can then make the agent's time limit usage smarter, and also use hybrid agents depending on the stage of the game.

To get a clearer definition of the "stage" of a game, I ran a series of experiments pitting my final agent against itself, and recorded the average number of moves. To be minimally obtrusive in the stencil code for running games, tournaments, etc. I just added a counter for total number of moves per game and printed that data, then manually calculated the average for 30 games. I got an average of 84.24 moves per game, which means about 42.12 moves per player.

I decided to represent "middle game" as anything beyond the first 8 moves, and "late game" as anything beyond the first 30. For middle game, I did not use a multipler with the cutoff. 

I decided to represent "early game" as any state with less than 8 pieces on the board, and "late game" as any state with more than 18 pieces on the board. For early and late game, I used a "multiplier" of 

#### RESULTS:
Playing tournament:   0%|                                                                                      | 0/15 [00:00<?, ?it/s]51
69
Playing tournament:   7%|█████▏                                                                       | 1/15 [01:59<27:57, 119.85s/it]40
39
Playing tournament:  13%|██████████▎                                                                  | 2/15 [03:26<21:40, 100.07s/it]154
139
Playing tournament:  20%|███████████████▍                                                             | 3/15 [08:46<40:09, 200.77s/it]102
55
Playing tournament:  27%|████████████████████▌                                                        | 4/15 [11:41<34:53, 190.34s/it]71
48
Playing tournament:  33%|█████████████████████████▋                                                   | 5/15 [13:38<27:18, 163.89s/it]84
92
Playing tournament:  40%|██████████████████████████████▊                                              | 6/15 [16:29<24:59, 166.59s/it]246
111
Playing tournament:  47%|███████████████████████████████████▉                                         | 7/15 [22:12<29:53, 224.15s/it]63
152
Playing tournament:  53%|█████████████████████████████████████████                                    | 8/15 [25:37<25:26, 218.00s/it]91
47
Playing tournament:  60%|██████████████████████████████████████████████▏                              | 9/15 [27:47<19:03, 190.62s/it]42
44
Playing tournament:  67%|██████████████████████████████████████████████████▋                         | 10/15 [29:14<13:12, 158.58s/it]52
97
Playing tournament:  73%|███████████████████████████████████████████████████████▋                    | 11/15 [31:38<10:16, 154.18s/it]96
78
Playing tournament:  80%|████████████████████████████████████████████████████████████▊               | 12/15 [34:31<07:59, 159.81s/it]43
Player 1 ran out of time and forfeits the game!
Playing tournament:  87%|█████████████████████████████████████████████████████████████████▊          | 13/15 [36:07<04:40, 140.44s/it]Player 1 ran out of time and forfeits the game!
Player 1 ran out of time and forfeits the game!
Playing tournament:  93%|██████████████████████████████████████████████████████████████████████▉     | 14/15 [37:14<01:58, 118.39s/it]Player 1 ran out of time and forfeits the game!
Player 1 ran out of time and forfeits the game!
Playing tournament: 100%|████████████████████████████████████████████████████████████████████████████| 15/15 [38:14<00:00, 152.99s/it]
Tournament Results
Games played: 30
Skiblet wins: 14 (46.7%)
Skiblet wins: 16 (53.3%)
Skiblet wins as BLACK: 7
Skiblet wins as BLACK: 8
Skiblet avg move time: 1.511s
Skiblet avg move time: 1.523s
Skiblet min time remaining: -0.4s
Skiblet min time remaining: -1.7s

# Answer the conceptual questions!

## Phase 1

### Question 1
The greedy agent won only 40% of the time while the random agent won the rest of the time, which was a little surprising to me. Obviously both are rather simple agents, but I would expect the greedy agent to perform a little better because it has at least a little bit of computation involved. They both ultimately had the same time remaining (26.9 seconds), but the greedy agent had a higher average move time while the random agent had a lower one. I was not too surprised by this.

### Question 2
The greedy agent appears to always start in the top left corner, and will generally put stones adjacent to ones it has already placed, with no regard for what the opponent is doing. Even when all its stones are captured, it will restart in the same way. Because of this, I was able to win easily by filling in my territory with a simple line, then capturing any stones it tried to place. The issue with the greedy agent is that it only looks one step ahead, and thus has very limited insight into the actions of the opponent.

### Question 3
The randomization of available actions has a positive effect much like the randomization of restarts/steps/directions in algorithms like gradient descent and GSAT/WalkSAT; in all these cases, randomization allows the algorithm to "reach further" than its deterministic version might allow. Because of this, the greedy agent is no longer completely deterministic, and has a greater chance of making smarter moves that are more effective against its opponent.

### Question 5
#### Minimax
Depth 2: average move time 0.125 seconds, minimum time remaining 15.9 seconds (in 100 trials)

Depth 3: time consistently runs out for the minimax agent!

Thus, depth 2 is the largest depth possible for the minimax agent (that still fulfills the Go time constraints)

#### Alpha-Beta
Depth 2: average move time 0.056 seconds, minimum time remaining 16.9 seconds (in 100 trials)

Depth 3: average move time 0.210 seconds, minimum time remaining 16.8 seconds (in 100 trials)

Depth 4: time consistently runs out for the alphabeta agent!

Thus, depth 3 is the largest depth possible for the alpha beta agent (that still fulfills the Go time constraints)

## Part 2

### Important note about Openspiel and Pygo!
I used PyGo (because I'm on Windows), which is much slower than OpenSpiel. Because of this, my code runs very well on the Gradescope autograder (which uses OpenSpiel) and is able to iterate 100+ times per get_move call with a cutoff time of 1 second, but on my local computer (which uses PyGo) it only achieves 1-10 iterations and often results in MCTS failing against simpler agents. To circumvent this while testing and generating my figure, I added a switch that allows me to use a higher cutoff time (20 seconds) for the purpose of tests/experiments, so that MCTS is able to run more iterations and behave more like it would with OpenSpiel.

### 2b 1 (MCTS vs. other agents)
MCTS very consistently beats the Random, Greedy, and Alpha-Beta agents.
MCTS and IDS seem to perform similarly well, with MCTS having a slight edge over IDS.

### 2b 2
I decided to make a heatmap of the # of rollouts per action for a given GoState, where the 2D heatmap cells correspond to the cells in the actual game board. Please see mcts_figure.png for my figure, and state_figure.png for a visualization of the state used to generate it! (Ignore the number labels in state_figure.png)

To create the figure, I added a parameter (create_plot = False by default) in my MCTS get_move method so that MCTS could still function normally, but is still able to feed data on rollouts into a plot upon request. My code for actually calling the function (which I use on a state that I get by iterating randomly through a few actions from the start state) is in mcts_figure.py. I also plot the state on a similar board (please note that black corresponds to the black player, while red corresponds to the white player) for better analysis.

For the given state (and for other randomly generated ones that I have generated a figure for), it appears that MCTS more frequently visits actions/cells that are near already-placed stones for the current player. It also frequently visits cells that could create territory or prevent the opponent from creating territory, which suggests that it has some sense of the concept of territory! One interesting thing is that I also generated a figure when I initially implemented the "one-child" version of expansion for MCTS, which resulted in more variation in the cells visited, compared to the few very highly visited cells in the current figure. This suggests that when MCTS adds all children during expansion, it is able to hone in on the best states more than when MCTS adds only one random child.


# Hours taken:
Part 1: 4-5
Part 2: 9-10

# Collaborators:
jdehaan

# Known Bugs:

# AI Use Description:
