[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/zZXfiJny)
# README

# Tell us about your implementation!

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
I used PyGo (because I'm on Windows), which is much slower than OpenSpiel. Because of this, my code runs very well on the Gradescope autograder (which uses OpenSpiel) and is able to iterate 1000+ times per get_move call with a cutoff time of 1 second, but on my local computer (which uses PyGo) it only achieves 1-10 iterations and often results in MCTS failing against simpler agents. To circumvent this while testing and generating my figure, I added a switch that allows me to use a higher cutoff time (20 seconds) for the purpose of tests/experiments, so that MCTS is able to run more iterations and behave more like it would with OpenSpiel.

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
