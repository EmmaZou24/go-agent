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

# Hours taken:

# Collaborators:

# Known Bugs:

# AI Use Description:
