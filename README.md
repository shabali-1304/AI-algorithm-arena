# AI Algorithm Arena
### Comparing Search & Optimization Algorithms — Python + Pygame

## Project Description
An interactive game that visualizes and benchmarks 6 AI search/optimization algorithms
in real time on a grid-based pathfinding problem.

---

## Algorithms Implemented

| # | Algorithm       | Optimal | Complete | Strategy                        |
|---|-----------------|---------|----------|---------------------------------|
| 1 | BFS             | Yes     | Yes      | Level-by-level queue expansion  |
| 2 | DFS             | No      | No       | Deep-first stack expansion      |
| 3 | A* Search       | Yes     | Yes      | Heuristic + cost (f = g + h)    |
| 4 | Dijkstra        | Yes     | Yes      | Uniform-cost priority queue     |
| 5 | Hill Climbing   | No      | No       | Greedy local-best move          |
| 6 | Minimax         | Yes     | Yes      | Agent vs adversary (game tree)  |

---

## Setup & Run

### 1. Install Python 3.10+
Download from https://www.python.org/downloads/

### 2. Install dependencies
```
pip install pygame
```

### 3. Run the game
```
python main.py
```

---

## Controls

| Key            | Action                              |
|----------------|-------------------------------------|
| `1`–`6`        | Select algorithm                    |
| `SPACE / Enter`| Run selected algorithm              |
| `A`            | Run ALL 6 and show comparison table |
| `M`            | Generate random maze                |
| `C`            | Clear path (keep walls)             |
| `R`            | Reset entire grid                   |
| `W`            | Switch to Wall drawing tool         |
| `E`            | Switch to Erase tool                |
| `S`            | Switch to Start placement tool      |
| `G`            | Switch to Goal placement tool       |
| `← →`          | Decrease / Increase animation speed |
| `ESC`          | Quit                                |
| Left-click drag| Draw walls                          |
| Right-click drag| Erase walls                        |

---

## Performance Metrics Tracked

- **Execution Time (ms)** — wall-clock time to compute the solution
- **Nodes Explored** — total cells visited during search
- **Path Length** — number of steps in the found path
- **Memory Usage (KB)** — peak memory allocated during search
- **Optimality** — whether the algorithm guarantees the shortest path

---

## Project Structure

```
ai_algo_game/
├── main.py                  # Entry point
├── requirements.txt
├── README.md
├── algorithms/
│   ├── __init__.py
│   └── search.py            # All 6 algorithms + AlgoResult dataclass
├── game/
│   ├── __init__.py
│   ├── game.py              # Main game loop, event handling, animation
│   └── renderer.py          # Pygame drawing (grid, sidebar, stats table)
└── utils/
    ├── __init__.py
    ├── constants.py         # Colors, grid config, algorithm metadata
    ├── maze.py              # Maze generation (recursive backtracker)
    └── stats.py             # Comparison table builder, best-in-category
```

---

## Technology Stack
- **Language:** Python 3.10+
- **Library:** Pygame 2.5+
- **No other dependencies required**

---

## Analysis Insights

- **BFS vs Dijkstra:** Identical on unweighted grids. Dijkstra shines with variable edge costs.
- **A* vs BFS:** A* explores far fewer nodes by using the Manhattan heuristic.
- **DFS:** Fast to compute but may find very long, suboptimal paths.
- **Hill Climbing:** Fastest if it succeeds, but gets stuck on mazes with local optima.
- **Minimax:** Shows how adversarial agents plan against opposition.
