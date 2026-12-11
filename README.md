# RaceCAAR
Continuous-Action Agent Racecar Simulation

Develop a continuous-action RL agent capable of navigating racetracks at maximum speed while respecting real-world racing trade-offs such as minimizing simulated tire wear, preserving grip, and keeping all four wheels on the track.

Extends Gymnasium’s CarRacing-v3 (gymnasium.farama.org), a 2D Box2D rigid-body simulation. This environment contains simulated track definitions, racecar body with chassis, 4-wheels, true speed, four ABS sensors, steering wheel position, and gyroscope. This environment has a 3 variable continuous action space (steering -1 to 1, gas, brake)