#pragma once
#include "../core/rand.h"
#include "board.h"

namespace RandomOpening {

  struct Params {
    //Probability that the two starting cells are on random cells instead of the default locations of RULES.md 3
    double randomStartProb = 0.0;
    //Minimum hex distance between random starting cells (closer starts mostly end in maxTurns draws). On boards too
    //small for it, Black goes on a cell farthest from White.
    int minStartDistance = 5;
    //Probability of the default starting strengths (White 5, Black 7), otherwise each is random in 2..cap of its cell
    double defaultStartStrengthProb = 0.95;
    //Probability of walls, each other cell becomes a wall with a random density in [0, maxWallDensity]
    double randomWallsProb = 0.0;
    double maxWallDensity = 0.15;
    //Probability of big cells, each cell (starting cells too) becomes big with a random density in [0, maxBigCellDensity]
    double randomBigCellsProb = 0.0;
    double maxBigCellDensity = 0.15;
  };

  //Create a starting position for selfplay on an xSize*ySize box. White moves first.
  //Walls never cut the two starting cells off from each other.
  Board initStartPosition(int xSize, int ySize, Rand& rand, const Params& params);

}  // namespace RandomOpening
