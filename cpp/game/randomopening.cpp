#include "../game/randomopening.h"

#include <algorithm>
#include <vector>

using namespace std;

//Is there a path of hex neighbours between the two locations that avoids walls?
static bool isConnected(const Board& board, Loc from, Loc to) {
  vector<bool> seen(Board::MAX_ARR_SIZE, false);
  vector<Loc> stack;
  stack.push_back(from);
  seen[from] = true;
  const short* adj_offsets = board.adj_offsets;
  while(!stack.empty()) {
    Loc loc = stack.back();
    stack.pop_back();
    if(loc == to)
      return true;
    FOREACH_HEX_ADJ(loc, adj, {
      if(board.isOnBoard(adj) && !seen[adj]) {
        seen[adj] = true;
        stack.push_back(adj);
      }
    });
  }
  return false;
}

Board RandomOpening::initStartPosition(int xSize, int ySize, Rand& rand, const Params& params) {
  Board board(xSize, ySize);

  vector<Loc> cells;
  for(int y = 0; y < ySize; y++)
    for(int x = 0; x < xSize; x++)
      cells.push_back(Location::getLoc(x, y, xSize));

  //Starting locations
  Loc wLoc;
  Loc bLoc;
  if(params.randomStartProb > 0 && rand.nextBool(params.randomStartProb)) {
    wLoc = cells[rand.nextUInt((uint32_t)cells.size())];
    int maxDist = 0;
    for(Loc loc: cells)
      maxDist = std::max(maxDist, Location::distance(wLoc, loc, xSize));
    int minDist = std::max(1, std::min(params.minStartDistance, maxDist));
    vector<Loc> bCells;
    for(Loc loc: cells)
      if(Location::distance(wLoc, loc, xSize) >= minDist)
        bCells.push_back(loc);
    bLoc = bCells[rand.nextUInt((uint32_t)bCells.size())];
  }
  else {
    Board defaultBoard = Board::getDefaultStart(xSize, ySize);
    wLoc = Board::NULL_LOC;
    bLoc = Board::NULL_LOC;
    for(Loc loc: cells) {
      if(defaultBoard.colors[loc] == C_WHITE)
        wLoc = loc;
      else if(defaultBoard.colors[loc] == C_BLACK)
        bLoc = loc;
    }
  }

  //Walls, then remove random walls until the starting cells are connected
  if(params.randomWallsProb > 0 && rand.nextBool(params.randomWallsProb)) {
    double density = rand.nextDouble() * params.maxWallDensity;
    vector<Loc> walls;
    for(Loc loc: cells) {
      if(loc != wLoc && loc != bLoc && rand.nextBool(density)) {
        board.setWall(loc, true);
        walls.push_back(loc);
      }
    }
    while(!isConnected(board, wLoc, bLoc)) {
      uint32_t i = rand.nextUInt((uint32_t)walls.size());
      board.setWall(walls[i], false);
      walls[i] = walls.back();
      walls.pop_back();
    }
  }

  //Big cells
  if(params.randomBigCellsProb > 0 && rand.nextBool(params.randomBigCellsProb)) {
    double density = rand.nextDouble() * params.maxBigCellDensity;
    for(Loc loc: cells) {
      if(board.isOnBoard(loc) && rand.nextBool(density))
        board.setBig(loc, true);
    }
  }

  //Starting strengths
  int wStrength = 5;
  int bStrength = 7;
  if(!rand.nextBool(params.defaultStartStrengthProb)) {
    wStrength = 2 + (int)rand.nextUInt(board.getCap(wLoc) - 1);
    bStrength = 2 + (int)rand.nextUInt(board.getCap(bLoc) - 1);
  }
  board.setCell(wLoc, C_WHITE, wStrength);
  board.setCell(bLoc, C_BLACK, bStrength);
  return board;
}
