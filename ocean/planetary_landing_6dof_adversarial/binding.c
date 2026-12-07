// Adversarial build: one vector holds both players of the game.
//
// Observations (82 floats per environment):
//   [0, 68)   the lander's observation (the same 68 values as the nominal build)
//   [68, 82)  extra values only the adversary sees: its own realized force,
//             torque, thrust loss and misalignment, the severity, the clock,
//             the altitude gate, the RCS dwell countdown and an outcome slot
//             that the trainer zeroes before any policy sees it.
// Actions (44 floats): 19 lander commands, then 25 disturbance commands
// (3 force, 3 torque, 1 thrust loss, 2 misalignment, 16 RCS outage scores).
//
// The Python trainer (league/runner.py) slices the vector between the two
// policies. The simulator itself lives in ../planetary_landing_6dof/.
#define PL_ADVERSARIAL 1
#define PL_OUTCOME_OBS 1
#define PL_LANDER_OBS_SIZE 68
#define PL_OBS_SIZE 82
#define PL_NUM_ATNS 44
#define OBS_SIZE PL_OBS_SIZE
#define NUM_ATNS PL_NUM_ATNS
#define OBS_TENSOR_T FloatTensor
#define ACT_SIZES {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, \
                   1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1}
#include "../planetary_landing_6dof/binding.c"
