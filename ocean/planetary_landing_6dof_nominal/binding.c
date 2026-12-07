// Nominal build: the lander alone, with every thruster working and no
// disturbance. It exists for PufferLib's native CUDA trainer, which trains the
// nominal lander pi_0 (stage 1). Its observation is exactly the 68-value
// lander part of the adversarial build and it uses the same reward, so a
// lander trained here is fine-tuned later in the adversarial build without
// any change to its network.
#define PL_LANDER_OBS_SIZE 68
#define PL_OBS_SIZE PL_LANDER_OBS_SIZE
#define PL_NUM_ATNS 19
#define OBS_SIZE PL_OBS_SIZE
#define NUM_ATNS PL_NUM_ATNS
#define OBS_TENSOR_T FloatTensor
#define ACT_SIZES {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
#include "../planetary_landing_6dof/binding.c"
