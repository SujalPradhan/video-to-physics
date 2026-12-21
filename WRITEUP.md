# Video to Physics: copying a filmed move with a physically simulated body

**One line:** a phone video goes in; a 72 kg simulated humanoid in MuJoCo re-performs the move while
obeying gravity, ground contact and joint-strength limits. Nothing holds it up: it balances itself.
No motion-capture suit, no GPU, no purchase.

## Why this matters for "copying physical actions"

Pose-from-video alone gives *kinematics*: where the limbs appear to be. It floats, its feet skate,
it leans in ways no one could hold, and it knows nothing about mass or force. Mocap suits fix the
measurement but are costly and still give no physics. Here the video is only the *intent*;
a physics simulation decides what a real body could actually do, and that is the motion we keep.
The output is a motion that is physically valid by construction, which is what a robot, a game
fighter or a biomechanics model needs.

## How it works (4 steps, all on CPU)

1. **See** (`pose_from_video.py`). Google MediaPipe Pose Landmarker (heavy) finds 33 body points in
   every frame, in 2D and as a rough 3D guess.
2. **Interpret** (`retarget.py`). The points become joint angles for the sim body:
   - copy *bone directions*, not positions, so any body size maps onto the model;
   - rebuild depth from the precise 2D points plus known bone lengths (a forearm pointed at the
     camera looks short), using MediaPipe's 3D guess only for "toward or away";
   - undo frames where the pose model swapped left and right (a 2-state Viterbi pass: people
     don't spin 180 degrees in 1/30 s);
   - inverse kinematics with two physical hints: a foot on the floor lies flat, and while
     standing the centre of mass sits over the feet; then plant the stance foot so it doesn't skate.
3. **Act** (`track.py`). The humanoid (23 hinge joints with torque limits, e.g. 320 Nm at the hip,
   free-floating unactuated pelvis) is driven by joint servos. Copying angles alone makes it fall
   in about a second, so a **predictive-sampling MPC** (the method behind DeepMind's MuJoCo MPC)
   replans every 20 ms: it simulates 64 slightly different corrections 0.5 s into the future in
   parallel copies of the physics (two rounds, cross-entropy style), keeps the one that best matches the
   target pose while staying upright and facing the right way, applies its first step, and repeats.
4. **Show** (`render.py`). The video with the detected skeleton, beside the physics body with
   the target pose as a green ghost. Where they differ, physics overruled the video.

Plus `portal.py`: a local upload page, so anyone can film a move and try it.

## Results on the test clip

A 10.8 s routine (squat, jumping jacks, front kick, wave). Stock-footage sites were not reachable
from the build machine, so the clip is self-made: an animated mannequin rendered as plain video.
That has one upside: the true joint angles are known, so accuracy can be measured.

| Measure | Result |
|---|---|
| Person found | 100% of frames |
| Video to target pose vs ground truth | 15.5 cm mean joint error, hip height within 3.5 cm |
| Physics body vs target pose | 11.5 cm mean body-shape error, hip height within 2.6 cm |
| Falls | none (3 of 3 runs with different random seeds) |
| Time on a 4-core cloud CPU | 96 s total: pose 19 s, physics 40 s, video 36 s |

The mannequin is the hard case for MediaPipe: with no face and a symmetric body it swapped left
and right in 138 of 324 frames (now corrected automatically) and its depth guess was noisy.
Real people filmed on a phone should give a cleaner reference.

## Results on real videos

Four real clips of people, taken from sample videos published in open-source projects on GitHub
(stock-video sites weren't reachable from the build machine). All four ran with default settings
and the body never fell. The two clearly licensed results are on the demo page.

| Clip | Source | Length | Body-shape gap to target | Hip height gap | Fell |
|---|---|---|---|---|---|
| Living-room dance | Pexels video by Artem Podrez, in Google's TensorFlow.js models repo | 4 s, 10 fps | 7.8 cm | 1.5 cm | no |
| Jumping jacks | Coach Bobby Bluford, CC BY, as shipped in Google's TensorFlow Model Garden | 6 s, 8 fps | 12.3 cm | 3.9 cm | no |
| Tai chi | sample clip in an open-source pose repo, filmer not credited (not reposted) | 12 s, 24 fps | 15.7 cm | 4.2 cm | no |
| Studio dance | sample clip in an open-source pose repo, filmer not credited (not reposted) | 12 s, 30 fps | 9.3 cm | 1.8 cm | no |

The copy keeps jumps low (jumping jacks) and its heading wobbles where the video's depth is unclear.

## What was hard

- **Depth from one camera.** The biggest error source. Limbs pointed at the lens and the body's
  heading are ambiguous; the 2D + bone-length rebuild helps but heading still wobbles by tens of degrees.
- **The reference is physically impossible.** Raw video poses put the centre of mass outside the feet
  and slide the feet around; tracking that literally makes the body walk or fall. The fix was
  splitting the job: clean obvious violations in the reference (flat planted feet, balance hint),
  then let the controller trade exact position for staying upright.
- **Balance without cheating.** Many demos add an invisible force at the pelvis. This one doesn't,
  so the controller had to earn it; deep squats and one-legged kicks were the moves that needed the
  two-round planner.
- **No global position from MediaPipe.** It reports poses around the hips, so travel across the floor
  is rebuilt from the planted foot (and the hips' movement in the image while airborne).

## Limits today

One person, fixed camera, roughly front-facing, full body in frame. Fast acrobatics (flips) and
contact with objects or other people are out of scope. The planner runs at about a third of real
time on 4 cores; it is an offline tool, not live.

## Where it could go next

1. **Element Arena fighters.** Export the physics motion (`physics_motion.csv`) as animation clips,
   or go further: film a move, get a physically valid version, and let fighters react to hits with
   the same controller (active ragdolls that recover instead of flopping).
2. **Real time with a learned policy.** Train one tracking policy (ProtoMotions / PHC-style RL) on
   many filmed clips so it copies any new move live, instead of planning per clip.
3. **Better 3D from video.** Swap MediaPipe for a world-grounded video model (e.g. GVHMR or WHAM)
   to remove most of the depth and heading noise. Note their licences before client use.
4. **Copy onto a robot.** Replace the humanoid with a MuJoCo model of a real robot (e.g. Unitree G1)
   and the same pipeline yields robot-feasible motion; pairs with the LeRobot arm idea.
5. **Scoring and coaching.** Because the physics body knows forces and balance, it can score form
   (squat depth, balance margin, joint load) for fitness or sports clients.
