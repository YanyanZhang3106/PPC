# Adding a new VLA

1. Fine-tune the model on the MoveBench demonstrations. Each frame has two camera images (`base_camera` and `hand_camera`), a 7-D state and a 7-D action.
2. Write an adapter in `movebench/policies/`. It is a class with two methods:

   ```python
   class MyPolicy:
       def __init__(self, checkpoint, device="cuda:0", chunk_length=16):
           ...

       def reset(self):                       # called at the start of every episode
           ...

       def infer(self, obs, instruction):     # returns an action chunk of shape (T, 7)
           ...
   ```

   `movebench/observation.py` reads the camera images and the robot state from `obs`. The seven action dimensions are six end-effector deltas and one gripper command, as in the demonstrations. `movebench/policies/gr00t.py` is a short example.
3. Register the adapter in `POLICIES` in `movebench/policies/__init__.py`, with the chunk length `T` of the model:

   ```python
   "mypolicy": PolicySpec("movebench.policies.mypolicy:MyPolicy", chunk_length=16),
   ```

4. Evaluate it with `--policy mypolicy`, using `--method bare` for the model alone and `--method ppc` for the model with PPC. PPC needs no training and no change to the model.
