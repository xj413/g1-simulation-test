import time
import mujoco
import mujoco.viewer

MODEL_PATH = "unitree_mujoco/unitree_robots/g1/scene_gripper.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

print("Opening G1 viewer...")
print("Close the viewer window to stop.")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
