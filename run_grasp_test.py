import time
import mujoco
import mujoco.viewer

MODEL_PATH = "unitree_mujoco/unitree_robots/g1/scene_grasp_test.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

def set_joint(name, value):
    joint_id = model.joint(name).id
    qpos_address = model.jnt_qposadr[joint_id]
    data.qpos[qpos_address] = value

def actuator_id(name):
    return model.actuator(name).id

# Fixed-base neutral pose.
standing_pose = {
    "left_hip_pitch_joint": -0.15,
    "left_hip_roll_joint": 0.00,
    "left_hip_yaw_joint": 0.00,
    "left_knee_joint": 0.30,
    "left_ankle_pitch_joint": -0.15,
    "left_ankle_roll_joint": 0.00,

    "right_hip_pitch_joint": -0.15,
    "right_hip_roll_joint": 0.00,
    "right_hip_yaw_joint": 0.00,
    "right_knee_joint": 0.30,
    "right_ankle_pitch_joint": -0.15,
    "right_ankle_roll_joint": 0.00,

    "waist_yaw_joint": 0.00,
    "waist_roll_joint": 0.00,
    "waist_pitch_joint": 0.00,
}

# Arm pose used for the gripper test.
arm_pose = {
    "right_shoulder_pitch_joint": -0.35,
    "right_shoulder_roll_joint": -0.25,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.90,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.35,
    "right_wrist_yaw_joint": 0.00,
}

for name, value in {**standing_pose, **arm_pose}.items():
    set_joint(name, value)

# Hold all robot joints at their current positions.
for aid in range(model.nu):
    joint_id = model.actuator_trnid[aid, 0]
    if joint_id >= 0:
        qpos_address = model.jnt_qposadr[joint_id]
        data.ctrl[aid] = data.qpos[qpos_address]

left_id = actuator_id("left_gripper")
right_id = actuator_id("right_gripper")

# For this geometry:
# 0.000 = fingers fully apart
# approximately 0.010 = gripping position
OPEN = 0.000
GRIP = 0.010

# Forward the model so body and geom positions are calculated.
mujoco.mj_forward(model, data)

# Find the two colored finger pads.
left_geom_id = model.geom("left_gripper_pad").id
right_geom_id = model.geom("right_gripper_pad").id

left_pos = data.geom_xpos[left_geom_id].copy()
right_pos = data.geom_xpos[right_geom_id].copy()

# Put the cylinder exactly halfway between the two pads.
cylinder_body_id = model.body("target_cylinder").id
cylinder_qpos = model.jnt_qposadr[model.body_jntadr[cylinder_body_id]]

midpoint = 0.5 * (left_pos + right_pos)
data.qpos[cylinder_qpos:cylinder_qpos + 3] = midpoint
data.qpos[cylinder_qpos + 3:cylinder_qpos + 7] = [1, 0, 0, 0]
data.qvel[:] = 0.0

mujoco.mj_forward(model, data)

print("Grasp test starting")
print("The cylinder was placed automatically between the finger pads.")
print("OPEN value:", OPEN)
print("GRIP value:", GRIP)
print("Close the viewer window to stop.")

def set_gripper(value):
    data.ctrl[left_id] = value
    data.ctrl[right_id] = value

def step_for(viewer, seconds):
    steps = int(seconds / model.opt.timestep)

    for _ in range(steps):
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

def move_gripper(viewer, target, seconds):
    start = data.ctrl[left_id]
    steps = int(seconds / model.opt.timestep)

    for i in range(steps):
        alpha = (i + 1) / steps
        value = start + alpha * (target - start)
        set_gripper(value)

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Open fingers and let the cylinder settle between them.
    set_gripper(OPEN)
    step_for(viewer, 1.0)

    print("Closing gripper")
    move_gripper(viewer, GRIP, 2.0)

    print("Holding cylinder")
    step_for(viewer, 5.0)

    print("Grasp test finished")
    print("The cylinder should remain between the red and blue fingers.")

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
