import time
import mujoco
import mujoco.viewer

MODEL_PATH = "unitree_mujoco/unitree_robots/g1/scene_pick.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

def set_joint(name, value):
    joint_id = model.joint(name).id
    qpos_address = model.jnt_qposadr[joint_id]
    data.qpos[qpos_address] = value

def actuator_id(name):
    return model.actuator(name).id

# Fixed-base standing pose.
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

# Right arm pose.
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

# Hold every robot joint at its current position.
for aid in range(model.nu):
    joint_id = model.actuator_trnid[aid, 0]
    if joint_id >= 0:
        qpos_address = model.jnt_qposadr[joint_id]
        data.ctrl[aid] = data.qpos[qpos_address]

left_id = actuator_id("left_gripper")
right_id = actuator_id("right_gripper")

# Important for this gripper:
# 0.000 = open
# 0.035 = closed
OPEN = 0.000
CLOSED = 0.035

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

print("Starting cylinder gripper test")
print("The yellow cylinder is the only grasp object.")
print("Gripper sequence: OPEN -> CLOSED -> OPEN")

with mujoco.viewer.launch_passive(model, data) as viewer:
    set_gripper(OPEN)
    mujoco.mj_forward(model, data)

    print("Gripper OPEN")
    step_for(viewer, 3.0)

    print("Gripper CLOSED")
    move_gripper(viewer, CLOSED, 2.0)
    step_for(viewer, 2.0)

    print("Gripper OPEN")
    move_gripper(viewer, OPEN, 2.0)
    step_for(viewer, 2.0)

    print("Test complete")
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
