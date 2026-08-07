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

def get_actuator(name):
    return model.actuator(name).id

# Neutral fixed-base standing pose.
# The pelvis is fixed, so these joints only define the visual leg posture.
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

# Right arm pose aimed toward the cube.
arm_pose = {
    "right_shoulder_pitch_joint": -0.35,
    "right_shoulder_roll_joint": -0.25,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.90,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.35,
    "right_wrist_yaw_joint": 0.00,
}

for joint_name, value in {**standing_pose, **arm_pose}.items():
    set_joint(joint_name, value)

# Hold every existing joint at its current position.
data.ctrl[:] = 0.0

for actuator_id in range(model.nu):
    joint_id = model.actuator_trnid[actuator_id, 0]
    if joint_id >= 0:
        qpos_address = model.jnt_qposadr[joint_id]
        data.ctrl[actuator_id] = data.qpos[qpos_address]

left_gripper = get_actuator("left_gripper")
right_gripper = get_actuator("right_gripper")

def set_gripper(value):
    data.ctrl[left_gripper] = value
    data.ctrl[right_gripper] = value

def step_for(viewer, seconds):
    steps = int(seconds / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

def move_gripper(viewer, target, seconds):
    start = data.ctrl[left_gripper]
    steps = int(seconds / model.opt.timestep)

    for i in range(steps):
        alpha = (i + 1) / steps
        value = (1.0 - alpha) * start + alpha * target
        set_gripper(value)
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

print("Starting improved G1 gripper demo")
print("Open fingers -> close fingers -> open fingers")
print("Close the viewer window to stop")

with mujoco.viewer.launch_passive(model, data) as viewer:
    set_gripper(0.035)
    mujoco.mj_forward(model, data)

    print("Holding open position")
    step_for(viewer, 3.0)

    print("Closing gripper")
    move_gripper(viewer, 0.0, 1.5)

    print("Holding closed position")
    step_for(viewer, 2.0)

    print("Opening gripper")
    move_gripper(viewer, 0.035, 1.5)

    print("Demo complete")
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
