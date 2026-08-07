import time
import mujoco
import mujoco.viewer

MODEL_PATH = "unitree_mujoco/unitree_robots/g1/scene_grasp_table.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

def set_joint(name, value):
    jid = model.joint(name).id
    data.qpos[model.jnt_qposadr[jid]] = value

def actuator_id(name):
    return model.actuator(name).id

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

arm_pose = {
    "right_shoulder_pitch_joint": -0.28,
    "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.00,
    "right_elbow_joint": 0.72,
    "right_wrist_roll_joint": 0.00,
    "right_wrist_pitch_joint": -0.22,
    "right_wrist_yaw_joint": 0.00,
}

for name, value in {**standing_pose, **arm_pose}.items():
    set_joint(name, value)

for aid in range(model.nu):
    jid = model.actuator_trnid[aid, 0]
    if jid >= 0:
        data.ctrl[aid] = data.qpos[model.jnt_qposadr[jid]]

left_id = actuator_id("left_gripper")
right_id = actuator_id("right_gripper")
OPEN = 0.000
CLOSED = 0.021

def set_gripper(v):
    data.ctrl[left_id] = v
    data.ctrl[right_id] = v

def step_for(viewer, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)

def move_gripper(viewer, target, seconds):
    start = data.ctrl[left_id]
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
        a = (i + 1) / steps
        set_gripper(start + a * (target - start))
        mujoco.mj_step(model, data)
        if i % 20 == 0:
            lq = data.qpos[model.jnt_qposadr[model.joint("left_gripper_joint").id]]
            rq = data.qpos[model.jnt_qposadr[model.joint("right_gripper_joint").id]]
            print(f"finger positions: left={lq:.4f}, right={rq:.4f}")
        viewer.sync()
        time.sleep(model.opt.timestep)

mujoco.mj_forward(model, data)

left_geom = model.geom("left_gripper_pad").id
right_geom = model.geom("right_gripper_pad").id
left_pos = data.geom_xpos[left_geom].copy()
right_pos = data.geom_xpos[right_geom].copy()

cylinder_body = model.body("target_cylinder").id
cylinder_joint = model.body_jntadr[cylinder_body]
cylinder_qpos = model.jnt_qposadr[cylinder_joint]

midpoint = 0.5 * (left_pos + right_pos)
midpoint[2] -= 0.005
midpoint[0] += 0.003

data.qpos[cylinder_qpos:cylinder_qpos + 3] = midpoint
data.qpos[cylinder_qpos + 3:cylinder_qpos + 7] = [1, 0, 0, 0]
data.qvel[:] = 0.0
mujoco.mj_forward(model, data)

print("Starting updated grasp test")
print("Cylinder is placed slightly forward and lower")
print("OPEN target:", OPEN)
print("CLOSED target:", CLOSED)

with mujoco.viewer.launch_passive(model, data) as viewer:
    model.opt.gravity[:] = [0, 0, 0]
    set_gripper(OPEN)
    mujoco.mj_forward(model, data)
    print("Fingers open")
    step_for(viewer, 1.0)

    print("Closing fingers")
    move_gripper(viewer, CLOSED, 2.0)
    step_for(viewer, 1.0)

    lq = data.qpos[model.jnt_qposadr[model.joint("left_gripper_joint").id]]
    rq = data.qpos[model.jnt_qposadr[model.joint("right_gripper_joint").id]]
    print(f"FINAL finger positions: left={lq:.4f}, right={rq:.4f}")

    model.opt.gravity[:] = [0, 0, -9.81]
    print("Gravity enabled: testing hold")
    step_for(viewer, 5.0)

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
